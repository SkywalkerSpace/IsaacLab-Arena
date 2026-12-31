# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Serve a frozen N1.6 policy with optional SAC-edit reference features."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def pool_reference_features(tokens: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean/max-pool valid backbone tokens, excluding batch padding."""
    if tokens.ndim != 3 or attention_mask.shape != tokens.shape[:2]:
        raise ValueError("Expected backbone tokens [B,T,D] and attention mask [B,T]")
    mask = attention_mask.to(torch.bool).unsqueeze(-1)
    tokens = tokens.float()
    count = mask.sum(dim=1)
    if torch.any(count == 0):
        raise ValueError("Every reference observation must have at least one valid backbone token")
    mean = tokens.masked_fill(~mask, 0).sum(dim=1) / count
    maximum = tokens.masked_fill(~mask, -torch.inf).amax(dim=1)
    return torch.cat((mean, maximum), dim=-1)


def make_reference_policy(checkpoint: Path, device: str):
    """Load N1.6 without changing the checkpoint's preprocessing or action decode."""
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    class ReferencePolicy(Gr00tPolicy):
        def _get_action(self, observation, options=None):
            if options is None or not options.get("sac_edit_reference", False):
                return super()._get_action(observation, options)

            features = []

            def capture_backbone(_module, _inputs, output):
                features.append(pool_reference_features(output["backbone_features"], output["backbone_attention_mask"]))

            # PolicyServer handles requests serially. Capture only this call, and let
            # the native policy run its original sampler and relative-action decoder.
            with self.model.backbone.register_forward_hook(capture_backbone):
                actions, info = super()._get_action(observation, options)
            if len(features) != 1 or features[0].shape[-1] != self.reference_feature_dim:
                raise RuntimeError("N1.6 reference inference did not produce the declared feature width")
            return actions, {**info, "reference_features": features[0].cpu().numpy()}

        @property
        def reference_feature_dim(self) -> int:
            return 2 * int(self.model.config.backbone_embedding_dim)

    policy = ReferencePolicy(
        embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
        model_path=str(checkpoint),
        device=device,
        strict=True,
    )
    if policy.model.config.model_type != "Gr00tN1d6":
        raise ValueError("SAC-edit requires a GR00T N1.6 Panda–Sharpa SFT checkpoint")
    return policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5555)
    args = parser.parse_args()
    if not (args.checkpoint / "config.json").is_file():
        parser.error("--checkpoint must be a local N1.6 SFT checkpoint containing config.json")

    from gr00t.policy.server_client import PolicyServer

    policy = make_reference_policy(args.checkpoint.resolve(), args.device)
    print(f"SAC-edit reference_feature_dim={policy.reference_feature_dim}", flush=True)
    PolicyServer(policy=policy, host=args.host, port=args.port, access_log=False).run()


if __name__ == "__main__":
    main()
