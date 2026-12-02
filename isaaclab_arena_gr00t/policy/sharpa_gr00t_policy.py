# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import numpy as np
import torch

from isaaclab_arena.assets.register import register_policy
from isaaclab_arena.embodiments.sharpa_iiwa14_mimic import pack_command
from isaaclab_arena.policy.policy_base import PolicyBase, PolicyCfg
from isaaclab_arena.utils.sharpa_iiwa14_schema import (
    CAMERA_OBS_KEY,
    FEATURE_GROUPS,
    HAND_ACTION_DIM,
    LANGUAGE_KEY,
    SIDES,
    VIDEO_KEY,
)


@dataclass
class SharpaGr00tPolicyCfg(PolicyCfg):
    remote_host: str = "127.0.0.1"
    remote_port: int = 5555
    remote_timeout_ms: int = 30000
    action_chunk_length: int = 8
    language_instruction: str | None = None


@register_policy
class SharpaGr00tPolicy(PolicyBase[SharpaGr00tPolicyCfg]):
    """Single-environment closed-loop GR00T inference for the Sharpa palm/finger schema."""

    name = "sharpa_gr00t"

    def __init__(self, config: SharpaGr00tPolicyCfg):
        import zmq
        from gr00t.policy.server_client import PolicyClient

        super().__init__(config)
        if config.action_chunk_length <= 0 or config.remote_timeout_ms <= 0:
            raise ValueError("action_chunk_length and remote_timeout_ms must be positive.")
        self._client = PolicyClient(host=config.remote_host, port=config.remote_port, strict=False)
        # The pinned PolicyClient stores timeout_ms but does not apply it to its socket.
        self._client.socket.setsockopt(zmq.LINGER, 0)
        self._client.socket.setsockopt(zmq.RCVTIMEO, config.remote_timeout_ms)
        self._client.socket.setsockopt(zmq.SNDTIMEO, config.remote_timeout_ms)
        self.task_description = config.language_instruction
        self._chunk = None
        self._index = 0
        expected = {
            "video": [VIDEO_KEY],
            "state": list(FEATURE_GROUPS),
            "action": list(FEATURE_GROUPS),
            "language": [LANGUAGE_KEY],
        }
        try:
            actual = self._client.get_modality_config()
            for group, keys in expected.items():
                if group not in actual or list(actual[group].modality_keys) != keys:
                    raise ValueError(f"Wrong checkpoint modality for {group!r}; expected {keys}.")
        except BaseException:
            self.close()
            raise

    @property
    def is_remote(self) -> bool:
        return True

    def set_task_description(self, task_description: str | None) -> str:
        text = self.config.language_instruction or task_description
        if not text:
            raise ValueError("Sharpa evaluation requires a language instruction.")
        self.task_description = text
        return text

    def reset(self, env_ids=None) -> None:
        self._chunk = None
        self._index = 0

    def close(self) -> None:
        self._client = None
        self.reset()

    def get_action(self, env, observation) -> torch.Tensor:
        base = env.unwrapped
        if base.num_envs != 1 or base.action_manager.total_action_dim != 2 * HAND_ACTION_DIM:
            raise ValueError("Sharpa rollout requires --num_envs 1 and --control_mode pose.")
        if self.action_chunk_transform is not None:
            raise ValueError("Use --no-action_smoothing for Sharpa quaternion and command-mask actions.")
        if self._chunk is None or self._index >= self._chunk.shape[1]:
            self._chunk = self._predict(observation, base.device)
            self._index = 0
        action = self._chunk[:, self._index]
        self._index += 1
        return action

    def _predict(self, observation, device) -> torch.Tensor:
        if self._client is None or self.task_description is None:
            raise RuntimeError("The Sharpa policy must be connected and have a task instruction before inference.")
        rgb = observation["camera_obs"][CAMERA_OBS_KEY][..., :3].detach().cpu().numpy()
        if rgb.shape != (1, 512, 512, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"Expected a uint8 (1, 512, 512, 3) {CAMERA_OBS_KEY}, got {rgb.shape}/{rgb.dtype}.")
        state = {}
        for key, width in FEATURE_GROUPS.items():
            values = observation["policy"][key].detach().cpu().numpy().astype(np.float32, copy=False)
            if values.shape != (1, width) or not np.isfinite(values).all():
                raise ValueError(f"Invalid state group {key!r}: expected (1, {width}) finite values.")
            state[key] = values[:, None]
        action, _ = self._client.get_action({
            "video": {VIDEO_KEY: rgb[:, None]},
            "state": state,
            "language": {LANGUAGE_KEY: [[self.task_description]]},
        })
        horizon = None
        for key, width in FEATURE_GROUPS.items():
            values = np.asarray(action[key])
            if values.ndim != 3 or values.shape[0] != 1 or values.shape[-1] != width or not values.shape[1]:
                raise ValueError(f"Invalid predicted action group {key!r}: {values.shape}.")
            if not np.isfinite(values).all() or horizon not in (None, values.shape[1]):
                raise ValueError(f"Non-finite or misaligned predicted action group {key!r}.")
            horizon = values.shape[1]
        hands = []
        for side in SIDES:
            pose = torch.as_tensor(action[f"{side}_palm_pose"][:, : self.config.action_chunk_length], device=device)
            hand = torch.as_tensor(action[f"{side}_hand"][:, : self.config.action_chunk_length], device=device)
            if torch.any(torch.linalg.vector_norm(pose[..., 3:7], dim=-1) < 1e-5):
                raise ValueError(f"GR00T predicted a zero-norm {side} palm quaternion.")
            hands.append(pack_command(pose.float(), hand.float()))
        return torch.cat(hands, dim=-1)
