# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU contract tests for the frozen reference endpoint."""

import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from sac.gr00t_server import make_reference_policy, pool_reference_features


class _Backbone(torch.nn.Module):
    def forward(self, tokens):
        return {
            "backbone_features": tokens,
            "backbone_attention_mask": torch.tensor([[True, False, True]]),
        }


class _NativePolicy:
    def __init__(self, **kwargs):
        self.model = SimpleNamespace(
            config=SimpleNamespace(model_type="Gr00tN1d6", backbone_embedding_dim=2),
            backbone=_Backbone(),
        )
        self.calls = 0
        self.actions = {"right_arm_joints": object()}

    def _get_action(self, observation, options=None):
        self.calls += 1
        self.model.backbone(observation)
        return self.actions, {"native": True}


class ReferenceServerTest(unittest.TestCase):
    def test_padding_does_not_change_pooled_features(self):
        tokens = torch.tensor([[[1, -7], [999, 999], [3, -3]], [[-1, 99], [-3, 3], [999, 999]]], dtype=torch.bfloat16)
        valid = torch.tensor([[True, False, True], [True, True, False]])
        expected = torch.tensor([[2.0, -5.0, 3.0, -3.0], [-2.0, 51.0, -1.0, 99.0]])
        torch.testing.assert_close(pool_reference_features(tokens, valid), expected)

    def test_reference_request_preserves_native_actions_and_calls_backbone_once(self):
        tags = ModuleType("gr00t.data.embodiment_tags")
        tags.EmbodimentTag = SimpleNamespace(NEW_EMBODIMENT="new_embodiment")
        policies = ModuleType("gr00t.policy.gr00t_policy")
        policies.Gr00tPolicy = _NativePolicy
        with patch.dict(sys.modules, {tags.__name__: tags, policies.__name__: policies}):
            policy = make_reference_policy(Path("unused"), "cpu")
        observation = torch.tensor([[[1.0, -7.0], [999.0, 999.0], [3.0, -3.0]]])
        actions, info = policy._get_action(observation, {"sac_edit_reference": True})
        self.assertIs(actions, policy.actions)
        self.assertEqual(policy.calls, 1)
        self.assertTrue(info["native"])
        torch.testing.assert_close(
            torch.from_numpy(info["reference_features"]), torch.tensor([[2.0, -5.0, 3.0, -3.0]])
        )
        _, info = policy._get_action(observation)
        self.assertNotIn("reference_features", info)


if __name__ == "__main__":
    unittest.main()
