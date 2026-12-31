# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for the Sharpa simulation endpoint; no Isaac Sim app is needed."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from sac.env_server import SharpaCanSortEndpoint


class _Scene:
    def __init__(self, *, success):
        self.unwrapped = self
        self.num_envs = 1
        self.max_episode_length = 500
        self.device = "cpu"
        self.success = success
        self.actions = []
        self.reset_seeds = []
        joints = [f"joint{i}" for i in range(29)]
        cfg = SimpleNamespace(
            asset_name="right_arm",
            joint_names=joints,
            arm_joint_count=7,
            preserve_order=True,
            scale=1.0,
            offset=0.0,
            use_default_offset=False,
            clip=None,
        )
        self.action_manager = SimpleNamespace(
            active_terms=["right_joint_pos"],
            get_term=lambda name: SimpleNamespace(cfg=cfg, action_dim=29),
        )
        arm = SimpleNamespace(name="right_arm", joint_names=joints[:7], preserve_order=True)
        hand = SimpleNamespace(name="right_arm", joint_names=joints[7:], preserve_order=True)
        policy = SimpleNamespace(
            right_arm_joints=SimpleNamespace(params={"asset_cfg": arm}),
            right_hand_joints=SimpleNamespace(params={"asset_cfg": hand}),
        )
        self.cfg = SimpleNamespace(observations=SimpleNamespace(policy=policy))
        soft_high = torch.arange(1, 30, dtype=torch.float32)
        soft = torch.stack((-soft_high, soft_high), dim=-1)[None]
        hard = soft * 3.0
        robot = SimpleNamespace(
            find_joints=lambda names, preserve_order: ([28 - joints.index(name) for name in names], names),
            data=SimpleNamespace(
                soft_joint_pos_limits=SimpleNamespace(torch=soft),
                joint_pos_limits=SimpleNamespace(torch=hard),
            ),
        )
        self.scene = {"right_arm": robot}
        self._image = torch.zeros((1, 512, 512, 3), dtype=torch.uint8)

    def get_language_instruction(self):
        return "Use the right hand."

    def _raw(self, value):
        return {
            "camera_obs": dict.fromkeys(("robot_pov_cam_rgb", "right_wrist_cam_rgb", "front_cam_rgb"), self._image),
            "policy": {
                "right_arm_joints": torch.full((1, 7), float(value)),
                "right_hand_joints": torch.full((1, 22), -float(value)),
            },
        }

    def reset(self, *, seed):
        self.reset_seeds.append(seed)
        return self._raw(1), {}

    def step(self, action):
        self.actions.append(action)
        if len(self.actions) == 1:
            return self._raw(2), torch.tensor([0.0]), torch.tensor([False]), torch.tensor([False]), {}
        return self._raw(4), torch.tensor([float(self.success)]), torch.tensor([True]), torch.tensor([False]), {
            "final_obs": self._raw(3),
        }


class ArenaEndpointTest(unittest.TestCase):
    def test_chunk_stops_at_success_and_reports_final_state_before_autoreset(self):
        env = _Scene(success=True)
        endpoint = SharpaCanSortEndpoint(env, 500, None)
        obs = endpoint.reset(None)
        expected_high = np.concatenate((np.arange(29, 22, -1), 3 * np.arange(22, 0, -1)))
        np.testing.assert_array_equal(obs["joint_target_high"], expected_high)
        self.assertEqual(obs["prompt"], "Use the right hand.")
        self.assertEqual(obs["ego_view"].shape, (512, 512, 3))

        commands = np.stack((np.ones(29), -np.ones(29), np.zeros(29))).astype(np.float32)
        result = endpoint.step(commands, need_obs=True)
        self.assertEqual(result["rewards"], [0.0, 1.0])
        self.assertTrue(result["done"])
        self.assertFalse(result["truncated"])
        self.assertTrue(result["info"]["is_success"])
        self.assertEqual(len(env.actions), 2)
        np.testing.assert_array_equal(env.actions[0].numpy()[0], expected_high)
        np.testing.assert_array_equal(env.actions[1].numpy()[0], -expected_high)
        np.testing.assert_array_equal(result["state"], [3] * 7 + [-3] * 22)
        self.assertIn("error", endpoint.step(commands[:1], need_obs=True))
        np.testing.assert_array_equal(endpoint.reset(None)["state"], [4] * 7 + [-4] * 22)
        self.assertEqual(env.reset_seeds, [None])

    def test_task_failure_truncates_and_a_seeded_reset_overrides_pending_autoreset(self):
        env = _Scene(success=False)
        reseed = Mock()
        endpoint = SharpaCanSortEndpoint(env, 500, reseed)
        endpoint.reset(None)
        result = endpoint.step(np.zeros((3, 29), dtype=np.float32), need_obs=False)
        self.assertEqual(result["rewards"], [0.0, 0.0])
        self.assertFalse(result["done"])
        self.assertTrue(result["truncated"])
        self.assertEqual(result["info"]["terminal_reason"], "task_failure")
        np.testing.assert_array_equal(endpoint.reset(123)["state"], [1] * 7 + [-1] * 22)
        reseed.assert_called_once_with(123)
        self.assertEqual(env.reset_seeds, [None, 123])


if __name__ == "__main__":
    unittest.main()
