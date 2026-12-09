# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU-only checks for the Panda adapter (no Ray, Isaac Sim, or model weights)."""

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from panda_can_sort_rlinf import _env_class, convert_actions, convert_observations, pack_observations


def arena_observation(offset=0):
    return {
        "camera_obs": {
            "robot_pov_cam_rgb": torch.full((2, 3, 4, 3), offset + 1, dtype=torch.uint8),
            "right_wrist_cam_rgb": torch.full((2, 3, 4, 3), offset + 2, dtype=torch.uint8),
            "front_cam_rgb": torch.full((2, 3, 4, 3), offset + 3, dtype=torch.uint8),
        },
        "policy": {
            "right_hand_joints": torch.full((2, 16), offset + 5.0),
            "right_arm_joints": torch.full((2, 7), offset + 4.0),
        },
    }


class PandaAdapterTest(unittest.TestCase):
    def test_observations_preserve_view_and_joint_order(self):
        packed = pack_observations(arena_observation(), "Sort the can")
        packed["states"] = packed["states"].to(torch.bfloat16)  # RLinf casts before calling the converter.
        obs = convert_observations(packed)
        for view, value in (("ego_view", 1), ("right_wrist", 2), ("front_view", 3)):
            np.testing.assert_array_equal(obs[f"video.{view}"], np.full((2, 1, 3, 4, 3), value, dtype=np.uint8))
        np.testing.assert_array_equal(obs["state.right_arm_joints"], np.full((2, 1, 7), 4.0))
        np.testing.assert_array_equal(obs["state.right_hand_joints"], np.full((2, 1, 16), 5.0))
        self.assertEqual(obs["annotation.human.action.task_description"], ["Sort the can"] * 2)

    def test_decoded_joint_targets_preserve_order_and_range(self):
        action = convert_actions(
            {
                "right_hand_joints": np.full((2, 16, 16), 2.25),
                "right_arm_joints": np.full((2, 16, 7), -2.25),
            },
            chunk_size=1,
        )
        self.assertEqual(action.shape, (2, 1, 23))
        self.assertEqual(action.dtype, np.float32)
        np.testing.assert_array_equal(action[..., :7], -2.25)
        np.testing.assert_array_equal(action[..., 7:], 2.25)

    def test_rejects_missing_or_missized_modalities(self):
        obs = arena_observation()
        del obs["camera_obs"]["front_cam_rgb"]
        with self.assertRaisesRegex(KeyError, "front_cam_rgb"):
            pack_observations(obs, "Sort the can")
        with self.assertRaisesRegex(ValueError, "right_arm_joints"):
            convert_actions({"right_arm_joints": np.zeros((2, 16, 6)), "right_hand_joints": np.zeros((2, 16, 16))})

    def test_native_autoreset_preserves_terminal_obs_and_distinguishes_failure(self):
        class BaseEnv:
            def _record_metrics(self, reward, terminated, info):
                return {"episode": {"success_once": reward > 0}}

            def _reset_metrics(self, env_ids):
                self.metrics_reset_ids = env_ids

        module_name = "rlinf.envs.isaaclab.isaaclab_env"
        module = ModuleType(module_name)
        module.IsaaclabBaseEnv = BaseEnv
        with patch.dict(sys.modules, {module_name: module}):
            env_type = _env_class()
        env = env_type.__new__(env_type)
        env.device = "cpu"
        env.num_envs = 2
        env.task_description = "Sort the can"
        env._elapsed_steps = torch.tensor([4, 4])
        env.env = SimpleNamespace(
            step=lambda actions: (
                arena_observation(),
                torch.tensor([1.0, 0.0]),
                torch.tensor([True, True]),  # correct placement and wrong tray both terminate
                torch.tensor([False, False]),
                {"final_obs": arena_observation(offset=20)},
            )
        )
        observations, rewards, terminated, truncated, infos = env.chunk_step(torch.zeros(2, 1, 23))
        torch.testing.assert_close(rewards, torch.tensor([[1.0], [0.0]]))
        torch.testing.assert_close(terminated, torch.tensor([[True], [True]]))
        self.assertFalse(truncated.any())
        info = infos[0]
        torch.testing.assert_close(info["final_info"]["episode"]["success_once"], torch.tensor([True, False]))
        self.assertEqual(observations[0]["main_images"][0, 0, 0, 0].item(), 1)
        self.assertEqual(info["final_observation"]["main_images"][0, 0, 0, 0].item(), 21)
        torch.testing.assert_close(env.metrics_reset_ids, torch.tensor([0, 1]))
        with self.assertRaises(ValueError):
            env.chunk_step(torch.zeros(2, 16, 23))


if __name__ == "__main__":
    unittest.main()
