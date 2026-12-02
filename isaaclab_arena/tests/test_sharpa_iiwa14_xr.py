# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_sharpa_xr_tracking(simulation_app):
    import gymnasium as gym
    import torch

    from isaaclab_arena.assets.registries import DeviceRegistry
    from isaaclab_arena.embodiments.sharpa_iiwa14_xr_input import (
        FINGER_BENDS,
        FINGERS_VALID,
        HAND_ACTION_DIM,
        WRIST_VALID,
        encode_hand,
    )
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena_environments.sharpa_iiwa14_two_arm_lift_tray_environment import (
        SharpaIiwa14TwoArmLiftTrayEnvironment,
        SharpaIiwa14TwoArmLiftTrayEnvironmentCfg,
    )

    joints = np.zeros((26, 3), dtype=np.float32)
    joints[2:6] = np.array([[0.02, 0.01, 0], [0.04, 0.02, 0], [0.06, 0.03, 0], [0.08, 0.04, 0]])
    for i in range(4):
        joints[6 + 5 * i : 11 + 5 * i, 0] = 0.015 * i
        joints[6 + 5 * i : 11 + 5 * i, 1] = np.linspace(0.02, 0.10, 5)
    orientations = np.tile([0.0, 0.0, 0.0, 1.0], (26, 1))
    valid = np.ones(26, dtype=bool)
    neutral = encode_hand(joints, orientations, valid)
    assert neutral[WRIST_VALID] == neutral[FINGERS_VALID] == 1
    np.testing.assert_allclose(neutral[FINGER_BENDS][1:], 0.0, atol=1e-6)
    joints[8:11] = [[0, 0.04, -0.02], [0, 0.04, -0.04], [0, 0.04, -0.06]]
    bent = encode_hand(joints, orientations, valid)
    np.testing.assert_allclose(bent[FINGER_BENDS][3], np.pi / 2, atol=1e-6)
    valid[8] = False
    partial = encode_hand(joints, orientations, valid)
    assert partial[WRIST_VALID] == 1 and partial[FINGERS_VALID] == 0
    valid[1] = False
    assert not encode_hand(joints, orientations, valid).any()

    arena = SharpaIiwa14TwoArmLiftTrayEnvironment().build(
        SharpaIiwa14TwoArmLiftTrayEnvironmentCfg(teleop_device="openxr", randomize_object_poses=False)
    )
    device_cfg = DeviceRegistry().get_teleop_device_cfg(arena.teleop_device, arena.embodiment)
    graph = device_cfg.pipeline_builder()
    assert graph.output_types()["action"].types[0].shape == (2 * HAND_ACTION_DIM,)
    env = ArenaEnvBuilder(arena, ArenaEnvBuilderCfg(device="cpu", solve_relations=False)).make_registered()
    try:
        env.reset()
        manager = env.unwrapped.action_manager
        assert manager.active_terms == ["left_hand_tracking", "right_hand_tracking"]
        left = manager.get_term("left_hand_tracking")
        right = manager.get_term("right_hand_tracking")
        action = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
        assert action.shape[-1] == 2 * HAND_ACTION_DIM
        env.step(action)
        left_home = left.processed_actions.clone()
        right_home = right.processed_actions.clone()

        action[:, :HAND_ACTION_DIM] = action.new_tensor(neutral)
        env.step(action)
        torch.testing.assert_close(left.processed_actions, left_home)
        action[:, :HAND_ACTION_DIM] = action.new_tensor(bent)
        action[:, 2] += 0.03
        env.step(action)
        assert (left.processed_actions[:, :7] - left_home[:, :7]).abs().max() > 1e-5
        assert left.processed_actions[0, 7 + 3] > left_home[0, 7 + 3]
        torch.testing.assert_close(right.processed_actions, right_home)
        assert (left.processed_actions[:, :7] - left_home[:, :7]).abs().max() <= 1.2 * env.unwrapped.step_dt + 1e-6
        target = left.processed_actions.clone()

        # A headset recenter, followed by valid tracking in another pose, holds and rebases.
        action[:, 0] += 0.5
        env.step(action)
        torch.testing.assert_close(left.processed_actions, target)
        env.step(action)
        torch.testing.assert_close(left.processed_actions, target)
        action[:, WRIST_VALID] = 0.0
        env.step(action)
        torch.testing.assert_close(left.processed_actions, target)
        action[:, WRIST_VALID] = 1.0
        action[:, 0] -= 0.4
        env.step(action)
        torch.testing.assert_close(left.processed_actions, target)
        env.reset()
        env.step(action)
        torch.testing.assert_close(left.processed_actions, left_home)
    finally:
        env.close()
        if arena.name in gym.registry:
            del gym.registry[arena.name]
    return True


def test_sharpa_xr_tracking():
    assert run_function_with_persistent_simulation_app(_test_sharpa_xr_tracking, headless=True)
