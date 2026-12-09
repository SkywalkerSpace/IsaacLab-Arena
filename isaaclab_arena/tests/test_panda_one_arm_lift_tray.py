# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_right_arm_tray(simulation_app, mode, with_cameras=False):
    import torch

    from isaaclab_arena.embodiments.common.arm_mode import ArmMode
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.utils.sharpa_schema import HAND_ACTION_DIM, PANDA_ARM_JOINT_NAMES, TRACKED_FINGER_JOINT_SUFFIXES

    from isaaclab_arena_environments.panda_one_arm_lift_tray_environment import (
        PandaOneArmLiftTrayEnvironment,
        PandaOneArmLiftTrayEnvironmentCfg,
    )

    mimic = mode == "pose"
    arena = PandaOneArmLiftTrayEnvironment().build(
        PandaOneArmLiftTrayEnvironmentCfg(control_mode=mode, enable_cameras=with_cameras, randomize_object_poses=False)
    )
    assert arena.embodiment.arm_mode == ArmMode.SINGLE_ARM
    builder_cfg = ArenaEnvBuilderCfg(device="cpu", solve_relations=False, mimic=mimic)
    wrapped = ArenaEnvBuilder(arena, builder_cfg).make_registered()
    try:
        obs, _ = wrapped.reset()
        env = wrapped.unwrapped
        assert set(env.scene.articulations) == {"right_arm"}
        assert set(env.scene.rigid_objects) == {"obj0", "obj1", "pot"}
        arm_joints = obs["policy"]["right_arm_joints"]
        fingers = obs["policy"]["right_hand_joints"]
        assert arm_joints.shape == (1, len(PANDA_ARM_JOINT_NAMES))
        assert fingers.shape == (1, len(TRACKED_FINGER_JOINT_SUFFIXES))
        assert not any(name.startswith("left_") for name in obs["policy"])
        if mimic:
            assert env.action_manager.active_terms == ["right_hand_tracking"]
            assert env.cfg.demo_recorder_config.record_pre_step_actions is not None
            assert set(env.cfg.subtask_configs) == {"right"}
            assert [
                (subtask.object_ref, subtask.subtask_term_signal) for subtask in env.cfg.subtask_configs["right"]
            ] == [("obj1", "obj1_lifted"), ("pot", "obj1_placed"), ("obj0", "obj0_lifted"), ("pot", None)]
            assert set(env.get_subtask_term_signals()) == {"obj1_lifted", "obj1_placed", "obj0_lifted"}
            pose = env.get_robot_eef_pose("right")[0]
            command = env.target_eef_pose_to_action({"right": pose}, {"right": fingers[0]})
            assert command.shape == (HAND_ACTION_DIM,)
            torch.testing.assert_close(env.action_to_target_eef_pose(command)["right"], pose)
            torch.testing.assert_close(env.actions_to_gripper_actions(command)["right"], fingers[0])
            command = command.unsqueeze(0)
        else:
            assert env.action_manager.active_terms == ["right_joint_pos"]
            command = torch.cat((arm_joints, fingers), dim=-1)
            assert command.shape == (1, 23)
        obs, _, _, _, _ = wrapped.step(command)
        if with_cameras:
            assert env.cfg.image_obs_list == ["robot_pov_cam", "right_wrist_cam", "front_cam"]
            assert set(obs["camera_obs"]) == {"robot_pov_cam_rgb", "right_wrist_cam_rgb", "front_cam_rgb"}
            for name, image in obs["camera_obs"].items():
                assert image.shape == (1, 512, 512, 3), name
                assert image.dtype == torch.uint8, name
                assert image.any(), name
        else:
            assert "camera_obs" not in obs
    finally:
        wrapped.close()
    return True


@pytest.mark.parametrize("mode", ["joint", "pose"])
def test_panda_one_arm_lift_tray(mode):
    assert run_function_with_persistent_simulation_app(_test_right_arm_tray, mode=mode)


@pytest.mark.with_cameras
def test_panda_one_arm_lift_tray_camera_observations():
    assert run_function_with_persistent_simulation_app(
        _test_right_arm_tray, mode="joint", enable_cameras=True, with_cameras=True
    )
