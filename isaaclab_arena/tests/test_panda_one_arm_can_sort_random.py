# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_right_arm_can_sort(simulation_app, mode):
    import torch

    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg

    from isaaclab_arena_environments.panda_one_arm_can_sort_random_environment import (
        PandaOneArmCanSortRandomEnvironment,
        PandaOneArmCanSortRandomEnvironmentCfg,
    )

    mimic = mode == "pose"
    arena = PandaOneArmCanSortRandomEnvironment().build(PandaOneArmCanSortRandomEnvironmentCfg(control_mode=mode))
    cfg = ArenaEnvBuilderCfg(device="cpu", solve_relations=False, mimic=mimic)
    wrapped = ArenaEnvBuilder(arena, cfg).make_registered()
    try:
        obs, _ = wrapped.reset()
        env = wrapped.unwrapped
        assert set(env.scene.articulations) == {"right_arm"}
        assert set(env.scene.rigid_objects) == {
            "blue_can", "red_can", "blue_box", "red_box", "blue_can_holder", "red_can_holder"
        }
        assert not obs["subtask_terms"]["right_lifted"].item()
        joints = obs["policy"]["right_hand_joints"]
        if not mimic:
            assert env.action_manager.active_terms == ["right_joint_pos"]
            wrapped.step(torch.cat((obs["policy"]["right_arm_joints"], joints), dim=-1))
            return True

        assert env.action_manager.active_terms == ["right_hand_tracking"]
        assert set(env.cfg.subtask_configs) == {"right"}
        assert [(s.object_ref, s.subtask_term_signal) for s in env.cfg.subtask_configs["right"]] == [
            ("can", "right_lifted"), ("target_box", None)
        ]
        poses = env.get_object_poses()
        color = "blue" if poses["blue_can_holder"][0, 0, 3] < poses["red_can_holder"][0, 0, 3] else "red"
        wrong_color = "red" if color == "blue" else "blue"
        for can_color in ("blue", "red"):
            torch.testing.assert_close(
                poses[f"{can_color}_can"][..., :2, 3], poses[f"{can_color}_can_holder"][..., :2, 3]
            )
        torch.testing.assert_close(poses["can"], poses[f"{color}_can"])
        torch.testing.assert_close(poses["target_box"], poses[f"{color}_box"])
        pose = env.get_robot_eef_pose("right")[0]
        command = env.target_eef_pose_to_action({"right": pose}, {"right": joints[0]})
        wrapped.step(command.unsqueeze(0))

        terminations = arena.task.get_termination_cfg()
        (matching,) = terminations.success[0].predicate_sequence
        wrong = terminations.failures["can_in_wrong_box"]
        state = env.scene.get_state(is_relative=True)
        props = state["rigid_object"]
        can = props[f"{color}_can"]
        can["root_velocity"].zero_()
        for box_color in (color, wrong_color):
            tray = props[f"{box_color}_box"]
            can["root_pose"][:, :3] = tray["root_pose"][:, :3]
            # The upright can root is 90 mm above its bottom; the tray floor is 15 mm below its root.
            can["root_pose"][:, 2] += 0.075
            env.reset_to(state, env_ids=torch.arange(env.num_envs, device=env.device), is_relative=True)
            assert matching.func(env, **matching.params).item() == (box_color == color)
            assert wrong.func(env, **wrong.params).item() == (box_color == wrong_color)
            poses = env.get_object_poses()
            torch.testing.assert_close(poses["can"], poses[f"{color}_can"])
            torch.testing.assert_close(poses["target_box"], poses[f"{color}_box"])
    finally:
        wrapped.close()
    return True


@pytest.mark.parametrize("mode", ["joint", "pose"])
def test_panda_one_arm_can_sort_random(mode):
    assert run_function_with_persistent_simulation_app(_test_right_arm_can_sort, mode=mode)
