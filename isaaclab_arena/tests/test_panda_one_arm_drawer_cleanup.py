# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_drawer_cleanup(simulation_app, mode):
    import torch

    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena_environments.gr1_two_arm_drawer_cleanup_environment import DRAWER_JOINT_NAME
    from isaaclab_arena_environments.panda_one_arm_drawer_cleanup_environment import (
        PandaOneArmDrawerCleanupEnvironment,
        PandaOneArmDrawerCleanupEnvironmentCfg,
    )

    mimic = mode == "pose"
    arena = PandaOneArmDrawerCleanupEnvironment().build(
        PandaOneArmDrawerCleanupEnvironmentCfg(control_mode=mode, randomize_object_poses=False)
    )
    builder_cfg = ArenaEnvBuilderCfg(device="cpu", solve_relations=False, mimic=mimic)
    wrapped = ArenaEnvBuilder(arena, builder_cfg).make_registered()
    try:
        obs, _ = wrapped.reset()
        env = wrapped.unwrapped
        assert set(env.scene.articulations) == {"right_arm", "drawer"}
        assert set(env.scene.rigid_objects) == {"mug"}
        assert not any(signal.item() for signal in obs["subtask_terms"].values())
        fingers = obs["policy"]["right_hand_joints"]
        if not mimic:
            assert env.action_manager.active_terms == ["right_joint_pos"]
            wrapped.step(torch.cat((obs["policy"]["right_arm_joints"], fingers), dim=-1))
            return True

        assert env.action_manager.active_terms == ["right_hand_tracking"]
        assert set(env.cfg.subtask_configs) == {"right"}
        assert [(s.object_ref, s.subtask_term_signal) for s in env.cfg.subtask_configs["right"]] == [
            ("cabinet", "drawer_opened"),
            ("mug", "mug_lifted"),
            ("drawer_slide", "mug_placed"),
            ("drawer_slide", None),
        ]
        assert not env.cfg.task_constraint_configs
        pose = env.get_robot_eef_pose("right")[0]
        command = env.target_eef_pose_to_action({"right": pose}, {"right": fingers[0]})
        wrapped.step(command.unsqueeze(0))
        wrapped.reset()

        (success,) = arena.task.get_termination_cfg().success[0].predicate_sequence
        state = env.scene.get_state(is_relative=True)
        drawer = state["articulation"]["drawer"]
        mug = state["rigid_object"]["mug"]
        joint_id = env.scene["drawer"].joint_names.index(DRAWER_JOINT_NAME)
        closed_poses = env.get_object_poses()
        assert not success.func(env, **success.params).item()

        def restore_state():
            env.reset_to(state, env_ids=torch.arange(env.num_envs, device=env.device), is_relative=True)
            return {name for name, value in env.get_subtask_term_signals(env_ids=[0]).items() if value.item()}

        drawer["joint_position"][:, joint_id] = -0.17
        assert restore_state() == {"drawer_opened"}
        open_poses = env.get_object_poses(env_ids=[0])
        torch.testing.assert_close(open_poses["cabinet"], closed_poses["cabinet"])
        torch.testing.assert_close(
            open_poses["drawer_slide"][0, :3, 3] - closed_poses["drawer_slide"][0, :3, 3],
            torch.tensor([0.0, -0.17, 0.0], device=env.device),
            atol=1e-4,
            rtol=0,
        )
        mug["root_pose"][:, 2] += 0.10
        assert restore_state() == {"drawer_opened", "mug_lifted"}

        # The mug floor and handle should fit at this link-relative floor point in the stock USDs.
        mug_offset = mug["root_pose"].new_tensor((0.0, -0.015, -0.0087))
        mug["root_pose"][:, :3] = open_poses["drawer_slide"][:, :3, 3] + mug_offset
        mug["root_velocity"].zero_()
        assert restore_state() == {"drawer_opened", "mug_placed"}
        assert not success.func(env, **success.params).item()

        drawer["joint_position"][:, joint_id] = 0.0
        mug["root_pose"][:, :3] = closed_poses["drawer_slide"][:, :3, 3] + mug_offset
        restore_state()
        assert success.func(env, **success.params).item()
        mug["root_pose"][:, 2] += 0.03
        restore_state()
        assert not success.func(env, **success.params).item()
        wrapped.reset()
        assert abs(env.scene["drawer"].data.joint_pos.torch[0, joint_id].item()) < 0.01
    finally:
        wrapped.close()
    return True


@pytest.mark.parametrize("mode", ["joint", "pose"])
def test_panda_one_arm_drawer_cleanup(mode):
    assert run_function_with_persistent_simulation_app(_test_drawer_cleanup, mode=mode)
