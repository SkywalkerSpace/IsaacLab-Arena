# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_pouring(simulation_app):
    import torch

    from isaaclab_arena.assets.registries import EnvironmentRegistry
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena_environments.panda_one_arm_pouring_environment import PandaOneArmPouringEnvironmentCfg

    cfg = PandaOneArmPouringEnvironmentCfg(control_mode="pose")
    factory = EnvironmentRegistry().get_factory_type_for_cfg(cfg)
    arena = factory().build(cfg)
    assert arena.name == "panda_one_arm_pouring"
    builder_cfg = ArenaEnvBuilderCfg(device="cpu", solve_relations=False, mimic=True)
    wrapped = ArenaEnvBuilder(arena, builder_cfg).make_registered()
    try:
        wrapped.reset()
        env = wrapped.unwrapped
        assert set(env.scene.articulations) == {"right_arm"}
        assert env.action_manager.active_terms == ["right_hand_tracking"]
        assert set(env.cfg.subtask_configs) == {"right"}
        assert not env.cfg.task_constraint_configs
        stages = env.cfg.subtask_configs["right"]
        assert [(stage.object_ref, stage.subtask_term_signal) for stage in stages] == [
            ("cup", "cup_lifted"),
            ("bowl", "ball_in_bowl"),
            ("cup_holder", "cup_parked"),
            ("bowl", "bowl_lifted"),
            ("pad", None),
        ]
        initial_poses = env.get_object_poses()
        assert set(initial_poses) == {"ball", "cup", "cup_holder", "bowl", "pad"}
        wrapped.reset()
        poses = env.get_object_poses()
        assert not torch.allclose(poses["cup"], initial_poses["cup"])
        torch.testing.assert_close(poses["pad"], initial_poses["pad"])
        torch.testing.assert_close(poses["cup"][:, :2, 3], poses["cup_holder"][:, :2, 3])
        torch.testing.assert_close(poses["cup"][:, :2, 3], poses["ball"][:, :2, 3])
        torch.testing.assert_close(poses["cup"][:, :3, :3], poses["cup_holder"][:, :3, :3])
        assert not any(value.item() for value in env.get_subtask_term_signals().values())

        palm = env.get_robot_eef_pose("right")[0]
        fingers = env.obs_buf["policy"]["right_hand_joints"][0]
        command = env.target_eef_pose_to_action({"right": palm}, {"right": fingers}).unsqueeze(0)
        torch.testing.assert_close(env.action_to_target_eef_pose(command)["right"][0], palm)

        state = env.scene.get_state(is_relative=True)
        props = state["rigid_object"]
        cup, bowl, ball, pad = (props[name]["root_pose"] for name in ("cup", "bowl", "ball", "pad"))
        parked_cup = cup.clone()
        original_ball = ball.clone()
        env_ids = torch.arange(env.num_envs, device=env.device)

        def restore_and_step(num_steps):
            env.reset_to(state, env_ids=env_ids, is_relative=True)
            for _ in range(num_steps):
                _, _, terminated, truncated, _ = wrapped.step(command)
                assert not truncated.item()
                if terminated.item():
                    return True, set()
            return False, {name for name, value in env.get_subtask_term_signals().items() if value.item()}

        cup[:, 2] += 0.09
        ball[:, 2] += 0.09
        assert restore_and_step(1) == (False, {"cup_lifted"})

        # Put the empty cup to the side. The ball should physically settle into the authored bowl cavity.
        cup.copy_(parked_cup)
        cup[:, 0] += 0.11
        ball[:, :3] = bowl[:, :3]
        ball[:, 2] += 0.01
        assert restore_and_step(12) == (False, {"ball_in_bowl"})

        cup.copy_(parked_cup)
        assert restore_and_step(12) == (False, {"ball_in_bowl", "cup_parked"})

        # In the stock USDs the pad is 20 mm tall and the bowl root is 21.5 mm above its bottom.
        bowl[:, :3] = pad[:, :3]
        bowl[:, 2] += 0.0315
        ball.copy_(original_ball)
        assert restore_and_step(12)[0] is False  # An empty bowl on the pad is not a success.
        ball[:, :3] = bowl[:, :3]
        ball[:, 2] += 0.01
        assert restore_and_step(12)[0] is True
    finally:
        wrapped.close()
    return True


def test_panda_one_arm_pouring():
    assert run_function_with_persistent_simulation_app(_test_pouring)
