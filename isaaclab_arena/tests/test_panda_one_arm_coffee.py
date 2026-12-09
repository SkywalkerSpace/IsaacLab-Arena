# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_coffee_mimic(simulation_app):
    import torch

    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena_environments.panda_one_arm_coffee_environment import (
        PandaOneArmCoffeeEnvironment,
        PandaOneArmCoffeeEnvironmentCfg,
    )

    arena = PandaOneArmCoffeeEnvironment().build(
        PandaOneArmCoffeeEnvironmentCfg(control_mode="pose", randomize_object_poses=False)
    )
    builder_cfg = ArenaEnvBuilderCfg(device="cpu", solve_relations=False, mimic=True)
    wrapped = ArenaEnvBuilder(arena, builder_cfg).make_registered()
    try:
        obs, _ = wrapped.reset()
        env = wrapped.unwrapped
        assert set(env.scene.articulations) == {"right_arm", "coffee_machine"}
        assert set(env.scene.rigid_objects) == {"coffee_pod"}
        assert env.action_manager.active_terms == ["right_hand_tracking"]
        assert set(env.cfg.subtask_configs) == {"right"}
        assert not env.cfg.task_constraint_configs
        assert [(s.object_ref, s.subtask_term_signal) for s in env.cfg.subtask_configs["right"]] == [
            ("coffee_pod", "pod_lifted"),
            ("coffee_machine", "pod_seated"),
            ("coffee_machine", None),
        ]
        assert not any(signal.item() for signal in obs["subtask_terms"].values())
        palm = env.get_robot_eef_pose("right")[0]
        fingers = obs["policy"]["right_hand_joints"][0]
        action = env.target_eef_pose_to_action({"right": palm}, {"right": fingers})
        wrapped.step(action.unsqueeze(0))
        wrapped.reset()

        refs = env.get_object_poses(env_ids=[0])
        (success,) = arena.task.get_termination_cfg().success[0].predicate_sequence
        state = env.scene.get_state(is_relative=True)
        machine = state["articulation"]["coffee_machine"]
        pod = state["rigid_object"]["coffee_pod"]
        assert set(refs) == {"coffee_pod", "coffee_machine"}
        torch.testing.assert_close(refs["coffee_machine"][:, :3, 3], machine["root_pose"][:, :3])
        assert machine["joint_position"].item() > 1.9

        def restore_state():
            env.reset_to(state, env_ids=torch.arange(env.num_envs, device=env.device), is_relative=True)
            return env.get_subtask_term_signals(env_ids=[0])

        pod["root_pose"][:, 2] += 0.05
        signals = restore_state()
        assert signals["pod_lifted"].item() and not signals["pod_seated"].item()

        # Stock holder center is +127.32 mm along machine Y. The machine faces -Y; the
        # floor and half-height of the upright pod put the seated pod root 84.7 mm above the base frame.
        offset = pod["root_pose"].new_tensor((0.0, -0.12732, 0.0847))
        pod["root_pose"][:, :3] = machine["root_pose"][:, :3] + offset
        pod["root_velocity"].zero_()
        assert restore_state()["pod_seated"].item()
        assert not success.func(env, **success.params).item()
        machine["joint_position"].zero_()
        assert restore_state()["pod_seated"].item()
        assert success.func(env, **success.params).item()
        pod["root_pose"][:, 2] += 0.04
        assert not restore_state()["pod_seated"].item()
        assert not success.func(env, **success.params).item()
        wrapped.reset()
        assert env.scene["coffee_machine"].data.joint_pos.torch.item() > 1.9
    finally:
        wrapped.close()
    return True


def test_panda_one_arm_coffee_mimic():
    assert run_function_with_persistent_simulation_app(_test_coffee_mimic)
