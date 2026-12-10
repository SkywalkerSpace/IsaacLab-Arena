# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_box_lid_mimic_and_recorder(simulation_app):
    import math

    import isaaclab.sim as sim_utils
    import torch
    from isaaclab.utils.math import quat_from_euler_xyz
    from pxr import Usd, UsdPhysics

    from isaaclab_arena.embodiments.sharpa_mimic import SharpaCommandRecorder
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena_environments.panda_one_arm_box_lid_environment import (
        PandaOneArmBoxLidEnvironment,
        PandaOneArmBoxLidEnvironmentCfg,
    )

    arena = PandaOneArmBoxLidEnvironment().build(
        PandaOneArmBoxLidEnvironmentCfg(control_mode="pose", randomize_object_poses=False)
    )
    builder_cfg = ArenaEnvBuilderCfg(device="cpu", solve_relations=False, mimic=True)
    wrapped = ArenaEnvBuilder(arena, builder_cfg).make_registered()
    try:
        obs, _ = wrapped.reset()
        env = wrapped.unwrapped
        assert set(env.scene.articulations) == {"right_arm"}
        assert set(env.scene.rigid_objects) == {"lid", "box"}
        assert env.action_manager.active_terms == ["right_hand_tracking"]
        assert set(env.cfg.subtask_configs) == {"right"}
        assert not env.cfg.task_constraint_configs
        assert [(s.object_ref, s.subtask_term_signal) for s in env.cfg.subtask_configs["right"]] == [
            ("lid", "lid_lifted"),
            ("box", None),
        ]
        assert not obs["subtask_terms"]["lid_lifted"].item()
        lid_height = env.scene["lid"].data.root_link_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
        # The tabletop is at 1 m, and the scaled lid extends 18 mm below its origin.
        torch.testing.assert_close(lid_height, torch.full_like(lid_height, 1.021), atol=0.005, rtol=0.0)

        stage = sim_utils.get_current_stage()
        (lid_path,) = sim_utils.find_matching_prim_paths(env.scene["lid"].cfg.prim_path)
        lid_prims = Usd.PrimRange(stage.GetPrimAtPath(lid_path))
        (lid_body,) = (prim for prim in lid_prims if prim.HasAPI(UsdPhysics.RigidBodyAPI))
        assert lid_body.GetPath().pathString == lid_path
        for name in ("Grip", "LeftPost", "RightPost"):
            collider = stage.GetPrimAtPath(lid_body.GetPath().AppendPath(f"Geometry/box_cleanup_lid/DrawerHandle/{name}"))
            assert collider and collider.HasAPI(UsdPhysics.CollisionAPI)
        (box_path,) = sim_utils.find_matching_prim_paths(env.scene["box"].cfg.prim_path)
        (box_body,) = (
            prim for prim in Usd.PrimRange(stage.GetPrimAtPath(box_path)) if prim.HasAPI(UsdPhysics.RigidBodyAPI)
        )
        assert UsdPhysics.RigidBodyAPI(box_body).GetKinematicEnabledAttr().Get()

        palm = env.get_robot_eef_pose("right")[0]
        fingers = obs["policy"]["right_hand_joints"][0]
        action = env.target_eef_pose_to_action({"right": palm}, {"right": fingers})
        wrapped.step(action.unsqueeze(0))
        recorder = SharpaCommandRecorder(env.cfg.demo_recorder_config.record_pre_step_actions, env)
        key, recorded = recorder.record_pre_step()
        assert key == "actions"
        assert env.action_to_target_eef_pose(recorded)["right"].shape == (1, 4, 4)
        wrapped.reset()

        state = env.scene.get_state(is_relative=True)
        lid = state["rigid_object"]["lid"]
        box = state["rigid_object"]["box"]
        refs = env.get_object_poses(env_ids=[0])
        assert set(refs) == {"lid", "box"}
        for name, ref in refs.items():
            torch.testing.assert_close(ref[:, :3, 3], state["rigid_object"][name]["root_pose"][:, :3])

        (success,) = arena.task.get_termination_cfg().success[0].predicate_sequence
        env_ids = torch.arange(env.num_envs, device=env.device)

        def restore_state():
            env.reset_to(state, env_ids=env_ids, is_relative=True)
            return success.func(env, **success.params).item()

        assert not restore_state()
        lid["root_pose"][:, 2] += 0.17
        assert not restore_state()
        assert env.get_subtask_term_signals(env_ids=[0])["lid_lifted"].item()

        # The rim is 67.5 mm above the box origin and the plate underside is
        # 10.8 mm above the lid origin, in the scaled assets.
        lid["root_pose"][:] = box["root_pose"]
        lid["root_pose"][:, 2] += 0.0567
        lid["root_velocity"].zero_()
        assert restore_state()

        lid["root_pose"][:, 2] += 0.025
        assert not restore_state()  # Hovering above the rim.
        lid["root_pose"][:, 2] -= 0.025
        lid["root_pose"][:, 0] += 0.035
        assert not restore_state()  # Offset from the center.
        lid["root_pose"][:, 0] -= 0.035
        lid["root_velocity"][:, 0] = 0.20
        assert not restore_state()  # Still moving.
        lid["root_velocity"].zero_()

        zero = lid["root_pose"].new_zeros(1)
        lid["root_pose"][:, 3:] = quat_from_euler_xyz(zero, zero, zero + math.pi / 4)
        assert not restore_state()  # Corners misaligned with the square rim.
        lid["root_pose"][:, 3:] = quat_from_euler_xyz(zero, zero, zero + math.pi / 2)
        assert restore_state()  # A quarter turn still fits.
        lid["root_pose"][:, 3:] = quat_from_euler_xyz(zero + math.pi, zero, zero)
        assert not restore_state()  # Upside down.

        obs, _ = wrapped.reset()
        assert not obs["subtask_terms"]["lid_lifted"].item()
        assert not success.func(env, **success.params).item()
    finally:
        wrapped.close()
    return True


def test_panda_one_arm_box_lid_mimic_and_recorder():
    assert run_function_with_persistent_simulation_app(_test_box_lid_mimic_and_recorder)


def _test_box_lid_joint_rollout(simulation_app, with_cameras=False):
    import torch

    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena_environments.panda_one_arm_box_lid_environment import (
        PandaOneArmBoxLidEnvironment,
        PandaOneArmBoxLidEnvironmentCfg,
    )

    arena = PandaOneArmBoxLidEnvironment().build(PandaOneArmBoxLidEnvironmentCfg(enable_cameras=with_cameras))
    wrapped = ArenaEnvBuilder(arena, ArenaEnvBuilderCfg(device="cpu", solve_relations=False)).make_registered()
    try:
        obs, _ = wrapped.reset()
        env = wrapped.unwrapped
        assert env.action_manager.active_terms == ["right_joint_pos"]
        policy = obs["policy"]
        action = torch.cat((policy["right_arm_joints"], policy["right_hand_joints"]), dim=-1)
        assert action.shape == (1, 23)
        obs, _, terminated, truncated, _ = wrapped.step(action)
        assert not (terminated | truncated).any()
        if with_cameras:
            assert env.cfg.image_obs_list == ["robot_pov_cam", "right_wrist_cam", "front_cam"]
            assert set(obs["camera_obs"]) == {"robot_pov_cam_rgb", "right_wrist_cam_rgb", "front_cam_rgb"}
    finally:
        wrapped.close()
    return True


def test_panda_one_arm_box_lid_joint_rollout():
    assert run_function_with_persistent_simulation_app(_test_box_lid_joint_rollout)


@pytest.mark.with_cameras
def test_panda_one_arm_box_lid_camera_rollout():
    assert run_function_with_persistent_simulation_app(_test_box_lid_joint_rollout, with_cameras=True)
