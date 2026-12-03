# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_sharpa_xr_tracking(simulation_app):
    import gymnasium as gym
    import torch
    from isaaclab.utils.math import axis_angle_from_quat, matrix_from_quat, quat_conjugate, quat_mul
    from pxr import Usd, UsdPhysics, UsdShade

    from isaaclab_arena.assets.registries import DeviceRegistry
    from isaaclab_arena.embodiments.sharpa_iiwa14_xr_action import _recover_position_at_joint_limits
    from isaaclab_arena.embodiments.sharpa_iiwa14_xr_input import (
        FINGER_BENDS,
        FINGERS_VALID,
        HAND_ACTION_DIM,
        WRIST_VALID,
        encode_hand,
    )
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.utils.sharpa_iiwa14_schema import JOINT_ACTION_TERMS, JOINT_FEATURE_GROUPS
    from isaaclab_arena_environments.sharpa_iiwa14_two_arm_lift_tray_environment import (
        SharpaIiwa14TwoArmLiftTrayEnvironment,
        SharpaIiwa14TwoArmLiftTrayEnvironmentCfg,
    )

    joints = np.zeros((26, 3), dtype=np.float32)
    joints[2:6] = [-0.03, 0.01, 0] + np.arange(4)[:, None] * [-0.02, 0, 0]
    for i in range(4):
        joints[6 + 5 * i : 11 + 5 * i, 0] = 0.015 * (i - 1)
        joints[6 + 5 * i : 11 + 5 * i, 1] = np.linspace(0.02, 0.10, 5)
    orientations = np.tile([0.0, 0.0, 0.0, 1.0], (26, 1))
    valid = np.ones(26, dtype=bool)
    neutral = encode_hand(joints, orientations, valid, "right")
    # Synthetic left skeleton (opposite chirality); robot poses are never reflected.
    left_neutral = encode_hand(joints * [-1, 1, 1], orientations, valid, "left")
    assert neutral[WRIST_VALID] == neutral[FINGERS_VALID] == 1
    np.testing.assert_allclose(neutral[FINGER_BENDS], 0.0, atol=1e-6)

    # Tilt the thumb base without curling the rest of the thumb.
    joints[2:6] += np.arange(4)[:, None] * [0.0, 0.005, 0.0]
    tilted = encode_hand(joints, orientations, valid, "right")
    np.testing.assert_allclose(tilted[FINGER_BENDS][:-1], 0.0, atol=1e-6)
    np.testing.assert_allclose(tilted[FINGER_BENDS][-1], np.arctan(0.25), atol=1e-6)

    # The same index curl and thumb sweep should give equivalent bends on either human hand.
    joints[2:6] += np.arange(4)[:, None] * [0.0, 0.0, -0.01]
    joints[8:11] = [[-0.015, 0.04, z] for z in (-0.02, -0.04, -0.06)]
    bent = encode_hand(joints, orientations, valid, "right")
    np.testing.assert_allclose(bent[FINGER_BENDS][0], np.arctan(0.5), atol=1e-6)
    np.testing.assert_allclose(bent[FINGER_BENDS][3], np.pi / 2, atol=1e-6)
    left_bent = encode_hand(joints * [-1, 1, 1], orientations, valid, "left")
    np.testing.assert_allclose(left_bent[FINGER_BENDS], bent[FINGER_BENDS], atol=1e-6)
    valid[8] = False
    partial = encode_hand(joints, orientations, valid, "right")
    assert partial[WRIST_VALID] == 1 and partial[FINGERS_VALID] == 0
    valid[1] = False
    assert not encode_hand(joints, orientations, valid, "right").any()

    # Mirrored elbows demand motion beyond opposite limits. The other axis can still
    # translate the palms. A wrist-only request or an invalid packet must not take that path.
    position = torch.zeros((4, 7))
    position[:, 3] = torch.tensor([-2.0, 2.0, -2.0, 2.0])
    desired = position.clone()
    desired[:, 3] *= 1.05
    limits = torch.tensor([-2.0, 2.0]).expand(4, 7, 2)
    jacobian = torch.zeros((4, 3, 7))
    jacobian[:, 1, 0] = 0.25
    error = torch.tensor([[0.0, -0.08, 0.0], [0.0, -0.08, 0.0], [0.0, 0.0, 0.0], [0.0, -0.08, 0.0]])
    moving = torch.tensor([True, True, True, False])
    recovered = _recover_position_at_joint_limits(desired, position, limits, jacobian, error, moving)
    torch.testing.assert_close(recovered[:, 3], position[:, 3])
    torch.testing.assert_close(recovered[2:], position[2:])
    assert torch.all((recovered[:2, 0] - position[:2, 0]) * 0.25 < -0.07)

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

        bases = {}
        palm_links = {}
        forearm_links = {}
        scene = env.unwrapped.scene
        for side in ("left", "right"):
            arm = scene[f"{side}_arm"]
            arm_path = f"{scene.env_prim_paths[0]}/{side.title()}Arm"
            arm_prim = scene.stage.GetPrimAtPath(arm_path)
            palm_prim = next(
                prim
                for prim in Usd.PrimRange(arm_prim)
                if prim.GetName() == f"{side}_hand_C_MC" and prim.HasAPI(UsdPhysics.RigidBodyAPI)
            )
            colliders = [prim for prim in Usd.PrimRange(palm_prim) if prim.HasAPI(UsdPhysics.CollisionAPI)]
            assert colliders, f"{side} hand has no colliders"
            for collider in colliders:
                bound, _ = UsdShade.MaterialBindingAPI(collider).ComputeBoundMaterial("physics")
                assert str(bound.GetPath()) == f"{arm_path}/HandGripMaterial"
            palm_ids, _ = arm.find_bodies(f"{side}_hand_C_MC")
            root_pos = arm.data.root_link_pos_w.torch[0] - scene.env_origins[0]
            torch.testing.assert_close(root_pos, action.new_tensor(arm.cfg.init_state.pos), atol=1e-3, rtol=0)
            positions = arm.data.body_link_pos_w.torch[0] - scene.env_origins[0]
            palm_pos = positions[palm_ids[0]]
            sign = -1 if side == "left" else 1
            expected_palm = action.new_tensor([sign * 0.25, 0.41, 1.20])
            torch.testing.assert_close(palm_pos, expected_palm, atol=0.02, rtol=0)
            link_ids, _ = arm.find_bodies(["iiwa14_link_2", "iiwa14_link_4", "iiwa14_link_6"], preserve_order=True)
            shoulder, elbow, wrist = positions[link_ids]
            # The upper arm rises and the forearm slopes down toward the table.
            assert shoulder[1] < elbow[1] < wrist[1]
            assert elbow[2] > shoulder[2] and elbow[2] > wrist[2]
            assert sign * (elbow[0] - root_pos[0]) > 0.08
            forearm_links[side] = (arm, link_ids[1:])
            palm_links[side] = (arm, palm_ids[0])
            palm_axes = matrix_from_quat(arm.data.body_link_quat_w.torch[0, palm_ids[0]])
            bases[side] = matrix_from_quat(arm.data.root_link_quat_w.torch[0])
            assert bases[side][0, 0] < 0  # Left +X and right -X tilt outward in world XY.
            torch.testing.assert_close(palm_axes[:, 0], action.new_tensor([-sign, 0, 0]), atol=0.03, rtol=0)
            torch.testing.assert_close(palm_axes[:, 2], action.new_tensor([0, 1, 0]), atol=0.03, rtol=0)
        torch.testing.assert_close(bases["left"], bases["right"].T, atol=1e-3, rtol=0)

        action[:, :HAND_ACTION_DIM] = action.new_tensor(left_neutral)
        env.step(action)
        torch.testing.assert_close(left.processed_actions, left_home)
        action[:, :HAND_ACTION_DIM] = action.new_tensor(left_bent)
        action[:, 2] += 0.03
        env.step(action)
        assert (left.processed_actions[:, :7] - left_home[:, :7]).abs().max() > 1e-5
        assert left.processed_actions[0, 7 + 3] > left_home[0, 7 + 3]
        assert left.processed_actions[0, -1] > left_home[0, -1]  # Thumb CMC_AA
        torch.testing.assert_close(right.processed_actions, right_home)
        delta = (left.processed_actions - left_home).abs()
        dt = env.unwrapped.step_dt
        assert delta[:, :7].max() <= left.cfg.arm_speed_rad_s * dt + 1e-6
        assert delta[:, 7:].max() <= left.cfg.finger_speed_rad_s * dt + 1e-6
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

        # Both arms must physically follow the same world-space wrist motion, not just change joint targets.
        env.reset()
        action[0] = action.new_tensor(np.concatenate((left_neutral, neutral)))
        palm_refs = {}
        for side, (arm, palm_id) in palm_links.items():
            p = arm.data.body_link_pos_w.torch[0, palm_id].clone()
            q = arm.data.body_link_quat_w.torch[0, palm_id].clone()
            palm_refs[side] = (p, q)
        env.step(action)  # Calibrate at the current simulated palm pose.
        hands = action.view(2, HAND_ACTION_DIM)
        displacement = action.new_tensor([0.07, 0.02, -0.08])
        rotation = action.new_tensor([0.0, 0.0, np.sin(0.15), np.cos(0.15)])
        hands[:, :3] += displacement
        hands[:, 3:7] = rotation
        for _ in range(120):
            env.step(action)

        for side, (arm, palm_id) in palm_links.items():
            p_ref, q_ref = palm_refs[side]
            p_goal = p_ref + displacement
            q_goal = quat_mul(rotation, q_ref)
            arm_term = manager.get_term(f"{side}_hand_tracking")
            command_p = arm_term.command_actions[0, :3] + env.unwrapped.scene.env_origins[0]
            torch.testing.assert_close(command_p, p_goal, atol=1e-4, rtol=0)
            p_error = p_goal - arm.data.body_link_pos_w.torch[0, palm_id]
            q_error = quat_mul(q_goal, quat_conjugate(arm.data.body_link_quat_w.torch[0, palm_id]))
            assert p_error.norm().item() < 0.02, f"{side} palm position error: {p_error}"
            assert axis_angle_from_quat(q_error).norm().item() < 0.12, f"{side} palm orientation error: {q_error}"

        # Both wrists reach toward their own pickup slots at once. Check the elbow and
        # wrist link positions throughout the descent, not just the palm goals.
        env.reset()
        hands[0] = action.new_tensor(left_neutral)
        hands[1] = action.new_tensor(neutral)
        env.step(action)
        pickup_goals = action.new_tensor([[-0.15, 0.45, 1.11], [0.15, 0.45, 1.11]])
        pickup_start_w = torch.stack(
            [arm.data.body_link_pos_w.torch[0, palm_id] for arm, palm_id in palm_links.values()]
        )
        displacement = pickup_goals + scene.env_origins[0] - pickup_start_w
        for step in range(100):
            if step < 10:
                hands[:, :3] += displacement / 10
            env.step(action)
            for sign, (arm, link_ids) in zip((-1, 1), forearm_links.values()):
                elbow_x, wrist_x = arm.data.body_link_pos_w.torch[0, link_ids, 0] - scene.env_origins[0, 0]
                assert sign * elbow_x > 0.26
                assert sign * wrist_x > 0.09
        for i, (arm, palm_id) in enumerate(palm_links.values()):
            actual = arm.data.body_link_pos_w.torch[0, palm_id] - scene.env_origins[0]
            torch.testing.assert_close(actual, pickup_goals[i], atol=0.02, rtol=0)

        # Retract from home first, then reach the far pickup row without recalibrating XR.
        env.reset()
        hands[0] = action.new_tensor(left_neutral)
        hands[1] = action.new_tensor(neutral)
        env.step(action)
        p_home_w = torch.stack([arm.data.body_link_pos_w.torch[0, palm_id] for arm, palm_id in palm_links.values()])
        for arm, _ in palm_links.values():
            j4_ids, _ = arm.find_joints("iiwa14_joint_4")
            q_home = arm.data.default_joint_pos.torch[0, j4_ids]
            lower, upper = arm.data.joint_pos_limits.torch[0, j4_ids].unbind(dim=-1)
            assert torch.all(torch.minimum(q_home - lower, upper - q_home) > np.deg2rad(20))

        previous_goal_w = p_home_w
        for goals in ([[-0.25, 0.33, 1.20], [0.25, 0.33, 1.20]], [[-0.15, 0.55, 1.14], [0.15, 0.55, 1.14]]):
            goal_w = action.new_tensor(goals) + scene.env_origins[0]
            increment = (goal_w - previous_goal_w) / 10
            for step in range(80):
                if step < 10:
                    hands[:, :3] += increment
                env.step(action)
            for i, (arm, palm_id) in enumerate(palm_links.values()):
                actual_w = arm.data.body_link_pos_w.torch[0, palm_id]
                torch.testing.assert_close(actual_w, goal_w[i], atol=0.025, rtol=0)
            previous_goal_w = goal_w
        recorded_targets = torch.cat((left.processed_actions, right.processed_actions), dim=-1)
    finally:
        env.close()
        if arena.name in gym.registry:
            del gym.registry[arena.name]

    arena = SharpaIiwa14TwoArmLiftTrayEnvironment().build(
        SharpaIiwa14TwoArmLiftTrayEnvironmentCfg(control_mode="joint", randomize_object_poses=False)
    )
    env = ArenaEnvBuilder(arena, ArenaEnvBuilderCfg(device="cpu", solve_relations=False)).make_registered()
    try:
        obs, _ = env.reset()
        for name, width in JOINT_FEATURE_GROUPS.items():
            assert obs["policy"][name].shape == (1, width)
        env.step(recorded_targets)
        manager = env.unwrapped.action_manager
        assert tuple(manager.active_terms) == JOINT_ACTION_TERMS
        applied = torch.cat([manager.get_term(name).processed_actions for name in JOINT_ACTION_TERMS], dim=-1)
        torch.testing.assert_close(applied, recorded_targets)
    finally:
        env.close()
        if arena.name in gym.registry:
            del gym.registry[arena.name]
    return True


def test_sharpa_xr_tracking():
    assert run_function_with_persistent_simulation_app(_test_sharpa_xr_tracking, headless=True)
