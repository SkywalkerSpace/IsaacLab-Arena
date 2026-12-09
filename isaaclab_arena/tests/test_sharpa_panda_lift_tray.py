# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import math
from unittest.mock import patch

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_panda_lift_tray(simulation_app, control_mode, use_training_start_pose):
    import torch
    from pxr import UsdPhysics

    from isaaclab_arena.embodiments.sharpa_iiwa14_mimic import pack_command
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.utils.sharpa_iiwa14_schema import TRACKED_FINGER_JOINT_SUFFIXES

    from isaaclab_arena_environments.panda_two_arm_lift_tray_environment import (
        PandaTwoArmLiftTrayEnvironment,
        PandaTwoArmLiftTrayEnvironmentCfg,
    )

    with patch(
        "isaaclab_arena_environments.panda_two_arm_lift_tray_environment.USE_TRAINING_START_POSE",
        use_training_start_pose,
    ):
        arena = PandaTwoArmLiftTrayEnvironment().build(
            PandaTwoArmLiftTrayEnvironmentCfg(control_mode=control_mode, randomize_object_poses=False)
        )
    expected_j4 = -124.0 if use_training_start_pose and control_mode == "joint" else -150.2
    scene_cfg = arena.embodiment.scene_config
    assert scene_cfg.stand.init_state.pos[1] == arena.embodiment.stand_y
    assert scene_cfg.left_arm.init_state.pos[1] == scene_cfg.stand.init_state.pos[1]
    assert scene_cfg.right_arm.init_state.pos[1] == scene_cfg.stand.init_state.pos[1]

    env = ArenaEnvBuilder(arena, ArenaEnvBuilderCfg(device="cpu", solve_relations=False)).make_registered()
    try:
        env.reset()
        scene = env.unwrapped.scene
        arm_names = [f"panda_joint{i}" for i in range(1, 8)]
        commands = []
        arm_samples = []
        for side in ("left", "right"):
            arm = scene[f"{side}_arm"]
            assert arm.is_fixed_base
            expected_joints = arm_names + [f"{side}_{suffix}" for suffix in TRACKED_FINGER_JOINT_SUFFIXES]
            joint_ids, joint_names = arm.find_joints(expected_joints, preserve_order=True)
            assert joint_names == expected_joints
            assert arm.data.joint_pos.torch[0, joint_ids[3]].item() == pytest.approx(math.radians(expected_j4), abs=0.01)
            palm_id = arm.find_bodies(f"{side}_hand_C_MC")[0][0]
            palm_pos = arm.data.body_link_pos_w.torch[:, palm_id] - scene.env_origins
            arm_samples.append((arm, joint_ids[0], arm.data.joint_pos.torch[:, joint_ids[0]].clone(), palm_id, palm_pos))
            home = arm.data.default_joint_pos.torch[:, joint_ids].clone()
            if control_mode == "joint":
                home[:, 0] += 0.12
                commands.append(home)
            else:
                target_pos = palm_pos.clone()
                target_pos[:, 1] += 0.04
                quat = arm.data.body_link_quat_w.torch[:, palm_id]
                commands.append(pack_command(torch.cat((target_pos, quat), dim=-1), home[:, 7:]))
            camera = getattr(arena.embodiment.camera_config, f"{side}_wrist_cam")
            parent = camera.prim_path.rsplit("/", 1)[0].replace("{ENV_REGEX_NS}", scene.env_prim_paths[0])
            assert scene.stage.GetPrimAtPath(parent).HasAPI(UsdPhysics.RigidBodyAPI)
            torch.testing.assert_close(
                arm.data.root_link_pos_w.torch[0] - scene.env_origins[0],
                torch.tensor(arm.cfg.init_state.pos, device=env.unwrapped.device),
                atol=1e-3,
                rtol=0,
            )
        term_suffix = "joint_pos" if control_mode == "joint" else "hand_tracking"
        assert env.unwrapped.action_manager.active_terms == [f"left_{term_suffix}", f"right_{term_suffix}"]
        action = torch.cat(commands, dim=-1)
        for _ in range(60):
            env.step(action)
        for arm, joint_id, start_joint, palm_id, start_palm in arm_samples:
            if control_mode == "joint":
                assert (arm.data.joint_pos.torch[:, joint_id] - start_joint).item() > 0.03
            else:
                palm = arm.data.body_link_pos_w.torch[:, palm_id] - scene.env_origins
                assert (palm[:, 1] - start_palm[:, 1]).item() > 0.01
    finally:
        env.close()
    return True


@pytest.mark.parametrize("control_mode,use_training_start_pose", [("joint", True), ("joint", False), ("pose", True)])
def test_panda_lift_tray(control_mode, use_training_start_pose):
    assert run_function_with_persistent_simulation_app(
        _test_panda_lift_tray, control_mode=control_mode, use_training_start_pose=use_training_start_pose
    )
