# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_panda_lift_tray(simulation_app, control_mode):
    import torch
    from pxr import UsdPhysics

    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.utils.sharpa_iiwa14_schema import TRACKED_FINGER_JOINT_SUFFIXES

    from isaaclab_arena_environments.panda_two_arm_lift_tray_environment import (
        PandaTwoArmLiftTrayEnvironment,
        PandaTwoArmLiftTrayEnvironmentCfg,
    )

    arena = PandaTwoArmLiftTrayEnvironment().build(
        PandaTwoArmLiftTrayEnvironmentCfg(control_mode=control_mode, randomize_object_poses=False)
    )
    scene_cfg = arena.embodiment.scene_config
    assert scene_cfg.stand.init_state.pos[1] == arena.embodiment.stand_y
    assert scene_cfg.left_arm.init_state.pos[1] == scene_cfg.stand.init_state.pos[1]
    assert scene_cfg.right_arm.init_state.pos[1] == scene_cfg.stand.init_state.pos[1]

    env = ArenaEnvBuilder(arena, ArenaEnvBuilderCfg(device="cpu", solve_relations=False)).make_registered()
    try:
        env.reset()
        scene = env.unwrapped.scene
        arm_names = [f"panda_joint{i}" for i in range(1, 8)]
        home_targets = []
        for side in ("left", "right"):
            arm = scene[f"{side}_arm"]
            assert arm.is_fixed_base
            expected_joints = arm_names + [f"{side}_{suffix}" for suffix in TRACKED_FINGER_JOINT_SUFFIXES]
            joint_ids, joint_names = arm.find_joints(expected_joints, preserve_order=True)
            assert joint_names == expected_joints
            home_targets.append(arm.data.default_joint_pos.torch[:, joint_ids])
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
        action = (
            torch.cat(home_targets, dim=-1)
            if control_mode == "joint"
            else torch.zeros(env.action_space.shape, device=env.unwrapped.device)
        )
        env.step(action)
    finally:
        env.close()
    return True


@pytest.mark.parametrize("control_mode", ["joint", "pose"])
def test_panda_lift_tray(control_mode):
    assert run_function_with_persistent_simulation_app(_test_panda_lift_tray, control_mode=control_mode)
