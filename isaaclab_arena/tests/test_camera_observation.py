# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import torch
import tqdm

import pytest

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app

NUM_STEPS = 2
HEADLESS = True
ENABLE_CAMERAS = True


def _test_camera_observation(simulation_app) -> bool:

    from isaaclab_arena.assets.registries import AssetRegistry
    from isaaclab_arena.cli.isaaclab_arena_cli import arena_env_builder_cfg_from_argparse, get_isaaclab_arena_cli_parser
    from isaaclab_arena.embodiments.gr1t2.gr1t2 import GR1T2PinkEmbodiment
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.utils.pose import Pose

    args_parser = get_isaaclab_arena_cli_parser()
    args_cli = args_parser.parse_args(["--enable_cameras"])

    asset_registry = AssetRegistry()
    background = asset_registry.get_asset_by_name("packing_table")()
    cracker_box = asset_registry.get_asset_by_name("cracker_box")()

    cracker_box.set_initial_pose(
        Pose(
            position_xyz=(0.0758066475391388, -0.5088448524475098, 0.0),
            rotation_xyzw=(0, 0, 0, 1),
        )
    )

    scene = Scene(assets=[background, cracker_box])

    isaaclab_arena_environment = IsaacLabArenaEnvironment(
        name="camera_observation_test",
        embodiment=GR1T2PinkEmbodiment(enable_cameras=True),
        scene=scene,
    )

    # Compile an IsaacLab compatible arena environment configuration
    builder = ArenaEnvBuilder(isaaclab_arena_environment, arena_env_builder_cfg_from_argparse(args_cli))
    env = builder.make_registered()
    env.reset()
    for _ in tqdm.tqdm(range(NUM_STEPS)):
        with torch.inference_mode():
            actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
            obs, _, _, _, _ = env.step(actions)
            # Get the camera observation
            camera_observation = obs["camera_obs"]["robot_pov_cam_rgb"]
            # Assert that the camera rgb observation has three channels
            assert camera_observation.shape[3] == 3, "Camera rgb observation does not have three channels"
            # Make sure the camera observation contains values other than 0
            assert camera_observation.any() != 0, "Camera observation contains only 0s"

    env.close()

    return True


@pytest.mark.with_cameras
def test_camera_observation():

    result = run_function_with_persistent_simulation_app(
        _test_camera_observation,
        headless=HEADLESS,
        enable_cameras=ENABLE_CAMERAS,
    )
    assert result, "Test failed"


def _test_sharpa_lift_tray_camera_observations(simulation_app) -> bool:
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena_environments.sharpa_iiwa14_two_arm_lift_tray_environment import (
        SharpaIiwa14TwoArmLiftTrayEnvironment,
        SharpaIiwa14TwoArmLiftTrayEnvironmentCfg,
    )

    arena = SharpaIiwa14TwoArmLiftTrayEnvironment().build(
        SharpaIiwa14TwoArmLiftTrayEnvironmentCfg(enable_cameras=True, control_mode="pose", randomize_object_poses=False)
    )
    env = ArenaEnvBuilder(arena, ArenaEnvBuilderCfg(device="cpu", solve_relations=False)).make_registered()
    try:
        camera_names = ["robot_pov_cam", "left_wrist_cam", "right_wrist_cam", "front_cam"]
        cfg = env.unwrapped.cfg
        assert cfg.image_obs_list == camera_names
        assert cfg.demo_recorder_config.record_pre_step_flat_camera_observations is not None
        env.reset()
        action = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
        obs, _, _, _, _ = env.step(action)
        cameras = obs["camera_obs"]
        assert set(cameras) == {f"{name}_rgb" for name in camera_names}
        for name, image in cameras.items():
            assert image.shape == (1, 512, 512, 3), name
            assert image.dtype == torch.uint8, name
            assert image.any(), name
    finally:
        env.close()
    return True


@pytest.mark.with_cameras
def test_sharpa_lift_tray_camera_observations():
    assert run_function_with_persistent_simulation_app(
        _test_sharpa_lift_tray_camera_observations, headless=HEADLESS, enable_cameras=ENABLE_CAMERAS
    )


if __name__ == "__main__":
    test_camera_observation()
