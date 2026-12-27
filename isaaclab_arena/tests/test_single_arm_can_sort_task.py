# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import math
from types import SimpleNamespace

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_can_tipped_on_table(simulation_app):
    import torch

    from isaaclab_arena.tasks.single_arm_can_sort_task import CAN_SORT_COLORS, SingleArmCanSortTask
    from isaaclab_arena.utils.sharpa_one_arm_geometry import TABLE_SURFACE_CENTER_XYZ_M, TABLE_SURFACE_Z_M

    num_envs = 8
    origins = torch.arange(num_envs, dtype=torch.float32)[:, None] * torch.tensor([[2.5, 0.0, 0.1]])
    table_center = torch.tensor(TABLE_SURFACE_CENTER_XYZ_M)
    radius = 0.025
    upright = torch.tensor([1.0, 0.0, 0.0, 0.0])
    horizontal = torch.tensor([math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0])
    blue_target = torch.tensor([True, False, True, True, True, True, True, True])

    def poses_at(offset, rotation):
        positions = origins + table_center + torch.tensor(offset)
        return torch.cat((positions, rotation.expand(num_envs, -1)), dim=1)

    target_poses = poses_at((0.0, 0.0, radius), horizontal)
    target_poses[2, 2] += 0.03  # Airborne, but still below the lift threshold.
    target_poses[3, 2] += 0.035
    target_poses[3, 3:] = upright
    target_poses[4, 1] += 0.5  # Beyond the table edge.
    target_poses[5, 0] -= 0.4  # Inside the matching tray.
    target_poses[6, 0] += 0.4  # Inside the wrong tray.
    target_poses[7, 2] -= TABLE_SURFACE_Z_M  # On the ground.
    distractor_poses = poses_at((0.0, 0.0, -TABLE_SURFACE_Z_M + radius), horizontal)
    distractor_poses[3, 2] = origins[3, 2] + TABLE_SURFACE_Z_M + radius  # Not the target, even on the table.

    poses = {
        "blue_can": torch.where(blue_target[:, None], target_poses, distractor_poses),
        "red_can": torch.where(blue_target[:, None], distractor_poses, target_poses),
        "blue_box": poses_at((-0.4, 0.0, 0.0), upright),
        "red_box": poses_at((0.4, 0.0, 0.0), upright),
    }
    for color, is_target in (("blue", blue_target), ("red", ~blue_target)):
        poses[f"{color}_can_holder"] = poses_at((0.0, 0.0, 0.0), upright)
        poses[f"{color}_can_holder"][~is_target, 2] -= TABLE_SURFACE_Z_M

    env = SimpleNamespace(
        arena_world=SimpleNamespace(get_pose_w=poses.__getitem__, get_position_w=lambda name: poses[name][:, :3]),
        scene=SimpleNamespace(env_origins=origins),
        num_envs=num_envs,
        device="cpu",
    )
    lift_threshold = TABLE_SURFACE_Z_M + 0.1
    task = SingleArmCanSortTask(
        episode_length_s=10.0,
        min_height_by_color=dict.fromkeys(CAN_SORT_COLORS, lift_threshold),
        can_geometry=dict.fromkeys(CAN_SORT_COLORS, ((0.0, 0.0, 0.0), radius, 0.06)),
        box_bounds=dict.fromkeys(CAN_SORT_COLORS, ((-0.1, -0.1, 0.0), (0.1, 0.1, 0.08))),
        success_max_speed=2.0,
        enable_pose_control=False,
    )
    cfg = task.get_termination_cfg().failures["can_tipped_on_table"]
    term = cfg.func(cfg, env)
    assert term(env, **cfg.params).tolist() == [True, True, False, False, False, False, False, False]

    # Once lifted, neither target can fail this pickup check when it returns to the tabletop.
    poses["blue_can"][0, 2] += 0.2
    poses["red_can"][1, 2] += 0.2
    assert not term(env, **cfg.params).any()
    poses["blue_can"][0, 2] = target_poses[0, 2]
    poses["red_can"][1, 2] = target_poses[1, 2]
    assert not term(env, **cfg.params).any()

    # A partial reset only re-enables the pickup check in the reset environment.
    term.reset(torch.tensor([1]))
    assert term(env, **cfg.params).tolist() == [False, True, False, False, False, False, False, False]
    return True


def test_can_tipped_on_table():
    assert run_function_with_persistent_simulation_app(_test_can_tipped_on_table)
