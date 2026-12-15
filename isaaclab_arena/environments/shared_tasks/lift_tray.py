# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Lift-tray object placement and task predicates."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import SceneEntityCfg


def reset_tray_objects(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    pose_range: dict[str, tuple[float, float]],
    randomization_seed: int | None,
    slot_positions_xy: tuple[tuple[float, float], tuple[float, float]],
) -> None:
    """Reset both objects, optionally swapping their XY slots with 50% probability per environment."""
    import torch

    from isaaclab.managers import SceneEntityCfg

    from isaaclab_arena.environments.shared_tasks.object_layout import get_layout_rng, reset_object_pose

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=env.device).reshape(-1)
    if len(env_ids) == 0:
        return
    if pose_range:
        rng = get_layout_rng(env, randomization_seed)
        swap = torch.rand(len(env_ids), device=env.device, generator=rng) < 0.5
    else:
        swap = torch.zeros(len(env_ids), device=env.device, dtype=torch.bool)
    obj0_xy, obj1_xy = slot_positions_xy
    for name, source_xy, target_xy in (
        ("obj0", obj0_xy, obj1_xy),
        ("obj1", obj1_xy, obj0_xy),
    ):
        for should_swap in (False, True):
            selected_ids = env_ids[swap == should_swap]
            if len(selected_ids) == 0:
                continue
            object_pose_range = dict(pose_range)
            if should_swap:
                for axis, source, target in zip(("x", "y"), source_xy, target_xy):
                    lower, upper = object_pose_range.get(axis, (0.0, 0.0))
                    object_pose_range[axis] = (lower + target - source, upper + target - source)
            reset_object_pose(env, selected_ids, SceneEntityCfg(name), object_pose_range, randomization_seed)


def object_lifted(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg,
    min_height: float,
) -> torch.Tensor:
    """Use object lift above an environment-local height [m] as a grasp proxy."""
    obj = env.scene[object_cfg.name]
    return obj.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2] > min_height


def _object_in_pot(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg,
    pot_cfg: SceneEntityCfg,
    max_xy_distance: float = 0.10,
    max_height_difference: float = 0.10,
    max_speed: float = 0.20,
    object_reference_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    pot_reference_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> torch.Tensor:
    """Approximate containment using pot-frame proximity [m] and relative velocity [m/s, rad/s]."""
    import torch

    from isaaclab.utils.math import quat_apply, quat_apply_inverse

    obj = env.scene[object_cfg.name]
    pot = env.scene[pot_cfg.name]
    obj_pos = obj.data.root_pos_w.torch
    pot_pos = pot.data.root_pos_w.torch
    object_offset_O = obj_pos.new_tensor(object_reference_offset).expand_as(obj_pos)
    pot_offset_P = pot_pos.new_tensor(pot_reference_offset).expand_as(pot_pos)
    # O/P are object/pot root frames; W is the simulation world frame.
    object_point_W = obj_pos + quat_apply(obj.data.root_quat_w.torch, object_offset_O)
    pot_point_W = pot_pos + quat_apply(pot.data.root_quat_w.torch, pot_offset_P)
    displacement_P = quat_apply_inverse(pot.data.root_quat_w.torch, object_point_W - pot_point_W)
    xy_distance = torch.linalg.vector_norm(displacement_P[:, :2], dim=1)
    height_difference = displacement_P[:, 2]
    # A carried object may move with the pot; reject motion relative to that rigid motion instead.
    pot_velocity = pot.data.root_vel_w.torch
    expected_linear_velocity = pot_velocity[:, :3] + torch.cross(
        pot_velocity[:, 3:], obj_pos - pot_pos, dim=1
    )
    relative_linear_velocity = obj.data.root_vel_w.torch[:, :3] - expected_linear_velocity
    relative_angular_velocity = obj.data.root_vel_w.torch[:, 3:] - pot_velocity[:, 3:]
    return (
        (xy_distance < max_xy_distance)
        & (height_difference >= 0.0)
        & (height_difference < max_height_difference)
        & torch.all(torch.abs(relative_linear_velocity) < max_speed, dim=1)
        & torch.all(torch.abs(relative_angular_velocity) < max_speed, dim=1)
    )


def objects_in_pot(
    env: ManagerBasedRLEnv,
    obj0_cfg: SceneEntityCfg,
    obj1_cfg: SceneEntityCfg,
    pot_cfg: SceneEntityCfg,
    max_xy_distance: float,
    max_height_difference: float,
    max_speed: float,
    obj0_reference_offset: tuple[float, float, float],
    obj1_reference_offset: tuple[float, float, float],
    pot_reference_offset: tuple[float, float, float],
    min_pot_height: float | None = None,
) -> torch.Tensor:
    """Require both objects in the pot, optionally above an environment-local pot height [m]."""
    obj0_placed = _object_in_pot(
        env,
        object_cfg=obj0_cfg,
        pot_cfg=pot_cfg,
        max_xy_distance=max_xy_distance,
        max_height_difference=max_height_difference,
        max_speed=max_speed,
        object_reference_offset=obj0_reference_offset,
        pot_reference_offset=pot_reference_offset,
    )
    obj1_placed = _object_in_pot(
        env,
        object_cfg=obj1_cfg,
        pot_cfg=pot_cfg,
        max_xy_distance=max_xy_distance,
        max_height_difference=max_height_difference,
        max_speed=max_speed,
        object_reference_offset=obj1_reference_offset,
        pot_reference_offset=pot_reference_offset,
    )
    objects_placed = obj0_placed & obj1_placed
    if min_pot_height is not None:
        objects_placed &= object_lifted(env, pot_cfg, min_pot_height)
    return objects_placed
