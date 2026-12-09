# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import product
from typing import TYPE_CHECKING

import torch
from isaaclab.envs.common import ViewerCfg
from isaaclab.envs.mimic_env_cfg import MimicEnvCfg, SubTaskConfig
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import make_pose, matrix_from_quat, quat_apply, quat_apply_inverse

from isaaclab_arena.embodiments.common.arm_mode import ArmMode
from isaaclab_arena.embodiments.sharpa_mimic import SharpaRightMimicEnv
from isaaclab_arena.metrics.metric_base import MetricBase
from isaaclab_arena.metrics.success_rate import SuccessRateMetric
from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
from isaaclab_arena.tasks.common.mimic_default_params import MIMIC_DATAGEN_CONFIG_DEFAULTS
from isaaclab_arena.tasks.task_base import TaskBase
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg
from isaaclab_arena_environments.gr1_two_arm_drawer_cleanup_environment import DRAWER_BODY_NAME, DRAWER_JOINT_NAME

if TYPE_CHECKING:
    from isaaclab_arena.environments.isaaclab_arena_manager_based_env import IsaacLabArenaManagerBasedRLEnv


# Dimensions [m] of the original cabinet at DRAWER_SCALE, measured in the moving link frame.
_DRAWER_INTERIOR_MIN_XY = (-0.102, -0.090)
_DRAWER_INTERIOR_MAX_XY = (0.102, 0.078)
_DRAWER_FLOOR_Z = -0.048
_DRAWER_ROOF_Z = 0.072
_CLOSED_CABINET_LIP_Y = -0.102
_DRAWER_WALL_CLEARANCE = 0.005
_DRAWER_OPEN_DISTANCE = 0.160
_DRAWER_CLOSED_DISTANCE = 0.010


def _drawer_link_pose_w(env: IsaacLabArenaManagerBasedRLEnv) -> torch.Tensor:
    drawer = env.scene["drawer"]
    return drawer.data.body_link_pose_w.torch[:, drawer.body_names.index(DRAWER_BODY_NAME)]


def _drawer_open_distance(env: IsaacLabArenaManagerBasedRLEnv) -> torch.Tensor:
    drawer = env.scene["drawer"]
    return -drawer.data.joint_pos.torch[:, drawer.joint_names.index(DRAWER_JOINT_NAME)]


def _drawer_opened(env: IsaacLabArenaManagerBasedRLEnv) -> torch.Tensor:
    return _drawer_open_distance(env) >= _DRAWER_OPEN_DISTANCE


def _mug_lifted(env: IsaacLabArenaManagerBasedRLEnv, min_height: float) -> torch.Tensor:
    mug_z = env.arena_world.get_position_w("mug")[:, 2] - env.scene.env_origins[:, 2]
    return _drawer_opened(env) & (mug_z > min_height)


def _mug_dropped(env: IsaacLabArenaManagerBasedRLEnv) -> torch.Tensor:
    mug_z = env.arena_world.get_position_w("mug")[:, 2] - env.scene.env_origins[:, 2]
    return mug_z < 0.5


def _mug_in_drawer(
    env: IsaacLabArenaManagerBasedRLEnv,
    mug_corners: tuple[tuple[float, float, float], ...],
    require_open: bool,
) -> torch.Tensor:
    """Check that the mug is upright and settled within the usable drawer volume."""
    world = env.arena_world
    # W, D, M are world, moving drawer link, and mug root frames, respectively.
    T_W_D = _drawer_link_pose_w(env)
    T_W_M = world.get_pose_w("mug")
    corners_M = T_W_M.new_tensor(mug_corners).expand(len(T_W_M), -1, -1)
    q_W_M = T_W_M[:, None, 3:7].expand(-1, corners_M.shape[1], -1)
    q_W_D = T_W_D[:, None, 3:7].expand_as(q_W_M)
    corners_W = T_W_M[:, None, :3] + quat_apply(q_W_M, corners_M)
    corners_D = quat_apply_inverse(q_W_D, corners_W - T_W_D[:, None, :3])
    lo_D, hi_D = corners_D.amin(dim=1), corners_D.amax(dim=1)
    # Use AABB corners conservatively so the rim and handle also clear the cabinet.
    lo_xy = lo_D.new_tensor(_DRAWER_INTERIOR_MIN_XY) + _DRAWER_WALL_CLEARANCE
    hi_xy = hi_D.new_tensor(_DRAWER_INTERIOR_MAX_XY) - _DRAWER_WALL_CLEARANCE
    inside_xy = ((lo_D[:, :2] >= lo_xy) & (hi_D[:, :2] <= hi_xy)).all(dim=1)
    on_floor = (lo_D[:, 2] >= _DRAWER_FLOOR_Z - 0.003) & (lo_D[:, 2] <= _DRAWER_FLOOR_Z + 0.008)
    below_roof = hi_D[:, 2] <= _DRAWER_ROOF_Z - _DRAWER_WALL_CLEARANCE
    up_M = T_W_M.new_tensor((0.0, 0.0, 1.0)).expand_as(T_W_M[:, :3])
    up_W = quat_apply(T_W_M[:, 3:7], up_M)
    upright = quat_apply_inverse(T_W_D[:, 3:7], up_W)[:, 2] >= math.cos(math.radians(15.0))
    linear_speed = torch.linalg.vector_norm(world.get_root_linear_velocity_w("mug"), dim=1)
    angular_speed = torch.linalg.vector_norm(world.get_root_angular_velocity_w("mug"), dim=1)
    distance = _drawer_open_distance(env)
    if require_open:
        # The rear of the mug must clear the fixed cabinet lip when lowered from above.
        drawer_ready = (distance >= _DRAWER_OPEN_DISTANCE) & (
            hi_D[:, 1] <= distance + _CLOSED_CABINET_LIP_Y - _DRAWER_WALL_CLEARANCE
        )
    else:
        drawer_ready = distance.abs() <= _DRAWER_CLOSED_DISTANCE
    return drawer_ready & inside_xy & on_floor & below_roof & upright & (linear_speed < 0.05) & (angular_speed < 0.3)


@configclass
class _DrawerCleanupSubtaskTermsCfg(ObservationGroupCfg):
    drawer_opened = ObservationTermCfg(func=_drawer_opened)
    mug_lifted = ObservationTermCfg(func=_mug_lifted)
    mug_placed = ObservationTermCfg(func=_mug_in_drawer)
    concatenate_terms = False
    enable_corruption = False


@configclass
class _DrawerCleanupObservationsCfg:
    subtask_terms: _DrawerCleanupSubtaskTermsCfg = _DrawerCleanupSubtaskTermsCfg()


class _DrawerCleanupCompletionCriteria(CompletionCriteria):
    def __post_init__(self) -> None:
        # Keep derived predicate tuples out of the serialized environment config.
        self.logical = CompletionCriteria(**vars(self)).logical

    @property
    def canonical_predicate_sequences(self):
        return CompletionCriteria(**vars(self)).canonical_predicate_sequences


class SingleArmDrawerCleanupMimicEnv(SharpaRightMimicEnv):
    """Expose the fixed cabinet and sliding drawer as separate Mimic reference frames."""

    def get_object_poses(self, env_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        poses = super().get_object_poses(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        origins = self.scene.env_origins[ids]
        T_W_C = self.scene["drawer"].data.root_link_pose_w.torch[ids]
        T_W_D = _drawer_link_pose_w(self)[ids]
        poses["cabinet"] = make_pose(T_W_C[:, :3] - origins, matrix_from_quat(T_W_C[:, 3:7]))
        poses["drawer_slide"] = make_pose(T_W_D[:, :3] - origins, matrix_from_quat(T_W_D[:, 3:7]))
        return poses


class SingleArmDrawerCleanupTask(TaskBase):
    """Open the drawer, lift and put away the mug, and shut the drawer with the right hand."""

    def __init__(
        self,
        *,
        episode_length_s: float,
        mug_min_height: float,
        mug_bounds: tuple[tuple[float, float, float], tuple[float, float, float]],
        enable_pose_control: bool,
    ):
        super().__init__(
            episode_length_s=episode_length_s,
            task_description=(
                "Use only the right hand. Pull the drawer nearly all the way open, release the handle, lift the mug, "
                "set it upright inside the drawer, and push the drawer fully closed."
            ),
        )
        self.mug_min_height = mug_min_height
        self.mug_corners = tuple(product(*zip(*mug_bounds, strict=True)))
        self.enable_pose_control = enable_pose_control
        self.scene_config = InteractiveSceneCfg(num_envs=1, env_spacing=2.5, replicate_physics=True)
        self.events_cfg = None

    def get_scene_cfg(self) -> InteractiveSceneCfg:
        return self.scene_config

    def get_events_cfg(self):
        return self.events_cfg

    def get_observation_cfg(self) -> _DrawerCleanupObservationsCfg:
        observations = _DrawerCleanupObservationsCfg()
        observations.subtask_terms.mug_lifted.params = {"min_height": self.mug_min_height}
        observations.subtask_terms.mug_placed.params = {"mug_corners": self.mug_corners, "require_open": True}
        return observations

    def get_termination_cfg(self) -> TaskTerminationCfg:
        closed_with_mug = TerminationTermCfg(
            func=_mug_in_drawer, params={"mug_corners": self.mug_corners, "require_open": False}
        )
        return TaskTerminationCfg(
            timeout_s=self.episode_length_s,
            success=[_DrawerCleanupCompletionCriteria(name="drawer_cleanup", predicate_sequence=[closed_with_mug])],
            failures={"mug_dropping": TerminationTermCfg(func=_mug_dropped)},
        )

    def get_metrics(self) -> list[MetricBase]:
        return [SuccessRateMetric()]

    def get_viewer_cfg(self) -> ViewerCfg:
        return ViewerCfg(eye=(1.25, 1.8, 2.5), lookat=(0.18, 0.42, 1.0))

    def get_mimic_env_cfg(self, arm_mode: ArmMode) -> MimicEnvCfg:
        if arm_mode != ArmMode.SINGLE_ARM or not self.enable_pose_control:
            raise ValueError("Single-arm drawer cleanup Mimic requires a single arm and --control_mode pose.")

        mimic = MimicEnvCfg()
        mimic.datagen_config.name = "panda_one_arm_drawer_cleanup_D0"
        for key, value in MIMIC_DATAGEN_CONFIG_DEFAULTS.items():
            setattr(mimic.datagen_config, key, value)
        mimic.subtask_configs["right"] = [
            SubTaskConfig(
                object_ref=object_ref,
                subtask_term_signal=signal,
                subtask_term_offset_range=(0, 0),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={"nn_k": 3},
                action_noise=0.003,
                num_interpolation_steps=interpolation_steps,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                description=description,
            )
            for object_ref, signal, interpolation_steps, description in (
                ("cabinet", "drawer_opened", 0, "Grasp the handle and pull the drawer nearly all the way open."),
                ("mug", "mug_lifted", 3, "Release the handle, reach to the mug and lift it."),
                ("drawer_slide", "mug_placed", 3, "Lower the mug upright onto the floor of the open drawer."),
                ("drawer_slide", None, 3, "Release the mug and push the drawer closed."),
            )
        ]
        return mimic
