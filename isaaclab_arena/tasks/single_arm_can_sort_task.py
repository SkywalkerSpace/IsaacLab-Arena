# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from isaaclab.envs.common import ViewerCfg
from isaaclab.envs.mimic_env_cfg import MimicEnvCfg, SubTaskConfig
from isaaclab.managers import ManagerTermBase, ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from isaaclab_arena.embodiments.common.arm_mode import ArmMode
from isaaclab_arena.embodiments.sharpa_mimic import SharpaRightMimicEnv
from isaaclab_arena.metrics.metric_base import MetricBase
from isaaclab_arena.metrics.success_rate import SuccessRateMetric
from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
from isaaclab_arena.tasks.common.mimic_default_params import MIMIC_DATAGEN_CONFIG_DEFAULTS
from isaaclab_arena.tasks.task_base import TaskBase
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg
from isaaclab_arena.utils.sharpa_one_arm_geometry import TABLE_SIZE_XYZ_M, TABLE_SURFACE_CENTER_XYZ_M

if TYPE_CHECKING:
    from isaaclab_arena.environments.isaaclab_arena_manager_based_env import IsaacLabArenaManagerBasedRLEnv


CAN_SORT_COLORS = ("blue", "red")


def _target_is_blue(env: IsaacLabArenaManagerBasedRLEnv) -> torch.Tensor:
    # The tabletop holder stays above the floor holder even after a can moves, including on replay.
    world = env.arena_world
    return world.get_position_w("blue_can_holder")[:, 2] > world.get_position_w("red_can_holder")[:, 2]


def _target_can_height(env: IsaacLabArenaManagerBasedRLEnv) -> torch.Tensor:
    world = env.arena_world
    blue_z = world.get_position_w("blue_can")[:, 2]
    red_z = world.get_position_w("red_can")[:, 2]
    can_z = torch.where(_target_is_blue(env), blue_z, red_z)
    return can_z - env.scene.env_origins[:, 2]


def _target_can_lifted(
    env: IsaacLabArenaManagerBasedRLEnv, min_height_by_color: dict[str, float]
) -> torch.Tensor:
    height = _target_can_height(env)
    min_height = torch.where(_target_is_blue(env), min_height_by_color["blue"], min_height_by_color["red"])
    return height > min_height


def _target_can_dropped(env: IsaacLabArenaManagerBasedRLEnv) -> torch.Tensor:
    return _target_can_height(env) < 0.5


def _can_cylinder_w(T_W_C: torch.Tensor, can_center: tuple[float, float, float]) -> tuple[torch.Tensor, torch.Tensor]:
    t_W_C, q_W_C = T_W_C[:, :3], T_W_C[:, 3:]
    center_W = t_W_C + quat_apply(q_W_C, T_W_C.new_tensor(can_center).expand_as(t_W_C))
    axis_W = quat_apply(q_W_C, T_W_C.new_tensor((0.0, 0.0, 1.0)).expand_as(t_W_C))
    return center_W, axis_W


def _cylinder_half_extent(axis_component: torch.Tensor, radius: float, half_height: float) -> torch.Tensor:
    # Project the cylinder's axis and circular cross-section onto the requested axes.
    return half_height * axis_component.abs() + radius * (1.0 - axis_component.square()).clamp_min(0.0).sqrt()


def _can_in_box(
    env: IsaacLabArenaManagerBasedRLEnv,
    can_color: str,
    box_color: str,
    can_center: tuple[float, float, float],
    can_radius: float,
    can_half_height: float,
    box_bounds: tuple[tuple[float, float, float], tuple[float, float, float]],
    max_speed: float | None,
) -> torch.Tensor:
    world = env.arena_world
    can_name, box_name = f"{can_color}_can", f"{box_color}_box"
    center_W, axis_W = _can_cylinder_w(world.get_pose_w(can_name), can_center)
    T_W_B = world.get_pose_w(box_name)
    t_W_B, q_W_B = T_W_B[:, :3], T_W_B[:, 3:]
    center_B = quat_apply_inverse(q_W_B, center_W - t_W_B)
    axis_B = quat_apply_inverse(q_W_B, axis_W)
    half_extent_B = _cylinder_half_extent(axis_B, can_radius, can_half_height)
    can_lo_B, can_hi_B = center_B - half_extent_B, center_B + half_extent_B
    lo_B, hi_B = center_B.new_tensor(box_bounds)
    # Allow small contact penetrations when the cylinder rests against a tray wall.
    inside_xy = ((can_lo_B[:, :2] >= lo_B[:2] - 0.002) & (can_hi_B[:, :2] <= hi_B[:2] + 0.002)).all(dim=1)
    bottom_z = can_lo_B[:, 2]
    inside = inside_xy & (bottom_z >= lo_B[2] - 0.002) & (bottom_z < hi_B[2])
    if max_speed is None:
        return inside
    linear_speed = torch.linalg.vector_norm(world.get_root_linear_velocity_w(can_name), dim=1)
    angular_speed = torch.linalg.vector_norm(world.get_root_angular_velocity_w(can_name), dim=1)
    return inside & (bottom_z < lo_B[2] + 0.012) & (linear_speed < max_speed) & (angular_speed < max_speed)


def _target_can_in_box(
    env: IsaacLabArenaManagerBasedRLEnv,
    can_geometry: dict,
    box_bounds: dict,
    max_speed: float | None,
    matching: bool,
) -> torch.Tensor:
    blue_box, red_box = CAN_SORT_COLORS if matching else CAN_SORT_COLORS[::-1]
    blue_placed = _can_in_box(env, "blue", blue_box, *can_geometry["blue"], box_bounds[blue_box], max_speed)
    red_placed = _can_in_box(env, "red", red_box, *can_geometry["red"], box_bounds[red_box], max_speed)
    return torch.where(_target_is_blue(env), blue_placed, red_placed)


class _TargetCanTippedOnTable(ManagerTermBase):
    """Fail a pickup when the target can lies on the bare tabletop before its first lift."""

    def __init__(self, cfg: TerminationTermCfg, env: IsaacLabArenaManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._has_lifted = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self._has_lifted[slice(None) if env_ids is None else env_ids] = False

    def __call__(
        self,
        env: IsaacLabArenaManagerBasedRLEnv,
        min_height_by_color: dict[str, float],
        can_geometry: dict,
        box_bounds: dict,
    ) -> torch.Tensor:
        self._has_lifted |= _target_can_lifted(env, min_height_by_color)
        tipped_on_table = []
        for color in CAN_SORT_COLORS:
            can_center, radius, half_height = can_geometry[color]
            center_W, axis_W = _can_cylinder_w(env.arena_world.get_pose_w(f"{color}_can"), can_center)
            center_E = center_W - env.scene.env_origins
            table_center_E = center_E.new_tensor(TABLE_SURFACE_CENTER_XYZ_M)
            over_table = ((center_E[:, :2] - table_center_E[:2]).abs() <= center_E.new_tensor(TABLE_SIZE_XYZ_M[:2]) / 2)
            bottom_z_E = center_E[:, 2] - _cylinder_half_extent(axis_W[:, 2], radius, half_height)
            on_table = over_table.all(dim=1) & ((bottom_z_E - table_center_E[2]).abs() <= 0.005)
            nearly_horizontal = axis_W[:, 2].abs() <= math.sin(math.radians(15.0))
            tipped_on_table.append(on_table & nearly_horizontal)

        target_tipped = torch.where(_target_is_blue(env), *tipped_on_table)
        in_either_box = _target_can_in_box(env, can_geometry, box_bounds, None, matching=True) | _target_can_in_box(
            env, can_geometry, box_bounds, None, matching=False
        )
        return ~self._has_lifted & target_tipped & ~in_either_box


@configclass
class _CanSortSubtaskTermsCfg(ObservationGroupCfg):
    right_lifted = ObservationTermCfg(func=_target_can_lifted)
    concatenate_terms = False
    enable_corruption = False


@configclass
class _CanSortObservationsCfg:
    subtask_terms: _CanSortSubtaskTermsCfg = _CanSortSubtaskTermsCfg()


class _CanSortCompletionCriteria(CompletionCriteria):
    def __post_init__(self) -> None:
        # Keep derived predicate tuples out of the serialized environment config.
        self.logical = CompletionCriteria(**vars(self)).logical

    @property
    def canonical_predicate_sequences(self):
        return CompletionCriteria(**vars(self)).canonical_predicate_sequences


class SingleArmCanSortMimicEnv(SharpaRightMimicEnv):
    """Expose stable Mimic references for either randomized target color."""

    def get_object_poses(self, env_ids=None):
        poses = super().get_object_poses(env_ids)
        # Identify the tabletop slot using the recorded holder heights, not the moving cans.
        blue = poses["blue_can_holder"][:, 2, 3] > poses["red_can_holder"][:, 2, 3]
        poses["can"] = torch.where(blue[:, None, None], poses["blue_can"], poses["red_can"])
        poses["target_box"] = torch.where(blue[:, None, None], poses["blue_box"], poses["red_box"])
        return poses


class SingleArmCanSortTask(TaskBase):
    """Sort the can from the tabletop into its matching tray with the right hand."""

    def __init__(
        self,
        *,
        episode_length_s: float,
        min_height_by_color: dict[str, float],
        can_geometry: dict,
        box_bounds: dict,
        success_max_speed: float,
        enable_pose_control: bool,
    ):
        super().__init__(
            episode_length_s=episode_length_s,
            task_description=(
                "Use the right hand to lift the can from the tabletop and place it directly into the "
                "tray of the same color. Leave the can on the floor where it started."
            ),
        )
        self.min_height_by_color = min_height_by_color
        self.placement_params = {"can_geometry": can_geometry, "box_bounds": box_bounds, "max_speed": success_max_speed}
        self.enable_pose_control = enable_pose_control
        self.scene_config = InteractiveSceneCfg(num_envs=1, env_spacing=2.5, replicate_physics=True)
        self.events_cfg = None

    def get_scene_cfg(self) -> InteractiveSceneCfg:
        return self.scene_config

    def get_events_cfg(self):
        return self.events_cfg

    def get_observation_cfg(self) -> _CanSortObservationsCfg:
        observations = _CanSortObservationsCfg()
        observations.subtask_terms.right_lifted.params = {"min_height_by_color": self.min_height_by_color}
        return observations

    def get_termination_cfg(self) -> TaskTerminationCfg:
        placed = TerminationTermCfg(func=_target_can_in_box, params={**self.placement_params, "matching": True})
        return TaskTerminationCfg(
            timeout_s=self.episode_length_s,
            success=[_CanSortCompletionCriteria(name="can_in_matching_box", predicate_sequence=[placed])],
            failures={
                "can_dropping": TerminationTermCfg(func=_target_can_dropped),
                "can_tipped_on_table": TerminationTermCfg(
                    func=_TargetCanTippedOnTable,
                    params={
                        "min_height_by_color": self.min_height_by_color,
                        "can_geometry": self.placement_params["can_geometry"],
                        "box_bounds": self.placement_params["box_bounds"],
                    },
                ),
                "can_in_wrong_box": placed.replace(params={**self.placement_params, "matching": False}),
            },
        )

    def get_metrics(self) -> list[MetricBase]:
        return [SuccessRateMetric()]

    def get_viewer_cfg(self) -> ViewerCfg:
        return ViewerCfg(eye=(1.25, 1.8, 2.5), lookat=(0.1, 0.45, 1.0))

    def get_mimic_env_cfg(self, arm_mode: ArmMode) -> MimicEnvCfg:
        if arm_mode != ArmMode.SINGLE_ARM or not self.enable_pose_control:
            raise ValueError("Single-arm can-sort Mimic requires a single arm and --control_mode pose.")

        mimic = MimicEnvCfg()
        mimic.datagen_config.name = "sharpa_one_arm_can_sort_random_D0"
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
                ("can", "right_lifted", 0, "Grasp the target can and lift it clear of the tabletop."),
                ("target_box", None, 3, "Place the can directly in the matching tray with the right hand."),
            )
        ]
        return mimic
