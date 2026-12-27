# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from isaaclab.envs.common import ViewerCfg
from isaaclab.envs.mdp import root_height_below_minimum
from isaaclab.envs.mimic_env_cfg import MimicEnvCfg, SubTaskConfig
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg, TerminationTermCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from isaaclab_arena.assets.object import Object
from isaaclab_arena.embodiments.common.arm_mode import ArmMode
from isaaclab_arena.metrics.metric_base import MetricBase
from isaaclab_arena.metrics.object_peak_speed_exceeded import ObjectPeakSpeedExceededRateMetric
from isaaclab_arena.metrics.success_rate import SuccessRateMetric
from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
from isaaclab_arena.tasks.common.mimic_default_params import MIMIC_DATAGEN_CONFIG_DEFAULTS
from isaaclab_arena.tasks.task_base import TaskBase
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg
from isaaclab_arena.utils.cameras import get_viewer_cfg_look_at_object

if TYPE_CHECKING:
    from isaaclab_arena.environments.isaaclab_arena_manager_based_env import IsaacLabArenaManagerBasedRLEnv


def _pickup_lifted(env: IsaacLabArenaManagerBasedRLEnv, object_name: str, min_height: float) -> torch.Tensor:
    """Check the object's height above the local environment origin."""
    object_z_W = env.arena_world.get_position_w(object_name)[:, 2]
    return object_z_W - env.scene.env_origins[:, 2] > min_height


def _object_placed_in_pot(
    env: IsaacLabArenaManagerBasedRLEnv,
    object_name: str,
    pot_name: str,
    max_xy_distance: float,
    max_height_difference: float,
    max_speed: float,
    object_reference_offset: tuple[float, float, float],
    pot_reference_offset: tuple[float, float, float],
) -> torch.Tensor:
    """Approximate containment by relative position and speed in the pot's frame."""
    world = env.arena_world
    # O/P denote the object and pot root frames; W denotes the world frame.
    T_W_O = world.get_pose_w(object_name)
    T_W_P = world.get_pose_w(pot_name)
    t_W_O, q_W_O = T_W_O[:, :3], T_W_O[:, 3:]
    t_W_P, q_W_P = T_W_P[:, :3], T_W_P[:, 3:]
    object_offset_O = T_W_O.new_tensor(object_reference_offset).expand_as(t_W_O)
    pot_offset_P = T_W_P.new_tensor(pot_reference_offset).expand_as(t_W_P)
    object_point_W = t_W_O + quat_apply(q_W_O, object_offset_O)
    pot_point_W = t_W_P + quat_apply(q_W_P, pot_offset_P)
    displacement_P = quat_apply_inverse(q_W_P, object_point_W - pot_point_W)

    pot_angular_velocity_W = world.get_root_angular_velocity_w(pot_name)
    object_angular_velocity_W = world.get_root_angular_velocity_w(object_name)
    pot_velocity_at_object_W = world.get_root_linear_velocity_w(pot_name) + torch.linalg.cross(
        pot_angular_velocity_W, t_W_O - t_W_P
    )
    relative_linear_velocity_W = world.get_root_linear_velocity_w(object_name) - pot_velocity_at_object_W
    relative_angular_velocity_W = object_angular_velocity_W - pot_angular_velocity_W
    return (
        (torch.linalg.vector_norm(displacement_P[:, :2], dim=-1) < max_xy_distance)
        & (displacement_P[:, 2] >= 0.0)
        & (displacement_P[:, 2] < max_height_difference)
        & (torch.linalg.vector_norm(relative_linear_velocity_W, dim=-1) < max_speed)
        & (torch.linalg.vector_norm(relative_angular_velocity_W, dim=-1) < max_speed)
    )


def _both_objects_placed(env: IsaacLabArenaManagerBasedRLEnv, obj0_params: dict, obj1_params: dict) -> torch.Tensor:
    """Require both objects to be in the pot at the same timestep."""
    return _object_placed_in_pot(env, **obj0_params) & _object_placed_in_pot(env, **obj1_params)


@configclass
class _LiftTraySubtaskTermsCfg(ObservationGroupCfg):
    obj1_lifted: ObservationTermCfg = ObservationTermCfg(func=_pickup_lifted)
    obj1_placed: ObservationTermCfg = ObservationTermCfg(func=_object_placed_in_pot)
    obj0_lifted: ObservationTermCfg = ObservationTermCfg(func=_pickup_lifted)
    concatenate_terms = False
    enable_corruption = False


@configclass
class _LiftTrayObservationsCfg:
    subtask_terms: _LiftTraySubtaskTermsCfg = _LiftTraySubtaskTermsCfg()


class _LiftTrayCompletionCriteria(CompletionCriteria):
    def __post_init__(self) -> None:
        # Only serialize the declared criteria, not the derived predicate tuples, through Hydra.
        self.logical = CompletionCriteria(**vars(self)).logical

    @property
    def canonical_predicate_sequences(self):
        return CompletionCriteria(**vars(self)).canonical_predicate_sequences


class SingleArmLiftTrayTask(TaskBase):
    """Pick up both objects and place them into the pot using the right hand."""

    def __init__(
        self,
        *,
        obj0: Object,
        obj1: Object,
        pot: Object,
        episode_length_s: float | None = None,
        pickup_height: float = 0.05,
        success_max_xy_distance: float = 0.10,
        success_max_height_difference: float = 0.10,
        success_max_speed: float = 2.0,
        obj0_reference_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
        obj1_reference_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
        pot_reference_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
        enable_pose_control: bool = False,
    ):
        super().__init__(
            episode_length_s=episode_length_s,
            task_description="Pick up both objects with the right hand and place them into the pot.",
        )
        self.obj0 = obj0
        self.obj1 = obj1
        self.pot = pot
        self.scene_config = InteractiveSceneCfg(num_envs=1, env_spacing=2.5, replicate_physics=True)
        self.events_cfg = None
        self.enable_pose_control = enable_pose_control
        self.pickup_height = pickup_height
        self.containment_params = {}
        for obj, offset in ((obj0, obj0_reference_offset), (obj1, obj1_reference_offset)):
            self.containment_params[obj.name] = {
                "object_name": obj.name,
                "pot_name": pot.name,
                "max_xy_distance": success_max_xy_distance,
                "max_height_difference": success_max_height_difference,
                "max_speed": success_max_speed,
                "object_reference_offset": tuple(offset),
                "pot_reference_offset": tuple(pot_reference_offset),
            }

    def get_scene_cfg(self) -> InteractiveSceneCfg:
        return self.scene_config

    def get_events_cfg(self):
        return self.events_cfg

    def get_observation_cfg(self) -> _LiftTrayObservationsCfg:
        observations = _LiftTrayObservationsCfg()
        terms = observations.subtask_terms
        for term, obj in ((terms.obj0_lifted, self.obj0), (terms.obj1_lifted, self.obj1)):
            term.params = {
                "object_name": obj.name,
                "min_height": obj.get_initial_pose().position_xyz[2] + self.pickup_height,
            }
        terms.obj1_placed.params = self.containment_params[self.obj1.name].copy()
        return observations

    def get_termination_cfg(self) -> TaskTerminationCfg:
        placed = TerminationTermCfg(
            func=_both_objects_placed,
            params={
                "obj0_params": self.containment_params[self.obj0.name].copy(),
                "obj1_params": self.containment_params[self.obj1.name].copy(),
            },
        )
        failures = {}
        for asset in (self.obj0, self.obj1, self.pot):
            failures[f"{asset.name}_dropping"] = TerminationTermCfg(
                func=root_height_below_minimum,
                params={"minimum_height": 0.5, "asset_cfg": SceneEntityCfg(asset.name)},
            )
        return TaskTerminationCfg(
            timeout_s=self.episode_length_s,
            success=[_LiftTrayCompletionCriteria(name="lift_tray", predicate_sequence=[placed])],
            failures=failures,
        )

    def get_metrics(self) -> list[MetricBase]:
        return [SuccessRateMetric(), ObjectPeakSpeedExceededRateMetric(self.obj1)]

    def get_viewer_cfg(self) -> ViewerCfg:
        return get_viewer_cfg_look_at_object(lookat_object=self.pot, offset=np.array([1.5, 1.5, 1.5]))

    def get_mimic_env_cfg(self, arm_mode: ArmMode) -> MimicEnvCfg:
        """Segment right-hand demos that place obj1 first and then obj0."""
        if arm_mode != ArmMode.SINGLE_ARM or not self.enable_pose_control:
            raise ValueError("Single-arm lift-tray Mimic requires a single arm and --control_mode pose.")

        mimic = MimicEnvCfg()
        mimic.datagen_config.name = "sharpa_one_arm_lift_tray_D0"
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
            )
            for object_ref, signal, interpolation_steps in (
                (self.obj1.name, "obj1_lifted", 0),
                (self.pot.name, "obj1_placed", 3),
                (self.obj0.name, "obj0_lifted", 3),
                (self.pot.name, None, 3),
            )
        ]
        return mimic
