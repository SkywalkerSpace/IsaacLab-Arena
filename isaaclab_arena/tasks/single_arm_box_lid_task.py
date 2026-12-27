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
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import matrix_from_quat, subtract_frame_transforms

from isaaclab_arena.embodiments.common.arm_mode import ArmMode
from isaaclab_arena.metrics.metric_base import MetricBase
from isaaclab_arena.metrics.success_rate import SuccessRateMetric
from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
from isaaclab_arena.tasks.common.mimic_default_params import MIMIC_DATAGEN_CONFIG_DEFAULTS
from isaaclab_arena.tasks.task_base import TaskBase
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg

if TYPE_CHECKING:
    from isaaclab_arena.environments.isaaclab_arena_manager_based_env import IsaacLabArenaManagerBasedRLEnv


def _lid_height(env: IsaacLabArenaManagerBasedRLEnv) -> torch.Tensor:
    return env.scene["lid"].data.root_link_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]


def _lid_lifted(env: IsaacLabArenaManagerBasedRLEnv, min_height: float) -> torch.Tensor:
    return _lid_height(env) > min_height


def _lid_dropped(env: IsaacLabArenaManagerBasedRLEnv) -> torch.Tensor:
    return _lid_height(env) < 0.5


def _lid_seated(
    env: IsaacLabArenaManagerBasedRLEnv, lid_plate_bottom_z: float, box_rim_z: float
) -> torch.Tensor:
    """Check that the upright lid is centered, aligned and settled at the box rim."""
    # W is world; B and L are the box and lid root-link frames.
    T_W_B = env.scene["box"].data.root_link_pose_w.torch
    T_W_L = env.scene["lid"].data.root_link_pose_w.torch
    t_B_L, q_B_L = subtract_frame_transforms(T_W_B[:, :3], T_W_B[:, 3:], T_W_L[:, :3], T_W_L[:, 3:])
    R_B_L = matrix_from_quat(q_B_L)
    lid_up_B = R_B_L[:, :, 2]
    plate_center_B = t_B_L + lid_plate_bottom_z * lid_up_B
    centered = torch.linalg.vector_norm(plate_center_B[:, :2], dim=1) < 0.015
    at_rim = (plate_center_B[:, 2] - box_rim_z).abs() < 0.006
    upright = lid_up_B[:, 2] > math.cos(math.radians(6.0))
    # The square lid can seat correctly in any of the four quarter-turn orientations.
    yaw = torch.atan2(R_B_L[:, 1, 0], R_B_L[:, 0, 0])
    yaw_error = torch.remainder(yaw + math.pi / 4, math.pi / 2) - math.pi / 4
    aligned = yaw_error.abs() < math.radians(8.0)
    linear_speed = torch.linalg.vector_norm(env.arena_world.get_root_linear_velocity_w("lid"), dim=1)
    angular_speed = torch.linalg.vector_norm(env.arena_world.get_root_angular_velocity_w("lid"), dim=1)
    return centered & at_rim & upright & aligned & (linear_speed < 0.04) & (angular_speed < 0.35)


@configclass
class _BoxLidSubtaskTermsCfg(ObservationGroupCfg):
    lid_lifted = ObservationTermCfg(func=_lid_lifted)
    concatenate_terms = False
    enable_corruption = False


@configclass
class _BoxLidObservationsCfg:
    subtask_terms: _BoxLidSubtaskTermsCfg = _BoxLidSubtaskTermsCfg()


class _BoxLidCompletionCriteria(CompletionCriteria):
    def __post_init__(self) -> None:
        # Keep derived predicate tuples out of the serialized environment config.
        self.logical = CompletionCriteria(**vars(self)).logical

    @property
    def canonical_predicate_sequences(self):
        return CompletionCriteria(**vars(self)).canonical_predicate_sequences


class SingleArmBoxLidTask(TaskBase):
    """Lift the handled lid clear of the table and place it squarely on the box."""

    def __init__(
        self,
        *,
        episode_length_s: float,
        pickup_height: float,
        lid_plate_bottom_z: float,
        box_rim_z: float,
        enable_pose_control: bool,
    ):
        super().__init__(
            episode_length_s=episode_length_s,
            task_description="With the right hand, grasp the drawer handle, lift the lid, and seat it on the box.",
        )
        self.pickup_height = pickup_height
        self.seating_params = {"lid_plate_bottom_z": lid_plate_bottom_z, "box_rim_z": box_rim_z}
        self.enable_pose_control = enable_pose_control
        self.scene_config = InteractiveSceneCfg(num_envs=1, env_spacing=2.5, replicate_physics=True)
        self.events_cfg = None

    def get_scene_cfg(self) -> InteractiveSceneCfg:
        return self.scene_config

    def get_events_cfg(self):
        return self.events_cfg

    def get_observation_cfg(self) -> _BoxLidObservationsCfg:
        observations = _BoxLidObservationsCfg()
        observations.subtask_terms.lid_lifted.params = {"min_height": self.pickup_height}
        return observations

    def get_termination_cfg(self) -> TaskTerminationCfg:
        success = TerminationTermCfg(func=_lid_seated, params=self.seating_params)
        return TaskTerminationCfg(
            timeout_s=self.episode_length_s,
            success=[_BoxLidCompletionCriteria(name="box_lid_seated", predicate_sequence=[success])],
            failures={"lid_dropping": TerminationTermCfg(func=_lid_dropped)},
        )

    def get_metrics(self) -> list[MetricBase]:
        return [SuccessRateMetric()]

    def get_viewer_cfg(self) -> ViewerCfg:
        return ViewerCfg(eye=(1.25, 1.8, 2.5), lookat=(0.23, 0.42, 1.1))

    def get_mimic_env_cfg(self, arm_mode: ArmMode) -> MimicEnvCfg:
        if arm_mode != ArmMode.SINGLE_ARM or not self.enable_pose_control:
            raise ValueError("Single-arm box lid Mimic requires a single arm and --control_mode pose.")

        mimic = MimicEnvCfg()
        mimic.datagen_config.name = "sharpa_one_arm_box_lid_D0"
        for key, value in MIMIC_DATAGEN_CONFIG_DEFAULTS.items():
            setattr(mimic.datagen_config, key, value)
        mimic.subtask_configs["right"] = [
            SubTaskConfig(
                object_ref=object_ref,
                subtask_term_signal=signal,
                subtask_term_offset_range=(0, 0),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={"nn_k": 3},
                action_noise=noise,
                num_interpolation_steps=interpolation_steps,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                description=description,
            )
            for object_ref, signal, noise, interpolation_steps, description in (
                ("lid", "lid_lifted", 0.003, 0, "Grasp the handle and lift the lid above the box rim."),
                ("box", None, 0.001, 3, "Move over the box, lower the lid onto the rim and let it settle."),
            )
        ]
        return mimic
