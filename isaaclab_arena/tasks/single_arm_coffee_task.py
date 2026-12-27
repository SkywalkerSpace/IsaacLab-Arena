# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from collections.abc import Sequence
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

if TYPE_CHECKING:
    from isaaclab_arena.environments.isaaclab_arena_manager_based_env import IsaacLabArenaManagerBasedRLEnv


def _pod_height(env: IsaacLabArenaManagerBasedRLEnv) -> torch.Tensor:
    return env.scene["coffee_pod"].data.root_link_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]


def _pod_lifted(env: IsaacLabArenaManagerBasedRLEnv, min_height: float) -> torch.Tensor:
    return _pod_height(env) > min_height


def _pod_dropped(env: IsaacLabArenaManagerBasedRLEnv) -> torch.Tensor:
    return _pod_height(env) < 0.5


def _pod_seated(
    env: IsaacLabArenaManagerBasedRLEnv,
    pod_bottom: tuple[float, float, float],
    holder_floor: tuple[float, float, float],
) -> torch.Tensor:
    """Check that the upright pod is settled on the holder floor, not balanced on the rim."""
    # W, M and P are world, the fixed machine root link, and the pod root link.
    T_W_M = env.scene["coffee_machine"].data.root_link_pose_w.torch
    T_W_P = env.scene["coffee_pod"].data.root_link_pose_w.torch
    t_W_P, q_W_P = T_W_P[:, :3], T_W_P[:, 3:7]
    q_W_M = T_W_M[:, 3:7]
    bottom_W = t_W_P + quat_apply(q_W_P, t_W_P.new_tensor(pod_bottom).expand_as(t_W_P))
    bottom_M = quat_apply_inverse(q_W_M, bottom_W - T_W_M[:, :3])
    delta_M = bottom_M - bottom_M.new_tensor(holder_floor)
    centered = torch.linalg.vector_norm(delta_M[:, :2], dim=1) <= 0.009
    at_depth = (delta_M[:, 2] >= -0.004) & (delta_M[:, 2] <= 0.009)
    up_P = t_W_P.new_tensor((0.0, 0.0, 1.0)).expand_as(t_W_P)
    up_M = quat_apply_inverse(q_W_M, quat_apply(q_W_P, up_P))
    upright = up_M[:, 2] >= math.cos(math.radians(15.0))
    world = env.arena_world
    linear_speed = torch.linalg.vector_norm(world.get_root_linear_velocity_w("coffee_pod"), dim=1)
    angular_speed = torch.linalg.vector_norm(world.get_root_angular_velocity_w("coffee_pod"), dim=1)
    return centered & at_depth & upright & (linear_speed < 0.08) & (angular_speed < 0.5)


def _coffee_complete(
    env: IsaacLabArenaManagerBasedRLEnv,
    pod_bottom: tuple[float, float, float],
    holder_floor: tuple[float, float, float],
    joint_name: str,
    lid_closed: float,
    max_lid_angle: float,
) -> torch.Tensor:
    machine = env.scene["coffee_machine"]
    hinge_angle = machine.data.joint_pos.torch[:, machine.joint_names.index(joint_name)]
    return _pod_seated(env, pod_bottom, holder_floor) & ((hinge_angle - lid_closed).abs() <= max_lid_angle)


@configclass
class _CoffeeSubtaskTermsCfg(ObservationGroupCfg):
    pod_lifted = ObservationTermCfg(func=_pod_lifted)
    pod_seated = ObservationTermCfg(func=_pod_seated)
    concatenate_terms = False
    enable_corruption = False


@configclass
class _CoffeeObservationsCfg:
    subtask_terms: _CoffeeSubtaskTermsCfg = _CoffeeSubtaskTermsCfg()


class _CoffeeCompletionCriteria(CompletionCriteria):
    def __post_init__(self) -> None:
        # Keep derived predicate tuples out of the serialized environment config.
        self.logical = CompletionCriteria(**vars(self)).logical

    @property
    def canonical_predicate_sequences(self):
        return CompletionCriteria(**vars(self)).canonical_predicate_sequences


class SingleArmCoffeeMimicEnv(SharpaRightMimicEnv):
    """Expose a fixed machine reference in addition to the rigid coffee pod."""

    def get_object_poses(self, env_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        poses = super().get_object_poses(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        T_W_M = self.scene["coffee_machine"].data.root_link_pose_w.torch[ids]
        poses["coffee_machine"] = make_pose(
            T_W_M[:, :3] - self.scene.env_origins[ids], matrix_from_quat(T_W_M[:, 3:7])
        )
        return poses


class SingleArmCoffeeTask(TaskBase):
    """Lift the pod, insert it in the open machine, and close the lid using only the right hand."""

    def __init__(
        self,
        *,
        episode_length_s: float,
        pickup_height: float,
        pod_bottom: tuple[float, float, float],
        holder_floor: tuple[float, float, float],
        joint_name: str,
        lid_closed: float,
        success_max_lid_angle: float,
        enable_pose_control: bool,
    ):
        super().__init__(
            episode_length_s=episode_length_s,
            task_description=(
                "With the right hand, pick up the coffee pod, seat and release it in the open machine's holder, "
                "then push the lid closed."
            ),
        )
        self.pickup_height = pickup_height
        self.seating_params = {"pod_bottom": pod_bottom, "holder_floor": holder_floor}
        self.success_params = {
            **self.seating_params,
            "joint_name": joint_name,
            "lid_closed": lid_closed,
            "max_lid_angle": success_max_lid_angle,
        }
        self.enable_pose_control = enable_pose_control
        self.scene_config = InteractiveSceneCfg(num_envs=1, env_spacing=2.5, replicate_physics=True)
        self.events_cfg = None

    def get_scene_cfg(self) -> InteractiveSceneCfg:
        return self.scene_config

    def get_events_cfg(self):
        return self.events_cfg

    def get_observation_cfg(self) -> _CoffeeObservationsCfg:
        observations = _CoffeeObservationsCfg()
        observations.subtask_terms.pod_lifted.params = {"min_height": self.pickup_height}
        observations.subtask_terms.pod_seated.params = self.seating_params
        return observations

    def get_termination_cfg(self) -> TaskTerminationCfg:
        success = TerminationTermCfg(func=_coffee_complete, params=self.success_params)
        return TaskTerminationCfg(
            timeout_s=self.episode_length_s,
            success=[_CoffeeCompletionCriteria(name="coffee_pod_inserted_lid_closed", predicate_sequence=[success])],
            failures={"coffee_pod_dropping": TerminationTermCfg(func=_pod_dropped)},
        )

    def get_metrics(self) -> list[MetricBase]:
        return [SuccessRateMetric()]

    def get_viewer_cfg(self) -> ViewerCfg:
        return ViewerCfg(eye=(1.25, 1.8, 2.5), lookat=(0.23, 0.42, 1.1))

    def get_mimic_env_cfg(self, arm_mode: ArmMode) -> MimicEnvCfg:
        if arm_mode != ArmMode.SINGLE_ARM or not self.enable_pose_control:
            raise ValueError("Single-arm coffee Mimic requires a single arm and --control_mode pose.")

        mimic = MimicEnvCfg()
        mimic.datagen_config.name = "sharpa_one_arm_coffee_D0"
        for key, value in MIMIC_DATAGEN_CONFIG_DEFAULTS.items():
            setattr(mimic.datagen_config, key, value)
        # Both the holder and hinge are fixed relative to the machine base; the lid starts open.
        mimic.subtask_configs["right"] = [
            SubTaskConfig(
                object_ref=object_ref,
                subtask_term_signal=signal,
                subtask_term_offset_range=(0, 0),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={"nn_k": 3},
                action_noise=0.003 if signal == "pod_lifted" else 0.001,
                num_interpolation_steps=interpolation_steps,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                description=description,
            )
            for object_ref, signal, interpolation_steps, description in (
                ("coffee_pod", "pod_lifted", 0, "Grasp and lift the coffee pod clear of the table."),
                ("coffee_machine", "pod_seated", 3, "Seat the pod upright in the open machine's holder."),
                ("coffee_machine", None, 3, "Release the pod, move to the hinge lid and push it closed."),
            )
        ]
        return mimic
