# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.envs.common import ViewerCfg
from isaaclab.envs.mimic_env_cfg import MimicEnvCfg, SubTaskConfig
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse

from isaaclab_arena.embodiments.common.arm_mode import ArmMode
from isaaclab_arena.metrics.metric_base import MetricBase
from isaaclab_arena.metrics.success_rate import SuccessRateMetric
from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
from isaaclab_arena.tasks.common.mimic_default_params import MIMIC_DATAGEN_CONFIG_DEFAULTS
from isaaclab_arena.tasks.task_base import TaskBase
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg
from isaaclab_arena_environments.gr1_two_arm_pouring_environment import (
    _ball_in_bowl,
    _pouring_complete,
    _pouring_object_dropped,
)

if TYPE_CHECKING:
    from isaaclab_arena.environments.isaaclab_arena_manager_based_env import IsaacLabArenaManagerBasedRLEnv


def _object_lifted(env: IsaacLabArenaManagerBasedRLEnv, name: str, min_height: float) -> torch.Tensor:
    """Check whether an object cleared its initial support by the configured lift distance."""
    return env.scene[name].data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2] >= min_height


def _cup_parked(
    env: IsaacLabArenaManagerBasedRLEnv,
    cup_bottom_offset: tuple[float, float, float],
    holder_bottom_offset: tuple[float, float, float],
    ball_in_bowl_params: dict,
) -> torch.Tensor:
    """Check that the ball has transferred and the cup is settled upright back in the holder."""
    cup = env.scene["cup"].data
    holder = env.scene["cup_holder"].data
    # C, H and W are the cup, holder and world frames, respectively.
    t_W_C, q_W_C = cup.root_pos_w.torch, cup.root_quat_w.torch
    t_W_H, q_W_H = holder.root_pos_w.torch, holder.root_quat_w.torch
    bottom_C = t_W_C.new_tensor(cup_bottom_offset).expand_as(t_W_C)
    bottom_H = t_W_H.new_tensor(holder_bottom_offset)
    p_H_bottom = quat_apply_inverse(q_W_H, t_W_C + quat_apply(q_W_C, bottom_C) - t_W_H)
    near_holder_floor = (p_H_bottom - bottom_H).abs()
    up_C = t_W_C.new_tensor((0.0, 0.0, 1.0)).expand_as(t_W_C)
    upright = quat_apply(q_W_C, up_C)[:, 2] > 0.98
    still = (cup.root_vel_w.torch[:, :3].abs().amax(1) < 0.05) & (cup.root_vel_w.torch[:, 3:].abs().amax(1) < 0.3)
    # The holder is open at the bottom. The settled cup bottom should be on the tabletop.
    return (
        upright
        & still
        & (near_holder_floor[:, :2].amax(1) < 0.009)
        & (near_holder_floor[:, 2] < 0.008)
        & _ball_in_bowl(env, **ball_in_bowl_params)
    )


def _bowl_lifted(
    env: IsaacLabArenaManagerBasedRLEnv, min_height: float, cup_parked_params: dict
) -> torch.Tensor:
    """Check that the bowl and its contents were lifted after parking the cup."""
    return _object_lifted(env, "bowl", min_height) & _cup_parked(env, **cup_parked_params)


@configclass
class _PouringSceneCfg(InteractiveSceneCfg):
    ball_bowl_contact: ContactSensorCfg | None = None
    bowl_pad_contact: ContactSensorCfg | None = None


@configclass
class _PouringSubtaskTermsCfg(ObservationGroupCfg):
    cup_lifted = ObservationTermCfg(func=_object_lifted)
    ball_in_bowl = ObservationTermCfg(func=_ball_in_bowl)
    cup_parked = ObservationTermCfg(func=_cup_parked)
    bowl_lifted = ObservationTermCfg(func=_bowl_lifted)
    concatenate_terms = False
    enable_corruption = False


@configclass
class _PouringObservationsCfg:
    subtask_terms: _PouringSubtaskTermsCfg = _PouringSubtaskTermsCfg()


class _PouringCompletionCriteria(CompletionCriteria):
    """Keep derived predicate tuples out of the serialized environment config."""

    def __post_init__(self) -> None:
        self.logical = CompletionCriteria(**vars(self)).logical

    @property
    def canonical_predicate_sequences(self):
        return CompletionCriteria(**vars(self)).canonical_predicate_sequences


class SingleArmPouringTask(TaskBase):
    """Pour the ball into the bowl, set the cup down, and move the bowl onto the pad."""

    def __init__(
        self,
        *,
        episode_length_s: float,
        enable_pose_control: bool,
        contact_paths: dict[str, str],
        cup_min_height: float,
        bowl_min_height: float,
        cup_bottom_offset: tuple[float, float, float],
        holder_bottom_offset: tuple[float, float, float],
        ball_in_bowl_params: dict,
        bowl_bottom_offset: tuple[float, float, float],
        pad_top_offset: tuple[float, float, float],
    ):
        super().__init__(
            episode_length_s=episode_length_s,
            task_description=(
                "Use only the right hand. Lift the cup clear of its holder, pour the ball into the bowl, "
                "return the empty cup upright to its holder, then lift and place the bowl onto the pad "
                "with the ball still inside."
            ),
        )
        self.enable_pose_control = enable_pose_control
        self.cup_min_height = cup_min_height
        self.bowl_min_height = bowl_min_height
        self.ball_in_bowl_params = ball_in_bowl_params
        self.cup_parked_params = {
            "cup_bottom_offset": cup_bottom_offset,
            "holder_bottom_offset": holder_bottom_offset,
            "ball_in_bowl_params": ball_in_bowl_params,
        }
        self.completion_params = {
            "ball_in_bowl_params": ball_in_bowl_params,
            "bowl_bottom_offset": bowl_bottom_offset,
            "pad_top_offset": pad_top_offset,
            # Preserve the original GR1 final success tolerances.
            "max_xy_distance": 0.10,
            "max_height_difference": 0.015,
            "max_speed": 0.90,
        }
        self.scene_config = _PouringSceneCfg(
            num_envs=1,
            env_spacing=2.5,
            replicate_physics=True,
            ball_bowl_contact=ContactSensorCfg(
                prim_path=contact_paths["ball"], filter_prim_paths_expr=[contact_paths["bowl"]]
            ),
            bowl_pad_contact=ContactSensorCfg(
                prim_path=contact_paths["bowl"], filter_prim_paths_expr=[contact_paths["pad"]]
            ),
        )
        self.events_cfg = None

    def get_scene_cfg(self) -> InteractiveSceneCfg:
        return self.scene_config

    def get_events_cfg(self):
        return self.events_cfg

    def get_observation_cfg(self) -> _PouringObservationsCfg:
        observations = _PouringObservationsCfg()
        terms = observations.subtask_terms
        terms.cup_lifted.params = {"name": "cup", "min_height": self.cup_min_height}
        terms.ball_in_bowl.params = self.ball_in_bowl_params
        terms.cup_parked.params = self.cup_parked_params
        terms.bowl_lifted.params = {"min_height": self.bowl_min_height, "cup_parked_params": self.cup_parked_params}
        return observations

    def get_termination_cfg(self) -> TaskTerminationCfg:
        return TaskTerminationCfg(
            timeout_s=self.episode_length_s,
            success=[
                _PouringCompletionCriteria(
                    name="ball_in_bowl_on_pad",
                    predicate_sequence=[TerminationTermCfg(func=_pouring_complete, params=self.completion_params)],
                )
            ],
            failures={
                f"{name}_dropping": TerminationTermCfg(func=_pouring_object_dropped, params={"object_name": name})
                for name in ("ball", "bowl")
            },
        )

    def get_metrics(self) -> list[MetricBase]:
        return [SuccessRateMetric()]

    def get_viewer_cfg(self) -> ViewerCfg:
        return ViewerCfg(eye=(1.25, 1.8, 2.45), lookat=(0.20, 0.35, 1.02))

    def get_mimic_env_cfg(self, arm_mode: ArmMode) -> MimicEnvCfg:
        if arm_mode != ArmMode.SINGLE_ARM or not self.enable_pose_control:
            raise ValueError("Single-arm pouring Mimic requires a single arm and --control_mode pose.")

        mimic = MimicEnvCfg()
        mimic.datagen_config.name = "panda_one_arm_pouring_D0"
        for key, value in MIMIC_DATAGEN_CONFIG_DEFAULTS.items():
            setattr(mimic.datagen_config, key, value)
        stages = (
            ("cup", "cup_lifted", "Grasp the cup and lift it clear of its holder."),
            ("bowl", "ball_in_bowl", "Tip the cup and pour the ball into the bowl."),
            ("cup_holder", "cup_parked", "Return the empty cup to its holder and release it."),
            ("bowl", "bowl_lifted", "Grasp the bowl and lift it, keeping the ball inside."),
            ("pad", None, "Lower the filled bowl onto the pad."),
        )
        mimic.subtask_configs["right"] = [
            SubTaskConfig(
                object_ref=object_ref,
                subtask_term_signal=signal,
                subtask_term_offset_range=(0, 0),
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={"nn_k": 3},
                action_noise=0.0 if signal == "cup_parked" else 0.003,
                num_interpolation_steps=0 if index == 0 else 3,
                num_fixed_steps=0,
                apply_noise_during_interpolation=False,
                description=description,
            )
            for index, (object_ref, signal, description) in enumerate(stages)
        ]
        return mimic
