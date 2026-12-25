# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

from isaaclab.envs.mdp import root_height_below_minimum
from isaaclab.envs.mimic_env_cfg import MimicEnvCfg, SubTaskConfig
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg, TerminationTermCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from isaaclab_arena.embodiments.common.arm_mode import ArmMode
from isaaclab_arena.environments.shared_tasks.lift_tray import object_lifted, objects_in_pot
from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
from isaaclab_arena.tasks.common.mimic_default_params import MIMIC_DATAGEN_CONFIG_DEFAULTS
from isaaclab_arena.tasks.goal_pose_task import GoalPoseTask
from isaaclab_arena.tasks.predicates.temporal import TrueForConsecutiveStepsCfg
from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg

if TYPE_CHECKING:
    from isaaclab_arena.assets.object import Object


@configclass
class _LiftTraySubtaskTermsCfg(ObservationGroupCfg):
    obj0_lifted = ObservationTermCfg(func=object_lifted)
    obj1_lifted = ObservationTermCfg(func=object_lifted)
    concatenate_terms = False
    enable_corruption = False


@configclass
class _LiftTrayObservationsCfg:
    subtask_terms: _LiftTraySubtaskTermsCfg = _LiftTraySubtaskTermsCfg()


class _LiftTrayCompletionCriteria(CompletionCriteria):
    def __post_init__(self) -> None:
        # Keep derived predicate tuples out of Hydra's serialized config.
        self.logical = CompletionCriteria(**vars(self)).logical

    @property
    def canonical_predicate_sequences(self):
        return CompletionCriteria(**vars(self)).canonical_predicate_sequences


class TwoArmLiftTrayTask(GoalPoseTask):
    """Place both objects into the pot using their respective arms."""

    def __init__(
        self,
        *,
        obj0: Object,
        obj1: Object,
        pot: Object,
        episode_length_s: float,
        pickup_height: float,
        success_max_xy_distance: float,
        success_max_height_difference: float,
        success_max_speed: float,
        success_consecutive_steps: int,
        obj0_reference_offset: tuple[float, ...],
        obj1_reference_offset: tuple[float, ...],
        pot_reference_offset: tuple[float, ...],
        enable_pose_control: bool,
    ):
        super().__init__(object=pot, episode_length_s=episode_length_s)
        self.task_description = (
            "Independently pick up and place obj0 with the left hand and obj1 with the right hand into the pot, "
            "in either order or simultaneously."
        )
        self.scene_config = InteractiveSceneCfg(num_envs=1, env_spacing=2.5, replicate_physics=True)
        self.obj0 = obj0
        self.obj1 = obj1
        self.pickup_height = pickup_height
        self.success_consecutive_steps = success_consecutive_steps
        self.enable_pose_control = enable_pose_control
        self.containment_params = {
            "obj0_cfg": SceneEntityCfg(obj0.name),
            "obj1_cfg": SceneEntityCfg(obj1.name),
            "pot_cfg": SceneEntityCfg(pot.name),
            "max_xy_distance": success_max_xy_distance,
            "max_height_difference": success_max_height_difference,
            "max_speed": success_max_speed,
            "obj0_reference_offset": obj0_reference_offset,
            "obj1_reference_offset": obj1_reference_offset,
            "pot_reference_offset": pot_reference_offset,
        }

    def get_observation_cfg(self) -> _LiftTrayObservationsCfg:
        observations = _LiftTrayObservationsCfg()
        terms = observations.subtask_terms
        for term, obj in ((terms.obj0_lifted, self.obj0), (terms.obj1_lifted, self.obj1)):
            term.params = {
                "object_cfg": SceneEntityCfg(obj.name),
                "min_height": obj.get_initial_pose().position_xyz[2] + self.pickup_height,
            }
        return observations

    def get_termination_cfg(self) -> TaskTerminationCfg:
        success = TrueForConsecutiveStepsCfg(
            predicate=TerminationTermCfg(func=objects_in_pot, params=self.containment_params.copy()),
            required_steps=self.success_consecutive_steps,
        )
        failures = {}
        for asset in (self.obj0, self.obj1, self.object):
            failures[f"{asset.name}_dropping"] = TerminationTermCfg(
                func=root_height_below_minimum,
                params={"minimum_height": 0.5, "asset_cfg": SceneEntityCfg(asset.name)},
            )
        return TaskTerminationCfg(
            timeout_s=self.episode_length_s,
            success=[_LiftTrayCompletionCriteria(name="lift_tray", predicate_sequence=[success])],
            failures=failures,
        )

    def get_mimic_env_cfg(self, arm_mode: ArmMode) -> MimicEnvCfg:
        if arm_mode != ArmMode.DUAL_ARM or not self.enable_pose_control:
            raise ValueError("Sharpa lift-tray Mimic requires two arms and --control_mode pose.")

        mimic = MimicEnvCfg()
        mimic.datagen_config.name = f"{self.name}_D0"
        for key, value in MIMIC_DATAGEN_CONFIG_DEFAULTS.items():
            setattr(mimic.datagen_config, key, value)
        for side, obj in (("left", self.obj0), ("right", self.obj1)):
            subtasks = (
                (obj.name, f"{obj.name}_lifted", 0),
                # The final placement segment runs to the end of the demo.
                (self.object.name, None, 3),
            )
            mimic.subtask_configs[side] = [
                SubTaskConfig(
                    object_ref=ref,
                    subtask_term_signal=signal,
                    subtask_term_offset_range=(0, 0),
                    selection_strategy="nearest_neighbor_object",
                    selection_strategy_kwargs={"nn_k": 3},
                    action_noise=0.003,
                    num_interpolation_steps=steps,
                    num_fixed_steps=0,
                    apply_noise_during_interpolation=False,
                )
                for ref, signal, steps in subtasks
            ]
        return mimic
