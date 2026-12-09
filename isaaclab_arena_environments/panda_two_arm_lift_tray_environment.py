# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from isaaclab_arena.assets.register import register_environment
from isaaclab_arena.environments.arena_environment_factory import ArenaEnvironmentFactory
from isaaclab_arena.utils.sharpa_iiwa14_schema import PANDA_ARM_JOINT_NAMES

from isaaclab_arena_environments.sharpa_iiwa14_two_arm_lift_tray_environment import (
    _TwoArmLiftTrayBuilder,
    SharpaIiwa14TwoArmLiftTrayEnvironmentCfg,
)

if TYPE_CHECKING:
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment

# Enable for joint-mode evaluation against the Panda replay checkpoint. Set to False for the original home pose.
USE_TRAINING_START_POSE = False
# Pre-action observation.state from the first frame of all 92 Panda replay episodes, in radians (J1–J7).
_TRAINING_START_ARM_RAD = {
    "left": (0.21778296, 1.39148676, -1.38032401, -2.16381645, -2.89622307, 2.31985879, 0.95676756),
    "right": (-0.21795264, 1.39241469, 1.38053775, -2.16376543, 2.89616871, 2.32003069, 1.66032434),
}


@dataclass
class PandaTwoArmLiftTrayEnvironmentCfg(SharpaIiwa14TwoArmLiftTrayEnvironmentCfg):
    """Configure lift-tray for two fixed-base Franka Panda arms with Sharpa hands."""

    _required_embodiment: ClassVar[str] = "sharpa_panda"
    embodiment: str = _required_embodiment


@register_environment
class PandaTwoArmLiftTrayEnvironment(
    _TwoArmLiftTrayBuilder, ArenaEnvironmentFactory[PandaTwoArmLiftTrayEnvironmentCfg]
):
    """Put both objects into the tray using the two independent Panda arms."""

    name = "panda_two_arm_lift_tray"
    _legacy_argparse_cfg_type = PandaTwoArmLiftTrayEnvironmentCfg

    def build(self, cfg: PandaTwoArmLiftTrayEnvironmentCfg) -> IsaacLabArenaEnvironment:
        arena = super().build(cfg)
        if USE_TRAINING_START_POSE and cfg.control_mode == "joint" and cfg.teleop_device is None:
            assert arena.embodiment is not None
            scene_cfg = arena.embodiment.scene_config
            for side, arm_cfg in (("left", scene_cfg.left_arm), ("right", scene_cfg.right_arm)):
                arm_cfg.init_state.joint_pos = arm_cfg.init_state.joint_pos | dict(
                    zip(PANDA_ARM_JOINT_NAMES, _TRAINING_START_ARM_RAD[side], strict=True)
                )
        return arena

    @staticmethod
    def _palm_prim_path(side: str) -> str:
        # The imported Panda USD stores each hand link directly under its articulation.
        return f"{{ENV_REGEX_NS}}/{side.title()}Arm/{side}_hand_C_MC"
