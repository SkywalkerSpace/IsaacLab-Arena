# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from typing import ClassVar

from isaaclab_arena.assets.register import register_environment
from isaaclab_arena.environments.arena_environment_factory import ArenaEnvironmentFactory

from isaaclab_arena_environments.sharpa_iiwa14_two_arm_lift_tray_environment import (
    _TwoArmLiftTrayBuilder,
    SharpaIiwa14TwoArmLiftTrayEnvironmentCfg,
)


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

    @staticmethod
    def _palm_prim_path(side: str) -> str:
        # The imported Panda USD stores each hand link directly under its articulation.
        return f"{{ENV_REGEX_NS}}/{side.title()}Arm/{side}_hand_C_MC"
