# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from isaaclab_arena.assets.register import register_environment
from isaaclab_arena.environments.arena_environment_factory import ArenaEnvironmentFactory

from isaaclab_arena_environments._two_arm_lift_tray import TwoArmLiftTrayBuilder, TwoArmLiftTrayEnvironmentCfg


@dataclass
class SharpaIiwa14TwoArmLiftTrayEnvironmentCfg(TwoArmLiftTrayEnvironmentCfg):
    """Configure the lift-tray task for the fixed-base dual Sharpa IIWA14 embodiment."""

    _required_embodiment: ClassVar[str] = "sharpa_iiwa14"
    embodiment: str = _required_embodiment


@register_environment
class SharpaIiwa14TwoArmLiftTrayEnvironment(
    TwoArmLiftTrayBuilder, ArenaEnvironmentFactory[SharpaIiwa14TwoArmLiftTrayEnvironmentCfg]
):
    """Put both objects into the tray using the two independent IIWA14 arms."""

    name = "sharpa_iiwa14_two_arm_lift_tray"
    _legacy_argparse_cfg_type = SharpaIiwa14TwoArmLiftTrayEnvironmentCfg

    @staticmethod
    def _palm_prim_path(side: str) -> str:
        link_path = "/".join(f"iiwa14_link_{index}" for index in range(8))
        return (
            f"{{ENV_REGEX_NS}}/{side.title()}Arm/Geometry/{link_path}/iiwa14_link_ee/"
            f"sharpa_mount/{side}_hand_C_MC"
        )
