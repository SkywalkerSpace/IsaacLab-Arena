# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
from typing import Literal

from isaaclab_arena.environments.arena_environment_factory import ArenaEnvironmentCfg
from isaaclab_arena.utils.sharpa_schema import validate_right_sharpa_embodiment


_ARM_EMBODIMENTS = {"panda": "sharpa_panda_right_arm", "aubo_i5": "sharpa_aubo_i5_right_arm"}


@dataclass
class SharpaOneArmCfg(ArenaEnvironmentCfg):
    """Select the arm and control mode for right Sharpa tasks."""

    embodiment: str = "sharpa_panda_right_arm"
    """Legacy full embodiment name, used when sharpa_arm is unset."""
    sharpa_arm: Literal["panda", "aubo_i5"] | None = None
    """Arm carrying the right Sharpa hand; takes precedence over embodiment."""
    teleop_device: str | None = None
    control_mode: str = "joint"
    """Use pose control for XR, pose replay, and Mimic; use joint targets for policy rollouts."""

    @property
    def arm_embodiment(self) -> str:
        return self.embodiment if self.sharpa_arm is None else _ARM_EMBODIMENTS[self.sharpa_arm]

    def __post_init__(self) -> None:
        if self.sharpa_arm is not None and self.sharpa_arm not in _ARM_EMBODIMENTS:
            raise ValueError("sharpa_arm must be 'panda' or 'aubo_i5'.")
        validate_right_sharpa_embodiment(self.arm_embodiment)
        if self.teleop_device not in (None, "openxr"):
            raise ValueError("Single-arm Sharpa tasks support only 'openxr' for teleoperation.")
        if self.control_mode not in ("joint", "pose"):
            raise ValueError("Single-arm Sharpa control_mode must be 'joint' or 'pose'.")
