# Copyright (c) 2027, The Isaac Lab Arena Project Developers.
# SPDX-License-Identifier: Apache-2.0

"""Canonical model joint order, not hardware wiring or calibration."""

from dataclasses import dataclass

from isaaclab_arena.utils.sharpa_schema import RIGHT_ARM_JOINT_NAMES_BY_EMBODIMENT, RIGHT_ARM_SIDES, SHARPA_LAYOUT


@dataclass(frozen=True)
class ArmProfile:
    embodiment: str
    arm_joint_names: tuple[str, ...]

    @property
    def joint_groups(self) -> dict[str, tuple[str, ...]]:
        return {
            "right_arm_joints": self.arm_joint_names,
            "right_hand_joints": tuple(SHARPA_LAYOUT.robot_joint_names((), RIGHT_ARM_SIDES)),
        }


def _profile(embodiment: str) -> ArmProfile:
    return ArmProfile(embodiment, RIGHT_ARM_JOINT_NAMES_BY_EMBODIMENT[embodiment])


ARM_PROFILES = {
    "aubo_i5": _profile("sharpa_aubo_i5_right_arm"),
    "panda": _profile("sharpa_panda_right_arm"),
}
