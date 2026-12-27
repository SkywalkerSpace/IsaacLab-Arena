# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared, simulator-independent Sharpa recording and policy layout."""

from dataclasses import dataclass

TRACKED_FINGER_JOINT_SUFFIXES = (
    "1_thumb_CMC_FE",
    "thumb_CMC_AA",
    "thumb_MCP_FE",
    "thumb_MCP_AA",
    "thumb_IP",
    "2_index_MCP_FE",
    "index_MCP_AA",
    "index_PIP",
    "index_DIP",
    "3_middle_MCP_FE",
    "middle_MCP_AA",
    "middle_PIP",
    "middle_DIP",
    "4_ring_MCP_FE",
    "ring_MCP_AA",
    "ring_PIP",
    "ring_DIP",
    "5_pinky_CMC",
    "pinky_MCP_FE",
    "pinky_MCP_AA",
    "pinky_PIP",
    "pinky_DIP",
)
SIDES = ("left", "right")
PANDA_ARM_JOINT_NAMES = tuple(f"panda_joint{i}" for i in range(1, 8))
AUBO_I5_ARM_JOINT_NAMES = (
    "shoulder_joint",
    "upperArm_joint",
    "foreArm_joint",
    "wrist1_joint",
    "wrist2_joint",
    "wrist3_joint",
)
RIGHT_ARM_JOINT_NAMES_BY_EMBODIMENT = {
    "sharpa_panda_right_arm": PANDA_ARM_JOINT_NAMES,
    "sharpa_aubo_i5_right_arm": AUBO_I5_ARM_JOINT_NAMES,
}
JOINT_ACTION_TERMS = ("left_joint_pos", "right_joint_pos")
POSE_DIM = 7
WRIST_VALID = POSE_DIM


def validate_right_sharpa_embodiment(embodiment: str) -> None:
    """Check that a task's embodiment implements the single right Sharpa interface."""
    if embodiment not in RIGHT_ARM_JOINT_NAMES_BY_EMBODIMENT:
        supported = ", ".join(RIGHT_ARM_JOINT_NAMES_BY_EMBODIMENT)
        raise ValueError(f"Expected a right Sharpa embodiment ({supported}); got {embodiment!r}.")


@dataclass(frozen=True)
class SharpaLayout:
    """Order of hand targets in joint observations and XR/pose packets."""

    hand_joint_suffixes: tuple[str, ...]

    @property
    def joint_group_sizes(self) -> dict[str, int]:
        sizes = {}
        for side in SIDES:
            sizes[f"{side}_arm_joints"] = len(PANDA_ARM_JOINT_NAMES)
            sizes[f"{side}_hand_joints"] = len(self.hand_joint_suffixes)
        return sizes

    @property
    def pose_group_sizes(self) -> dict[str, int]:
        sizes = {}
        for side in SIDES:
            sizes[f"{side}_palm_pose"] = POSE_DIM
            sizes[f"{side}_hand"] = len(self.hand_joint_suffixes)
        return sizes

    def pose_feature_names(self, *, sides: tuple[str, ...] = SIDES) -> list[str]:
        names = []
        for side in sides:
            names.extend(f"{side}_palm_{part}" for part in ("x", "y", "z", "qx", "qy", "qz", "qw"))
            names.extend(f"{side}_{suffix}" for suffix in self.hand_joint_suffixes)
        return names

    @property
    def finger_bends(self) -> slice:
        return slice(WRIST_VALID + 1, self.finger_valid)

    @property
    def finger_valid(self) -> int:
        return WRIST_VALID + 1 + len(self.hand_joint_suffixes)

    @property
    def xr_hand_dim(self) -> int:
        return self.finger_valid + 1

    def joint_feature_names(self, *, sides: tuple[str, ...] = SIDES) -> list[str]:
        return self.robot_joint_names(PANDA_ARM_JOINT_NAMES, sides)

    def robot_joint_names(self, arm_joint_names: tuple[str, ...], sides: tuple[str, ...]) -> list[str]:
        names = (*arm_joint_names, *self.hand_joint_suffixes)
        return [f"{side}_{name}" for side in sides for name in names]


SHARPA_LAYOUT = SharpaLayout(TRACKED_FINGER_JOINT_SUFFIXES)

JOINT_FEATURE_GROUPS = SHARPA_LAYOUT.joint_group_sizes
FINGER_BENDS = SHARPA_LAYOUT.finger_bends
FINGERS_VALID = SHARPA_LAYOUT.finger_valid
HAND_ACTION_DIM = SHARPA_LAYOUT.xr_hand_dim
# Live XR mode 0/1; robot command mode 2. The final slot is a bit mask in robot command mode.
COMMAND_MODE = 2.0
MOVE_ARM = 1
MOVE_FINGERS = 2
FEATURE_GROUPS = SHARPA_LAYOUT.pose_group_sizes
# Ordered scene sensor names and their LeRobot/GR00T video aliases.
CAMERA_VIDEO_KEYS = {
    "robot_pov_cam": "ego_view",
    "left_wrist_cam": "left_wrist",
    "right_wrist_cam": "right_wrist",
    "front_cam": "front_view",
}
LANGUAGE_KEY = "annotation.human.action.task_description"

RIGHT_ARM_SIDES = ("right",)
RIGHT_ARM_CAMERA_VIDEO_KEYS = {name: key for name, key in CAMERA_VIDEO_KEYS.items() if name != "left_wrist_cam"}


def right_arm_joint_feature_groups(embodiment: str) -> dict[str, int]:
    """Return arm and hand widths in the order used by single-arm joint policies."""
    validate_right_sharpa_embodiment(embodiment)
    return {
        "right_arm_joints": len(RIGHT_ARM_JOINT_NAMES_BY_EMBODIMENT[embodiment]),
        "right_hand_joints": len(SHARPA_LAYOUT.hand_joint_suffixes),
    }


RIGHT_ARM_JOINT_FEATURE_GROUPS = right_arm_joint_feature_groups("sharpa_panda_right_arm")


def feature_names() -> list[str]:
    return SHARPA_LAYOUT.pose_feature_names()


def joint_feature_names(arm_joint_names: tuple[str, ...], *, sides: tuple[str, ...] = SIDES) -> list[str]:
    return SHARPA_LAYOUT.robot_joint_names(arm_joint_names, sides)
