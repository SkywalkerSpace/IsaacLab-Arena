# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared, simulator-independent Sharpa recording and policy layout."""

TRACKED_FINGER_JOINT_SUFFIXES = (
    "1_thumb_CMC_FE",
    "thumb_MCP_FE",
    "thumb_IP",
    "2_index_MCP_FE",
    "index_PIP",
    "index_DIP",
    "3_middle_MCP_FE",
    "middle_PIP",
    "middle_DIP",
    "4_ring_MCP_FE",
    "ring_PIP",
    "ring_DIP",
    "pinky_MCP_FE",
    "pinky_PIP",
    "pinky_DIP",
    "thumb_CMC_AA",  # Keep the existing flexion channels in their original order.
)
SIDES = ("left", "right")
ARM_JOINT_NAMES = tuple(f"iiwa14_joint_{i}" for i in range(1, 8))
PANDA_ARM_JOINT_NAMES = tuple(f"panda_joint{i}" for i in range(1, 8))
JOINT_FEATURE_GROUPS = {
    "left_arm_joints": len(ARM_JOINT_NAMES),
    "left_hand_joints": len(TRACKED_FINGER_JOINT_SUFFIXES),
    "right_arm_joints": len(ARM_JOINT_NAMES),
    "right_hand_joints": len(TRACKED_FINGER_JOINT_SUFFIXES),
}
JOINT_ACTION_TERMS = ("left_joint_pos", "right_joint_pos")
POSE_DIM = 7
WRIST_VALID = POSE_DIM
FINGER_BENDS = slice(WRIST_VALID + 1, WRIST_VALID + 1 + len(TRACKED_FINGER_JOINT_SUFFIXES))
FINGERS_VALID = FINGER_BENDS.stop
HAND_ACTION_DIM = FINGERS_VALID + 1
# Live XR mode 0/1; robot command mode 2. The final slot is a bit mask in robot command mode.
COMMAND_MODE = 2.0
MOVE_ARM = 1
MOVE_FINGERS = 2
FEATURE_GROUPS = {
    "left_palm_pose": POSE_DIM,
    "left_hand": len(TRACKED_FINGER_JOINT_SUFFIXES),
    "right_palm_pose": POSE_DIM,
    "right_hand": len(TRACKED_FINGER_JOINT_SUFFIXES),
}
# Ordered scene sensor names and their LeRobot/GR00T video aliases.
CAMERA_VIDEO_KEYS = {
    "robot_pov_cam": "ego_view",
    "left_wrist_cam": "left_wrist",
    "right_wrist_cam": "right_wrist",
    "front_cam": "front_view",
}
LANGUAGE_KEY = "annotation.human.action.task_description"

RIGHT_ARM_SIDES = ("right",)
RIGHT_ARM_JOINT_FEATURE_GROUPS = {key: width for key, width in JOINT_FEATURE_GROUPS.items() if key.startswith("right_")}
RIGHT_ARM_CAMERA_VIDEO_KEYS = {name: key for name, key in CAMERA_VIDEO_KEYS.items() if name != "left_wrist_cam"}


def feature_names() -> list[str]:
    names = []
    for side in SIDES:
        names.extend(f"{side}_palm_{part}" for part in ("x", "y", "z", "qx", "qy", "qz", "qw"))
        names.extend(f"{side}_{suffix}" for suffix in TRACKED_FINGER_JOINT_SUFFIXES)
    return names


def joint_feature_names(
    arm_joint_names: tuple[str, ...] = ARM_JOINT_NAMES, *, sides: tuple[str, ...] = SIDES
) -> list[str]:
    return [f"{side}_{name}" for side in sides for name in (*arm_joint_names, *TRACKED_FINGER_JOINT_SUFFIXES)]
