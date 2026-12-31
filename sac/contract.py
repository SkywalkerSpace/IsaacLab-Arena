# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Wire contract shared by the single-scene Sharpa Can Sort server and learner."""

from dataclasses import dataclass

import numpy as np

from isaac_rl_posttraining.data import ActionSpec, Array, Observation, ObservationSpec, Text, dim

TASK = "sharpa_one_arm_can_sort_random"
ARM_WIDTH = 7
HAND_WIDTH = 22
JOINT_WIDTH = ARM_WIDTH + HAND_WIDTH
IMAGE_SIZE = 512
DEFAULT_MAX_EPISODE_STEPS = 500
CAMERA_KEYS = ("ego_view", "right_wrist", "front_view")
REMOVE_OBSERVATION_KEYS = (*CAMERA_KEYS, "joint_target_low", "joint_target_high", "prompt")


@dataclass(frozen=True)
class SharpaObservation(Observation):
    """Raw images, measured joint positions, and physical target bounds [rad]."""

    ego_view: Array[np.uint8, dim.H, dim.W, 3]
    right_wrist: Array[np.uint8, dim.H, dim.W, 3]
    front_view: Array[np.uint8, dim.H, dim.W, 3]
    state: Array[np.float32, dim.joints]
    joint_target_low: Array[np.float32, dim.joints]
    joint_target_high: Array[np.float32, dim.joints]
    prompt: Text


def observation_spec() -> ObservationSpec:
    """Return the fixed-size observation declaration for the Panda camera rig."""
    return SharpaObservation.declared_spec({"H": IMAGE_SIZE, "W": IMAGE_SIZE, "joints": JOINT_WIDTH})


def action_spec() -> ActionSpec:
    """Return the width of one normalized arm-then-hand joint target."""
    return ActionSpec(width=JOINT_WIDTH)


def joint_targets_rad(actions: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Map a nonempty chunk of normalized actions to physical joint targets [rad]."""
    if actions.ndim != 2 or actions.shape[1] != JOINT_WIDTH or actions.shape[0] == 0:
        raise ValueError(f"expected a nonempty [chunk, {JOINT_WIDTH}] action array, got {actions.shape}")
    if not np.isfinite(actions).all():
        raise ValueError("joint targets must be finite")
    fractions = (np.clip(actions, -1.0, 1.0) + 1.0) * 0.5
    return np.clip(low + (high - low) * fractions, low, high)
