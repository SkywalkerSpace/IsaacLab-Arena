# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from isaaclab_arena.utils.sharpa_schema import (
    COMMAND_MODE,
    FEATURE_GROUPS,
    JOINT_FEATURE_GROUPS,
    POSE_DIM,
    SHARPA_LAYOUT,
    WRIST_VALID,
    right_arm_joint_feature_groups,
)


def extract_sharpa_features(
    trajectory, action_key: str, *, right_arm_only: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Read aligned pose state/action rows from a Sharpa HDF5 episode."""
    num_hands = 1 if right_arm_only else 2
    width = num_hands * SHARPA_LAYOUT.xr_hand_dim
    raw = np.asarray(trajectory[action_key], dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != width or not len(raw):
        raise ValueError(f"Expected nonempty (T, {width}) Sharpa robot commands for 22-axis hands, got {raw.shape}.")
    packets = raw.reshape(-1, num_hands, SHARPA_LAYOUT.xr_hand_dim)
    if not np.isfinite(packets).all() or not np.all(packets[..., WRIST_VALID] == COMMAND_MODE):
        raise ValueError("Expected finite Sharpa robot commands (mode 2), not raw XR or processed joint targets.")
    if not np.isin(packets[..., SHARPA_LAYOUT.finger_valid], (0, 1, 2, 3)).all():
        raise ValueError("Invalid Sharpa command mask.")
    pose_and_fingers = np.concatenate((packets[..., :POSE_DIM], packets[..., SHARPA_LAYOUT.finger_bends]), axis=-1)
    action = pose_and_fingers.reshape(len(raw), -1)
    obs = trajectory["obs"]
    groups = []
    for name, width in FEATURE_GROUPS.items():
        if right_arm_only and not name.startswith("right_"):
            continue
        # Panda pose recordings may reuse their joint observations for the hand state.
        obs_name = f"{name}_joints" if name.endswith("_hand") and name not in obs else name
        group = np.asarray(obs[obs_name], dtype=np.float32)
        if group.shape != (len(raw), width) or not np.isfinite(group).all():
            raise ValueError(f"Expected finite obs/{obs_name} with shape {(len(raw), width)}, got {group.shape}.")
        groups.append(group)
    state = np.concatenate(groups, axis=-1)
    for values in (state, action):
        for hand_index in range(num_hands):
            offset = hand_index * (POSE_DIM + len(SHARPA_LAYOUT.hand_joint_suffixes))
            quat = values[:, offset + 3 : offset + POSE_DIM]
            norm = np.linalg.norm(quat, axis=-1, keepdims=True)
            if np.any(np.abs(norm - 1.0) > 1e-3):
                raise ValueError("Sharpa pose data has a non-unit XYZW quaternion.")
            quat[:] = np.where(quat[:, 3:4] < 0, -quat / norm, quat / norm)
    return state, action


def extract_sharpa_joint_features(
    trajectory, action_key: str, *, right_arm_only: bool = False, right_arm_embodiment: str = "sharpa_panda_right_arm"
) -> tuple[np.ndarray, np.ndarray]:
    """Pair pre-step measured positions with the controller targets applied on that step."""
    if action_key != "processed_actions":
        raise ValueError("Sharpa joint conversion requires processed_actions, not pose packets.")
    if action_key not in trajectory:
        raise ValueError("Missing processed_actions; replay the source demos with the current Sharpa workflow.")
    # Replay concatenates action terms in execution order: arm/hand per active side.
    feature_groups = right_arm_joint_feature_groups(right_arm_embodiment) if right_arm_only else JOINT_FEATURE_GROUPS
    action = np.asarray(trajectory[action_key], dtype=np.float32)
    width = sum(feature_groups.values())
    if action.ndim != 2 or action.shape[1] != width or not len(action) or not np.isfinite(action).all():
        raise ValueError(
            f"Expected finite, nonempty Sharpa processed_actions with shape (T, {width}) for 22-axis hands, "
            f"got {action.shape}."
        )

    obs = trajectory["obs"]
    if right_arm_only and any(name.startswith("left_") for name in obs):
        raise ValueError("Right-arm replay contains left-arm observations; use a right-arm-only recording and replay.")
    groups = []
    for name, size in feature_groups.items():
        if name not in obs:
            raise ValueError(f"Missing obs/{name}; replay the source demos with the current Sharpa workflow.")
        state = np.asarray(obs[name], dtype=np.float32)
        if state.shape != (len(action), size) or not np.isfinite(state).all():
            raise ValueError(f"Expected finite obs/{name} with shape {(len(action), size)}, got {state.shape}.")
        groups.append(state)
    return np.concatenate(groups, axis=-1), action


def validate_sharpa_annotations(episodes, *, right_arm_only: bool = False) -> int:
    """Validate Sharpa pose actions and observations independently of task boundaries."""
    if not len(episodes):
        raise ValueError("No successful annotated Sharpa episodes.")
    for name, episode in episodes.items():
        try:
            extract_sharpa_features(episode, "actions", right_arm_only=right_arm_only)
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Invalid Sharpa pose data in {name}: {exc}") from exc
    return len(episodes)


def main():
    import argparse

    import h5py

    parser = argparse.ArgumentParser(description="Validate the Sharpa pose data format before Mimic generation.")
    parser.add_argument("dataset")
    parser.add_argument("--right-arm-only", action="store_true", help="Validate right-arm Sharpa recordings.")
    args = parser.parse_args()
    with h5py.File(args.dataset, "r") as dataset:
        count = validate_sharpa_annotations(dataset["data"], right_arm_only=args.right_arm_only)
    print(f"Validated {count} Sharpa Mimic annotations.")


if __name__ == "__main__":
    main()
