# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from isaaclab_arena.utils.sharpa_iiwa14_schema import (
    COMMAND_MODE,
    FEATURE_GROUPS,
    FINGER_BENDS,
    FINGERS_VALID,
    HAND_ACTION_DIM,
    JOINT_FEATURE_GROUPS,
    POSE_DIM,
    WRIST_VALID,
)


def extract_sharpa_features(trajectory, action_key: str) -> tuple[np.ndarray, np.ndarray]:
    """Read aligned state/action rows from a Sharpa replay HDF5 episode."""
    raw = np.asarray(trajectory[action_key], dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != 2 * HAND_ACTION_DIM or not len(raw):
        raise ValueError(f"Expected nonempty (T, {2 * HAND_ACTION_DIM}) Sharpa robot commands, got {raw.shape}.")
    packets = raw.reshape(-1, 2, HAND_ACTION_DIM)
    if not np.isfinite(packets).all() or not np.all(packets[..., WRIST_VALID] == COMMAND_MODE):
        raise ValueError("Expected finite Sharpa robot commands (mode 2), not legacy raw XR or processed joint targets.")
    if not np.isin(packets[..., FINGERS_VALID], (0, 1, 2, 3)).all():
        raise ValueError("Invalid Sharpa command mask.")
    action = np.concatenate((packets[..., :POSE_DIM], packets[..., FINGER_BENDS]), axis=-1).reshape(len(raw), -1)
    obs = trajectory["obs"]
    groups = []
    for name, width in FEATURE_GROUPS.items():
        group = np.asarray(obs[name], dtype=np.float32)
        if group.shape != (len(raw), width) or not np.isfinite(group).all():
            raise ValueError(f"Expected finite obs/{name} with shape {(len(raw), width)}, got {group.shape}.")
        groups.append(group)
    state = np.concatenate(groups, axis=-1)
    for values in (state, action):
        for offset in (0, POSE_DIM + (FINGER_BENDS.stop - FINGER_BENDS.start)):
            quat = values[:, offset + 3 : offset + POSE_DIM]
            norm = np.linalg.norm(quat, axis=-1, keepdims=True)
            if np.any(np.abs(norm - 1.0) > 1e-3):
                raise ValueError("Sharpa pose data has a non-unit XYZW quaternion.")
            quat[:] = np.where(quat[:, 3:4] < 0, -quat / norm, quat / norm)
    return state, action


def extract_sharpa_joint_features(trajectory, action_key: str) -> tuple[np.ndarray, np.ndarray]:
    """Pair pre-step measured positions with the controller targets applied on that step."""
    if action_key != "processed_actions":
        raise ValueError("Sharpa joint conversion requires processed_actions, not pose packets.")
    if action_key not in trajectory:
        raise ValueError("Missing processed_actions; replay the source demos with the current Sharpa workflow.")
    # Replay concatenates action terms in execution order: left arm/hand, then right arm/hand.
    action = np.asarray(trajectory[action_key], dtype=np.float32)
    width = sum(JOINT_FEATURE_GROUPS.values())
    if action.ndim != 2 or action.shape[1] != width or not len(action) or not np.isfinite(action).all():
        raise ValueError(f"Expected finite, nonempty Sharpa processed_actions with shape (T, {width}), got {action.shape}.")

    groups = []
    for name, size in JOINT_FEATURE_GROUPS.items():
        if name not in trajectory["obs"]:
            raise ValueError(f"Missing obs/{name}; replay the source demos with the current Sharpa workflow.")
        state = np.asarray(trajectory["obs"][name], dtype=np.float32)
        if state.shape != (len(action), size) or not np.isfinite(state).all():
            raise ValueError(f"Expected finite obs/{name} with shape {(len(action), size)}, got {state.shape}.")
        groups.append(state)
    return np.concatenate(groups, axis=-1), action


def validate_sharpa_annotations(episodes) -> int:
    """Reject annotations whose first edges cannot segment both pickups, placement and the lift."""
    if not len(episodes):
        raise ValueError("No successful annotated Sharpa episodes.")
    for name, episode in episodes.items():
        try:
            _, action = extract_sharpa_features(episode, "actions")
            signals = episode["obs/datagen_info/subtask_term_signals"]
            boundaries = {}
            for signal in ("obj0_lifted", "obj1_lifted", "objects_placed"):
                values = np.asarray(signals[signal]).reshape(-1)
                if len(values) != len(action) or not np.isin(values, (0, 1)).all() or values[0]:
                    raise ValueError(f"{signal} must be binary, initially false, and aligned with actions.")
                rising = np.flatnonzero(np.diff(values.astype(np.int8)) == 1)
                if not len(rising):
                    raise ValueError(f"{signal} never becomes true.")
                # The pinned Mimic pool makes the boundary exclusive after the first true row.
                boundaries[signal] = rising[0] + 2
            if not max(boundaries["obj0_lifted"], boundaries["obj1_lifted"]) < boundaries["objects_placed"] < len(action):
                raise ValueError("Both pickups must precede placement, followed by a nonempty lift segment.")
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Invalid Sharpa Mimic annotations in {name}: {exc}") from exc
    return len(episodes)


def main():
    import argparse

    import h5py

    parser = argparse.ArgumentParser(description="Validate annotated Sharpa lift-tray demos before Mimic generation.")
    parser.add_argument("dataset")
    args = parser.parse_args()
    with h5py.File(args.dataset, "r") as dataset:
        count = validate_sharpa_annotations(dataset["data"])
    print(f"Validated {count} Sharpa Mimic annotations.")


if __name__ == "__main__":
    main()
