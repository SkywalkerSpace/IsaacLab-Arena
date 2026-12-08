# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Print the first Sharpa demo's palm commands and rigid-object initial state.

From the repository root:
    python -m assets.inspect_sharpa_demo /path/to/recorded.hdf5 --frames 5

Reads the HDF5 file without starting Isaac Sim or modifying the file.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np

from isaaclab_arena.utils.sharpa_iiwa14_schema import (
    COMMAND_MODE,
    FINGER_BENDS,
    FINGERS_VALID,
    HAND_ACTION_DIM,
    MOVE_ARM,
    MOVE_FINGERS,
    POSE_DIM,
    SIDES,
    TRACKED_FINGER_JOINT_SUFFIXES,
    WRIST_VALID,
)


def _format(values) -> str:
    return np.array2string(np.asarray(values), precision=6, max_line_width=160)


def _print_initial_objects(demo: h5py.Group) -> None:
    path = "initial_state/rigid_object"
    print(f"\n{demo.name}/{path}:")
    objects = demo.get(path)
    if not isinstance(objects, h5py.Group) or len(objects) == 0:
        print("  No rigid-object initial state found.")
        return

    def print_leaf(name: str, leaf: h5py.Group | h5py.Dataset) -> None:
        if isinstance(leaf, h5py.Dataset):
            print(f"  {name} [shape={leaf.shape}, dtype={leaf.dtype}]: {_format(leaf[()])}")

    print("  root_pose order: x, y, z, qx, qy, qz, qw (current Isaac Lab convention)")
    objects.visititems(print_leaf)


def _print_actions(demo: h5py.Group, frames: int | None) -> None:
    print(f"\n{demo.name}/actions:")
    actions = demo.get("actions")
    if not isinstance(actions, h5py.Dataset):
        print("  No actions dataset found.")
        return

    print(f"  shape={actions.shape}, dtype={actions.dtype}")
    expected_width = len(SIDES) * HAND_ACTION_DIM
    if actions.ndim != 2 or actions.shape[1] != expected_width:
        print(f"  Expected (T, {expected_width}) Sharpa pose packets; showing raw actions instead.")
        print(_format(actions[()] if actions.ndim == 0 else actions[:frames]))
        return

    print("  palm: env-local [x, y, z] in meters, orientation [qx, qy, qz, qw]")
    print(f"  mode {COMMAND_MODE:g}: absolute palm/finger command")
    print(f"  command flags: {MOVE_ARM}=move arm, {MOVE_FINGERS}=move fingers, {MOVE_ARM + MOVE_FINGERS}=move both")
    print(f"  finger order (rad): {', '.join(TRACKED_FINGER_JOINT_SUFFIXES)}")
    for index, row in enumerate(actions[:frames]):
        print(f"  frame {index}:")
        for side, packet in zip(SIDES, row.reshape(len(SIDES), HAND_ACTION_DIM)):
            mode, flags = packet[WRIST_VALID], packet[FINGERS_VALID]
            print(f"    {side}: mode={mode:g} flags={flags:g}")
            if mode == COMMAND_MODE:
                print(f"      palm xyz={_format(packet[:3])} quat_xyzw={_format(packet[3:POSE_DIM])}")
                print(f"      fingers={_format(packet[FINGER_BENDS])}")
            else:
                print(f"      raw packet (not an absolute command)={_format(packet)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("hdf5_file", type=Path, help="Original Sharpa demonstration HDF5 file.")
    parser.add_argument("--frames", type=int, default=3, help="Number of action frames to print (0 for all).")
    args = parser.parse_args()
    if args.frames < 0:
        parser.error("--frames must be nonnegative")

    path = args.hdf5_file.expanduser()
    try:
        hdf5 = h5py.File(path, "r")
    except OSError as exc:
        parser.error(f"cannot open {path}: {exc}")

    with hdf5:
        data = hdf5.get("data")
        if not isinstance(data, h5py.Group):
            parser.error("HDF5 file has no /data group")
        demos = []
        for name in data:
            prefix, _, number = name.partition("_")
            if prefix == "demo" and number.isdecimal() and isinstance(data[name], h5py.Group):
                demos.append((int(number), name))
        if not demos:
            parser.error("HDF5 file contains no /data/demo_<number> groups")

        _, name = min(demos)
        demo = data[name]
        print(f"{path}: {len(demos)} demo(s), inspecting {demo.name}")
        for key in ("env_args", "fps", "step_dt"):
            if key in data.attrs:
                print(f"  {key}: {data.attrs[key]}")
        for key in ("num_samples", "seed", "source_episode", "success"):
            if key in demo.attrs:
                print(f"  {key}: {demo.attrs[key]}")
        _print_initial_objects(demo)
        _print_actions(demo, args.frames or None)


if __name__ == "__main__":
    main()
