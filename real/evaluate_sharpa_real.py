# Copyright (c) 2027, The Isaac Lab Arena Project Developers.
# SPDX-License-Identifier: Apache-2.0

"""Inspect one Sharpa action chunk without any hardware access."""

import argparse
import json
from pathlib import Path

import numpy as np

from .arm_profiles import ARM_PROFILES, ArmProfile
from .policy_io import FRAME_SHAPE, VIDEO_KEYS, build_observation, decode_targets, request_local_action


def synthetic_observation(profile: ArmProfile) -> dict[str, np.ndarray]:
    arrays = {key: np.full(FRAME_SHAPE, idx, dtype=np.uint8) for idx, key in enumerate(VIDEO_KEYS)}
    for key, names in profile.joint_groups.items():
        arrays[key] = np.linspace(0.0, 0.1, len(names), dtype=np.float32)
    return arrays


def load_observation(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", "--sharpa_arm", choices=ARM_PROFILES, default="aubo_i5")
    parser.add_argument("--observation", type=Path, help="Single-frame NPZ in canonical model order.")
    parser.add_argument("--instruction", help="Checkpoint task instruction (required with --server).")
    parser.add_argument("--action-chunk-length", type=int, default=16)
    parser.add_argument("--server", action="store_true", help="Use the existing GR00T server on loopback instead of mock.")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--timeout-ms", type=int, default=30000)
    args = parser.parse_args(argv)
    if args.action_chunk_length <= 0 or args.timeout_ms <= 0 or not 1 <= args.port <= 65535:
        parser.error("Chunk length and timeout must be positive; port must be in 1–65535.")
    if args.server and (args.observation is None or not args.instruction):
        parser.error("--server requires both --observation and --instruction.")
    if args.observation is not None and args.observation.suffix.lower() != ".npz":
        parser.error("--observation must point to an .npz file.")

    profile = ARM_PROFILES[args.arm]
    try:
        arrays = synthetic_observation(profile) if args.observation is None else load_observation(args.observation)
        instruction = "Dry-run fixture." if args.instruction is None else args.instruction
        obs = build_observation(profile, arrays, instruction)
        if args.server:
            action = request_local_action(profile, obs, args.port, args.timeout_ms)
        else:
            # Deterministic stand-in, not a trained policy: repeat the measured position.
            action = {key: np.repeat(values, 16, axis=1) for key, values in obs["state"].items()}
        targets = decode_targets(profile, action, args.action_chunk_length)
    except (ImportError, OSError, ValueError) as error:
        parser.error(str(error))

    report = {
        "mode": "dry-run",
        "hardware_commands_sent": 0,
        "arm": args.arm,
        "embodiment": profile.embodiment,
        "policy": "gr00t" if args.server else "mock",
        "observation": "synthetic" if args.observation is None else "npz",
        "camera_modalities": list(obs["video"]),
        "action_shapes": {key: list(values.shape) for key, values in targets.items()},
        "first_target_by_joint": {
            key: dict(zip(names, targets[key][0].tolist(), strict=True)) for key, names in profile.joint_groups.items()
        },
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
