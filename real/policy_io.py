# Copyright (c) 2027, The Isaac Lab Arena Project Developers.
# SPDX-License-Identifier: Apache-2.0

"""Single-observation NumPy boundary for the existing Sharpa GR00T server."""

import numpy as np

from isaaclab_arena.utils.sharpa_schema import LANGUAGE_KEY, RIGHT_ARM_CAMERA_VIDEO_KEYS

from .arm_profiles import ArmProfile

VIDEO_KEYS = tuple(RIGHT_ARM_CAMERA_VIDEO_KEYS.values())
FRAME_SHAPE = (512, 512, 3)


def build_observation(profile: ArmProfile, arrays: dict[str, np.ndarray], instruction: str) -> dict:
    if not instruction.strip():
        raise ValueError("Language instruction must not be empty.")
    expected = set(VIDEO_KEYS) | set(profile.joint_groups)
    if set(arrays) != expected:
        raise ValueError(
            f"Observation keys: missing {sorted(expected - arrays.keys())}, "
            f"unexpected {sorted(arrays.keys() - expected)}."
        )
    video = {}
    state = {}
    for key in VIDEO_KEYS:
        rgb = arrays[key]
        if rgb.shape != FRAME_SHAPE or rgb.dtype != np.uint8:
            raise ValueError(f"{key}: expected uint8 {FRAME_SHAPE}, got {rgb.dtype} {rgb.shape}.")
        video[key] = rgb[None, None]
    for key, names in profile.joint_groups.items():
        values = _float_array(arrays[key], key)
        if values.shape != (len(names),) or not np.isfinite(values).all():
            raise ValueError(f"{key}: expected {len(names)} finite joint positions, got shape {values.shape}.")
        state[key] = values[None, None]
    return {"video": video, "state": state, "language": {LANGUAGE_KEY: [[instruction]]}}


def _float_array(values, key: str) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype.kind not in "fiu":
        raise ValueError(f"{key}: expected real numeric values, got {array.dtype}.")
    with np.errstate(over="ignore", invalid="ignore"):
        return array.astype(np.float32, copy=False)


def decode_targets(profile: ArmProfile, action: dict, chunk_length: int) -> dict[str, np.ndarray]:
    """Validate absolute targets and remove the batch axis without mixing arm and hand."""
    if chunk_length <= 0:
        raise ValueError("Chunk length must be positive.")
    groups = profile.joint_groups
    if not isinstance(action, dict) or action.keys() != groups.keys():
        raise ValueError(f"Expected exactly these action groups: {list(groups)}.")
    targets = {}
    horizon = None
    for key, names in groups.items():
        values = _float_array(action[key], key)
        if values.ndim != 3 or values.shape[0] != 1 or values.shape[2] != len(names) or values.shape[1] == 0:
            raise ValueError(f"{profile.embodiment}: {key}: expected shape (1, T>0, {len(names)}), got {values.shape}.")
        if horizon is not None and values.shape[1] != horizon:
            raise ValueError("Arm and hand action horizons differ.")
        if not np.isfinite(values).all():
            raise ValueError(f"{key}: predicted targets must be finite.")
        horizon = values.shape[1]
        targets[key] = values[0, :chunk_length]
    return targets


def request_local_action(profile: ArmProfile, observation: dict, port: int, timeout_ms: int) -> dict:
    """Make a read-only inference request without starting a GR00T server or opening hardware."""
    import zmq
    from gr00t.policy.server_client import PolicyClient

    client = PolicyClient(host="127.0.0.1", port=port, timeout_ms=timeout_ms, strict=False)
    try:
        # The unpatched pinned client accepts timeout_ms but does not apply it.
        client.socket.setsockopt(zmq.LINGER, 0)
        client.socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
        client.socket.setsockopt(zmq.SNDTIMEO, timeout_ms)
        actual = client.get_modality_config()
        expected = {
            "video": list(VIDEO_KEYS),
            "state": list(profile.joint_groups),
            "action": list(profile.joint_groups),
            "language": [LANGUAGE_KEY],
        }
        for group, keys in expected.items():
            reported = list(actual[group].modality_keys) if group in actual else []
            matches = sorted(reported) == sorted(keys) if group == "video" else reported == keys
            if not matches:
                raise ValueError(f"Server modality {group}: expected {keys}, got {reported}.")
        action, _ = client.get_action(observation)
        return action
    except zmq.ZMQError as error:
        raise ValueError(f"GR00T request to 127.0.0.1:{port} failed: {error}") from error
    finally:
        client.socket.close(linger=0)
