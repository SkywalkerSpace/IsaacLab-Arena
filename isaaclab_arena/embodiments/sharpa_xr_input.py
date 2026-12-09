# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Convert OpenXR wrist poses and finger bends into the Sharpa teleop action layout."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from isaaclab_arena.utils.sharpa_schema import FINGER_BENDS, FINGERS_VALID, HAND_ACTION_DIM, WRIST_VALID

if TYPE_CHECKING:
    from isaacteleop.retargeting_engine.interface import OutputCombiner

# OpenXR XR_EXT_hand_tracking order: PALM, WRIST, thumb (4), then four fingers (5 each).
WRIST = 1


def _angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Measure the unsigned bend between consecutive bone vectors, in radians."""
    return np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1))


def encode_hand(positions: np.ndarray, orientations: np.ndarray, valid: np.ndarray, side: str) -> np.ndarray:
    """Pack one OpenXR hand in simulation world coordinates, with independent validity flags."""
    action = np.zeros(HAND_ACTION_DIM, dtype=np.float32)
    positions = np.asarray(positions)
    orientations = np.asarray(orientations)
    valid = np.asarray(valid, dtype=bool)
    if positions.shape != (26, 3) or orientations.shape != (26, 4) or valid.shape != (26,):
        return action
    wrist = positions[WRIST]
    wrist_quat = orientations[WRIST]
    quat_norm = np.linalg.norm(wrist_quat)
    if not (valid[WRIST] and np.isfinite(wrist).all() and np.isfinite(quat_norm) and 0.5 < quat_norm < 1.5):
        return action
    action[:3] = wrist
    action[3:7] = wrist_quat / quat_norm
    action[WRIST_VALID] = 1.0

    # Ignore PALM, which some runtimes leave invalid; derive the palm direction from wrist to middle MCP.
    if not valid[2:].all() or not np.isfinite(positions[2:]).all():
        return action
    thumb_bones = np.diff(positions[2:6], axis=0)
    finger_bones = np.diff(positions[6:].reshape(4, 5, 3), axis=1)
    palm_forward = positions[12] - wrist  # MIDDLE_PROXIMAL
    lengths = np.concatenate(
        (
            np.linalg.norm(thumb_bones, axis=-1),
            np.linalg.norm(finger_bones, axis=-1).ravel(),
            np.array([np.linalg.norm(palm_forward)]),
        )
    )
    if np.any(lengths < 1e-3) or np.any(lengths > 0.20):
        return action
    # Use a palm frame so wrist motion doesn't look like thumb motion. The index-to-pinky
    # span gives a lateral axis; reverse it to point toward the thumb on either hand.
    forward = palm_forward / np.linalg.norm(palm_forward)
    thumbward = positions[7] - positions[22]  # INDEX_PROXIMAL - LITTLE_PROXIMAL
    thumbward = thumbward - np.dot(thumbward, forward) * forward
    width = np.linalg.norm(thumbward)
    if width < 1e-3:
        return action
    thumbward /= width
    palmar = np.cross(forward, thumbward)
    if side == "right":
        palmar = -palmar

    thumb_base = thumb_bones[0]
    lateral = np.dot(thumb_base, thumbward)
    inward = np.dot(thumb_base, palmar)
    bends = action[FINGER_BENDS]
    # The Sharpa CMC_FE sweeps toward the palm side; CMC_AA tilts toward the fingertips.
    bends[0] = np.arctan2(inward, lateral)
    bends[1:3] = _angle(thumb_bones[:-1], thumb_bones[1:])
    bends[3:-1] = _angle(finger_bones[:, :-1], finger_bones[:, 1:]).ravel()
    bends[-1] = np.arctan2(np.dot(thumb_base, forward), np.hypot(inward, lateral))
    action[FINGERS_VALID] = 1.0
    return action


def build_sharpa_openxr_pipeline(sides: tuple[str, ...] = ("left", "right")) -> OutputCombiner:
    """Build the hand-tracking graph with one action packet per requested side, in order."""
    from isaacteleop.retargeting_engine.deviceio_source_nodes import HandsSource
    from isaacteleop.retargeting_engine.interface import (
        BaseRetargeter,
        ComputeContext,
        ExecutionState,
        OptionalType,
        OutputCombiner,
        RetargeterIO,
        RetargeterIOType,
        TensorGroupType,
        ValueInput,
    )
    from isaacteleop.retargeting_engine.tensor_types import (
        DLDataType,
        HandInput,
        HandInputIndex,
        NDArrayType,
        TransformMatrix,
    )

    action_dim = len(sides) * HAND_ACTION_DIM

    class PackSharpaHands(BaseRetargeter):
        def __init__(self):
            super().__init__(name="pack_sharpa_iiwa14_hands")
            self._last_time_ns: int | None = None
            self._was_paused = True

        def input_spec(self) -> RetargeterIOType:
            return {side: OptionalType(HandInput()) for side in sides}

        def output_spec(self) -> RetargeterIOType:
            field = NDArrayType("action_flat", shape=(action_dim,), dtype=DLDataType.FLOAT, dtype_bits=32)
            return {"action": TensorGroupType("action", [field])}

        def _compute_fn(self, inputs: RetargeterIO, outputs: RetargeterIO, context: ComputeContext) -> None:
            action = np.zeros(action_dim, dtype=np.float32)
            now = context.graph_time.real_time_ns
            paused = context.execution_events.execution_state in (ExecutionState.PAUSED, ExecutionState.STOPPED)
            fresh = self._last_time_ns is not None and 0 <= now - self._last_time_ns <= 250_000_000
            rebase = paused or self._was_paused or not fresh or context.execution_events.reset
            self._last_time_ns = now
            self._was_paused = paused
            # An explicit invalid packet on resume lets the action manager rebase even if the
            # runner did not step the simulation while paused or disconnected.
            if not rebase:
                for i, side in enumerate(sides):
                    hand = inputs[side]
                    if not hand.is_none:
                        action[i * HAND_ACTION_DIM : (i + 1) * HAND_ACTION_DIM] = encode_hand(
                            hand[HandInputIndex.JOINT_POSITIONS],
                            hand[HandInputIndex.JOINT_ORIENTATIONS],
                            hand[HandInputIndex.JOINT_VALID],
                            side,
                        )
            outputs["action"][0] = action

    hands = HandsSource(name="hands")
    anchor = ValueInput("world_T_anchor", TransformMatrix())
    hands_in_world = hands.transformed(anchor.output(ValueInput.VALUE))
    hand_outputs = {"left": hands.LEFT, "right": hands.RIGHT}
    packed = PackSharpaHands().connect({side: hands_in_world.output(hand_outputs[side]) for side in sides})
    return OutputCombiner({"action": packed.output("action")})
