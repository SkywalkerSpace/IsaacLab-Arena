# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Convert OpenXR wrist poses and finger bends into the Sharpa teleop action layout."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from isaaclab_arena.utils.sharpa_schema import SHARPA_LAYOUT, WRIST_VALID

if TYPE_CHECKING:
    from isaacteleop.retargeting_engine.interface import OutputCombiner

# OpenXR XR_EXT_hand_tracking order: PALM, WRIST, thumb (4), then four fingers (5 each).
WRIST = 1


def encode_hand(positions: np.ndarray, orientations: np.ndarray, valid: np.ndarray, side: str) -> np.ndarray:
    """Pack the world wrist pose and 22 Sharpa finger angles, with separate validity flags."""
    action = np.zeros(SHARPA_LAYOUT.xr_hand_dim, dtype=np.float32)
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

    if not valid[2:].all() or not np.isfinite(positions[2:]).all():
        return action
    targets = _panda_finger_targets(positions, side)
    if targets is not None:
        action[SHARPA_LAYOUT.finger_bends] = [targets[suffix] for suffix in SHARPA_LAYOUT.hand_joint_suffixes]
        action[SHARPA_LAYOUT.finger_valid] = 1.0
    return action


def _orthogonal_component(vector_W: np.ndarray, axis_W: np.ndarray) -> np.ndarray:
    return vector_W - np.dot(vector_W, axis_W) * axis_W


def _finger_bends(bones_W: np.ndarray, flex_W: np.ndarray, handedness: float) -> list[tuple[float, float]] | None:
    """Estimate signed flexion and abduction in each parent bone's transported frame."""
    angles = []
    for parent_W, child_W in zip(bones_W[:-1], bones_W[1:], strict=True):
        flex_W = _orthogonal_component(flex_W, parent_W)
        flex_length = np.linalg.norm(flex_W)
        if flex_length < 1e-3:
            return None
        flex_W /= flex_length
        abduct_W = handedness * np.cross(parent_W, flex_W)
        along = np.dot(child_W, parent_W)
        flex = np.dot(child_W, flex_W)
        flex_projection = np.hypot(along, flex)
        if flex_projection < 1e-3:  # Near 90° abduction, flexion is not observable.
            return None
        fe = np.arctan2(flex, along)
        aa = np.arctan2(np.dot(child_W, abduct_W), flex_projection)
        angles.append((float(fe), float(aa)))
        # Flexion first, then abduction about the transported flexion tangent.
        flex_W = (along * flex_W - flex * parent_W) / flex_projection
    return angles


def _panda_finger_targets(positions_W: np.ndarray, side: str) -> dict[str, float] | None:
    """Estimate Panda Sharpa joint angles from positions, without observing bone twist."""
    thumb_bones_W = np.diff(positions_W[2:6], axis=0)
    finger_bones_W = np.diff(positions_W[6:].reshape(4, 5, 3), axis=1)
    thumb_lengths = np.linalg.norm(thumb_bones_W, axis=-1, keepdims=True)
    finger_lengths = np.linalg.norm(finger_bones_W, axis=-1, keepdims=True)
    if (thumb_lengths < 1e-3).any() or (thumb_lengths > 0.20).any():
        return None
    if (finger_lengths < 1e-3).any() or (finger_lengths > 0.20).any():
        return None
    thumb_bones_W = thumb_bones_W / thumb_lengths
    finger_bones_W = finger_bones_W / finger_lengths

    # Use the index/middle/ring metacarpal bases, not PALM orientation or the moving pinky.
    palm_bases_W = positions_W[[6, 11, 16]]
    forward_W = palm_bases_W.mean(axis=0) - positions_W[WRIST]
    forward_length = np.linalg.norm(forward_W)
    if not 1e-3 <= forward_length <= 0.20:
        return None
    forward_W /= forward_length
    thumbward_W = _orthogonal_component(palm_bases_W[0] - palm_bases_W[2], forward_W)
    palm_width = np.linalg.norm(thumbward_W)
    if not 1e-3 <= palm_width <= 0.20:
        return None
    thumbward_W /= palm_width
    handedness = -1.0 if side == "right" else 1.0
    palmar_W = handedness * np.cross(forward_W, thumbward_W)

    thumb_base_W = thumb_bones_W[0]
    lateral = np.dot(thumb_base_W, thumbward_W)
    inward = np.dot(thumb_base_W, palmar_W)
    sweep_length = np.hypot(lateral, inward)
    if sweep_length < 1e-3:
        return None
    thumb_cmc_fe = np.arctan2(inward, lateral)
    thumb_cmc_aa = np.arctan2(np.dot(thumb_base_W, forward_W), sweep_length)
    sweep_W = (lateral * palmar_W - inward * thumbward_W) / sweep_length
    tilt_W = handedness * np.cross(thumb_base_W, sweep_W)
    # The USD's neutral thumb flexion moves inward and toward the fingertips. Approximate
    # its oblique MCP/IP plane with those transported CMC tangents; the XR controller
    # establishes the relative zero from the user's first valid pose.
    thumb_flex_W = 0.5 * sweep_W + (np.sqrt(3.0) / 2.0) * tilt_W
    thumb_angles = _finger_bends(thumb_bones_W, thumb_flex_W, handedness)
    if thumb_angles is None:
        return None
    targets = {
        "1_thumb_CMC_FE": float(thumb_cmc_fe),
        "thumb_CMC_AA": float(thumb_cmc_aa),
        "thumb_MCP_FE": thumb_angles[0][0],
        "thumb_MCP_AA": thumb_angles[0][1],
        "thumb_IP": thumb_angles[1][0],
    }

    # In both USDs the pinky CMC axis runs along the hand. Estimate its roll from the
    # transverse ring-to-pinky knuckle span, then carry it into the pinky MCP frame.
    pinky_span_W = positions_W[22] - positions_W[17]
    outboard = np.dot(pinky_span_W, -thumbward_W)
    cup = np.dot(pinky_span_W, palmar_W)
    if not (outboard > 1e-3 and np.linalg.norm(pinky_span_W) <= 0.20):
        return None
    pinky_cmc = np.arctan2(cup, outboard)
    targets["5_pinky_CMC"] = float(pinky_cmc)
    pinky_palmar_W = np.cos(pinky_cmc) * palmar_W + np.sin(pinky_cmc) * thumbward_W

    finger_names = ("index", "middle", "ring", "pinky")
    mcp_fe_names = ("2_index_MCP_FE", "3_middle_MCP_FE", "4_ring_MCP_FE", "pinky_MCP_FE")
    for name, mcp_fe_name, bones_W in zip(finger_names, mcp_fe_names, finger_bones_W, strict=True):
        angles = _finger_bends(bones_W, pinky_palmar_W if name == "pinky" else palmar_W, handedness)
        if angles is None:
            return None
        # In both USDs positive non-thumb MCP_AA moves away from the thumb at neutral.
        targets[mcp_fe_name], targets[f"{name}_MCP_AA"] = angles[0]
        targets[f"{name}_PIP"] = angles[1][0]
        targets[f"{name}_DIP"] = angles[2][0]
    return targets


def _encode_hands(
    sides: tuple[str, ...], tracked: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]
) -> np.ndarray:
    """Pack hands in requested order, retaining invalid slots for missing hands."""
    hand_dim = SHARPA_LAYOUT.xr_hand_dim
    action = np.zeros(len(sides) * hand_dim, dtype=np.float32)
    for i, side in enumerate(sides):
        if side in tracked:
            positions, orientations, valid = tracked[side]
            action[i * hand_dim : (i + 1) * hand_dim] = encode_hand(positions, orientations, valid, side)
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

    action_dim = len(sides) * SHARPA_LAYOUT.xr_hand_dim

    class PackSharpaHands(BaseRetargeter):
        def __init__(self):
            super().__init__(name="pack_sharpa_hands")
            self._last_time_ns: int | None = None
            self._was_paused = True

        def input_spec(self) -> RetargeterIOType:
            return {side: OptionalType(HandInput()) for side in sides}

        def output_spec(self) -> RetargeterIOType:
            field = NDArrayType("action_flat", shape=(action_dim,), dtype=DLDataType.FLOAT, dtype_bits=32)
            return {"action": TensorGroupType("action", [field])}

        def _compute_fn(self, inputs: RetargeterIO, outputs: RetargeterIO, context: ComputeContext) -> None:
            tracked = {}
            now = context.graph_time.real_time_ns
            paused = context.execution_events.execution_state in (ExecutionState.PAUSED, ExecutionState.STOPPED)
            fresh = self._last_time_ns is not None and 0 <= now - self._last_time_ns <= 250_000_000
            rebase = paused or self._was_paused or not fresh or context.execution_events.reset
            self._last_time_ns = now
            self._was_paused = paused
            # An explicit invalid packet on resume lets the action manager rebase even if the
            # runner did not step the simulation while paused or disconnected.
            if not rebase:
                for side in sides:
                    hand = inputs[side]
                    if not hand.is_none:
                        tracked[side] = (
                            hand[HandInputIndex.JOINT_POSITIONS],
                            hand[HandInputIndex.JOINT_ORIENTATIONS],
                            hand[HandInputIndex.JOINT_VALID],
                        )
            outputs["action"][0] = _encode_hands(sides, tracked)

    hands = HandsSource(name="hands")
    anchor = ValueInput("world_T_anchor", TransformMatrix())
    hands_in_world = hands.transformed(anchor.output(ValueInput.VALUE))
    hand_outputs = {"left": hands.LEFT, "right": hands.RIGHT}
    packed = PackSharpaHands().connect({side: hands_in_world.output(hand_outputs[side]) for side in sides})
    return OutputCombiner({"action": packed.output("action")})
