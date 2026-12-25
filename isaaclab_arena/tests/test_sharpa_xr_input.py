# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Synthetic OpenXR coverage for Sharpa finger axes and packet layout."""

import numpy as np
import pytest

from isaaclab_arena.embodiments.sharpa_xr_input import _encode_hands, encode_hand
from isaaclab_arena.utils.sharpa_schema import SHARPA_LAYOUT, WRIST_VALID


def _hand():
    # Synthetic left hand: fingers point along +X, thumb is +Y, flexion goes toward +Z.
    positions = np.zeros((26, 3))
    positions[2:6] = [(0.03, 0.03 + 0.02 * i, 0.0) for i in range(4)]
    for base, y in zip((6, 11, 16, 21), (0.02, 0.0, -0.02, -0.04), strict=True):
        positions[base : base + 5] = [(0.02 + 0.02 * i, y, 0.0) for i in range(5)]
    orientations = np.zeros((26, 4))
    orientations[1] = (0.0, 0.0, 0.0, 1.0)
    valid = np.ones(26, dtype=bool)
    valid[0] = False  # PALM orientation need not be supported by the runtime.
    return positions, orientations, valid


def _angles(packet):
    assert packet.shape == (31,)
    assert packet.dtype == np.float32
    assert packet[WRIST_VALID] == packet[SHARPA_LAYOUT.finger_valid] == 1.0
    return dict(zip(SHARPA_LAYOUT.hand_joint_suffixes, packet[SHARPA_LAYOUT.finger_bends], strict=True))


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("abduction", [-0.12, 0.12])
def test_sharpa_mcp_axes_are_signed_and_separate(side, abduction):
    positions, orientations, valid = _hand()
    flexion = 0.45
    index_segment = np.array([np.cos(flexion) * np.cos(abduction), -np.sin(abduction), 0.0])
    index_segment[2] = np.sin(flexion) * np.cos(abduction)
    for i in range(8, 11):
        positions[i] = positions[i - 1] + 0.02 * index_segment

    thumb_fe = -0.25
    thumb_flex = np.array([np.sqrt(3.0) / 2.0, 0.0, 0.5])
    thumb_parent = np.array([0.0, 1.0, 0.0])
    thumb_abduct = np.cross(thumb_parent, thumb_flex)
    thumb_segment = (
        np.cos(abduction) * (np.cos(thumb_fe) * thumb_parent + np.sin(thumb_fe) * thumb_flex)
        + np.sin(abduction) * thumb_abduct
    )
    positions[4] = positions[3] + 0.02 * thumb_segment
    positions[5] = positions[4] + 0.02 * thumb_segment
    if side == "right":
        positions[:, 1] *= -1.0

    angles = _angles(encode_hand(positions, orientations, valid, side))
    assert angles["2_index_MCP_FE"] == pytest.approx(flexion)
    assert angles["index_MCP_AA"] == pytest.approx(abduction)
    assert angles["thumb_MCP_FE"] == pytest.approx(thumb_fe)
    assert angles["thumb_MCP_AA"] == pytest.approx(abduction)
    for name in ("index_PIP", "index_DIP", "thumb_IP", "1_thumb_CMC_FE", "thumb_CMC_AA", "5_pinky_CMC"):
        assert angles[name] == pytest.approx(0.0)


def test_sharpa_distal_flexion_is_relative_and_invariant_to_world_frame():
    positions, orientations, valid = _hand()
    for i, angle in enumerate((0.40, 1.30, 1.85), start=8):
        positions[i] = positions[i - 1] + 0.02 * np.array([np.cos(angle), 0.0, np.sin(angle)])

    packet = encode_hand(positions, orientations, valid, "left")
    angles = _angles(packet)
    assert angles["2_index_MCP_FE"] == pytest.approx(0.40)
    assert angles["index_PIP"] == pytest.approx(0.90)
    assert angles["index_DIP"] == pytest.approx(0.55)

    rotation = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    positions = positions @ rotation.T + [0.5, -0.3, 1.0]
    transformed = encode_hand(positions, orientations, valid, "left")
    np.testing.assert_allclose(transformed[SHARPA_LAYOUT.finger_bends], packet[SHARPA_LAYOUT.finger_bends], atol=1e-7)


def test_sharpa_pinky_cmc_is_separate_from_mcp_and_palm():
    positions, orientations, valid = _hand()
    cup = 0.3
    positions[21:] += [0.0, 0.02 * (1.0 - np.cos(cup)), 0.02 * np.sin(cup)]
    angles = _angles(encode_hand(positions, orientations, valid, "left"))
    assert angles["5_pinky_CMC"] == pytest.approx(cup)
    for name in ("pinky_MCP_FE", "pinky_MCP_AA", "2_index_MCP_FE", "index_MCP_AA", "1_thumb_CMC_FE"):
        assert angles[name] == pytest.approx(0.0)

    positions[23:] += [0.0, -0.004, 0.0]
    angles = _angles(encode_hand(positions, orientations, valid, "left"))
    assert angles["5_pinky_CMC"] == pytest.approx(cup)
    assert angles["pinky_MCP_AA"] > 0.1


@pytest.mark.parametrize("failure", ["invalid_joint", "nonfinite_joint", "zero_length_bone", "zero_width_palm"])
def test_sharpa_bad_finger_geometry_preserves_wrist(failure):
    positions, orientations, valid = _hand()
    positions[1] = (0.005, 0.001, 0.002)
    orientations[1] *= 1.2
    if failure == "invalid_joint":
        valid[24] = False
    elif failure == "nonfinite_joint":
        positions[10] = np.nan
    elif failure == "zero_length_bone":
        positions[24] = positions[23]
    else:
        positions[6] = positions[16]

    packet = encode_hand(positions, orientations, valid, "left")
    np.testing.assert_allclose(packet[:7], [0.005, 0.001, 0.002, 0.0, 0.0, 0.0, 1.0])
    assert packet[WRIST_VALID] == 1.0
    assert not packet[SHARPA_LAYOUT.finger_bends].any()
    assert packet[SHARPA_LAYOUT.finger_valid] == 0.0


def test_sharpa_single_and_dual_arm_packets():
    left = _hand()
    right = _hand()
    right[0][:, 1] *= -1.0
    right[0][:, 0] += 1.0
    right_packet = _encode_hands(("right",), {"right": right})
    _angles(right_packet)
    assert right_packet[0] == 1.0

    dual_packet = _encode_hands(("left", "right"), {"left": left, "right": right})
    assert dual_packet.shape == (62,)
    _angles(dual_packet[:31])
    assert dual_packet[0] == 0.0
    np.testing.assert_array_equal(dual_packet[31:], right_packet)

    left[2][1] = False
    np.testing.assert_array_equal(_encode_hands(("left", "right"), {"left": left, "right": right})[:31], np.zeros(31))
    np.testing.assert_array_equal(_encode_hands(("left", "right"), {"left": left})[31:], np.zeros(31))
