# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from isaaclab.assets import ArticulationCfg
from isaaclab.utils import configclass

from isaaclab_arena.assets.register import register_asset
from isaaclab_arena.embodiments.sharpa_dual_arm import SharpaDualArm, _make_arm, _make_stand
from isaaclab_arena.utils.sharpa_schema import ARM_JOINT_NAMES

_ASSET_DIR = Path(__file__).resolve().parents[2] / "assets" / "usd"
_USD_NAMES = {
    "left": "iiwa14_left_sharpa_adjusted_restricted.usd",
    "right": "iiwa14_right_sharpa_mirror_restricted.usd",
}
# Set the mounts back from the table so J4 can retract farther before reaching its limit.
_STAND_Y = -0.37
_BASE_YAW_DEG = {"left": 115.0, "right": -115.0}
# Keep the palms at (±0.25, 0.21, 1.20) m, facing each other with thumbs up.
# The elbows stay outboard, with 26 degrees of J4 travel toward full flexion from home.
_ARM_HOME_DEG = {
    "left": (0.2, 63.0, -35.9, -93.9, 7.0, -58.3, 13.1),
    "right": (-0.2, -63.0, 35.9, 93.9, -7.0, 58.3, -43.1),
}


def _make_iiwa_arm(side: str) -> ArticulationCfg:
    return _make_arm(
        side,
        usd_path=_ASSET_DIR / _USD_NAMES[side],
        arm_joints=ARM_JOINT_NAMES,
        home_deg=_ARM_HOME_DEG[side],
        base_yaw_deg=_BASE_YAW_DEG[side],
        stand_y=_STAND_Y,
        # Give the load-bearing axes more drive headroom without making the wrist stiffer.
        effort_limits={"iiwa14_joint_[1-3]": 60.0, "iiwa14_joint_4": 45.0, "iiwa14_joint_[5-7]": 35.0},
        velocity_limits=10.0,
    )


@configclass
class SharpaIiwa14SceneCfg:
    left_arm = _make_iiwa_arm("left")
    right_arm = _make_iiwa_arm("right")
    stand = _make_stand(_STAND_Y)


@register_asset
class SharpaIiwa14(SharpaDualArm):
    """Two independent fixed-base IIWA14 arms, each carrying its native Sharpa hand."""

    name = "sharpa_iiwa14"
    arm_joint_names = ARM_JOINT_NAMES
    scene_cfg_type = SharpaIiwa14SceneCfg
    stand_y = _STAND_Y
