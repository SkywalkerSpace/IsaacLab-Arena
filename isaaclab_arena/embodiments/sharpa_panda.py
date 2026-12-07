# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.utils import configclass

from isaaclab_arena.assets.register import register_asset
from isaaclab_arena.embodiments.sharpa_iiwa14 import STAND_HEIGHT, SharpaIiwa14, SharpaIiwa14SceneCfg, _make_arm
from isaaclab_arena.utils.sharpa_iiwa14_schema import PANDA_ARM_JOINT_NAMES

_PANDA_USD_DIR = Path(__file__).resolve().parents[2] / "assets" / "usd" / "franka_panda"
# Move the shorter Panda arms closer to the pickup slots without moving the table.
_PANDA_STAND_Y = -0.22
_PANDA_BASE_YAW_DEG = {"left": 155.0, "right": 25.0}
# Palms start above the tabletop, facing inward, with the elbows pointing outboard.
_PANDA_HOME_DEG = {
    "left": (32.9, 80.0, -73.7, -150.2, -145.0, 125.4, 46.4),
    "right": (-32.9, 80.0, 73.7, -150.2, 145.0, 125.3, 103.4),
}


def _make_panda_arm(side: str) -> ArticulationCfg:
    return _make_arm(
        side,
        usd_path=_PANDA_USD_DIR / f"panda_{side}_sharpa_restricted.usd",
        arm_joints=PANDA_ARM_JOINT_NAMES,
        home_deg=_PANDA_HOME_DEG[side],
        base_yaw_deg=_PANDA_BASE_YAW_DEG[side],
        stand_y=_PANDA_STAND_Y,
        effort_limits={"panda_joint[1-4]": 87.0, "panda_joint[5-7]": 12.0},
        velocity_limits={"panda_joint[1-4]": 2.175, "panda_joint[5-7]": 2.61},
    )


@configclass
class SharpaPandaSceneCfg(SharpaIiwa14SceneCfg):
    left_arm = _make_panda_arm("left")
    right_arm = _make_panda_arm("right")
    stand = SharpaIiwa14SceneCfg.stand.replace(
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, _PANDA_STAND_Y, STAND_HEIGHT / 2))
    )


@register_asset
class SharpaPanda(SharpaIiwa14):
    """Two fixed-base Franka Panda arms carrying the native Sharpa hands."""

    name = "sharpa_panda"
    arm_joint_names = PANDA_ARM_JOINT_NAMES
    scene_cfg_type = SharpaPandaSceneCfg
    stand_y = _PANDA_STAND_Y
