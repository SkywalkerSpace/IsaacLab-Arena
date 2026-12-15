# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Can-sorting prop dimensions and poses."""

import math
from pathlib import Path


_ASSET_DIR = Path(__file__).resolve().parents[3] / "assets" / "usd"
BOX_CLOCKWISE_90_ROTATION_XYZW = (0.0, 0.0, -math.sqrt(0.5), math.sqrt(0.5))
BOX_SCALE = (0.5, 0.5, 0.5)
CAN_SCALE = (0.6, 0.6, 1.0)
CAN_HOLDER_PATH = str(_ASSET_DIR / "pouring_cup_holder.usd")
CAN_HOLDER_HEIGHT = 0.05
CAN_HOLDER_CLEARANCE = 0.005
# At the narrowest opening, the circular holder has 24 inner edges with vertices at a 28 mm radius.
CAN_HOLDER_INNER_RADIUS = 0.028 * math.cos(math.pi / 24.0)
CAN_GRASP_MIN_LIFT = CAN_HOLDER_HEIGHT + 0.01
