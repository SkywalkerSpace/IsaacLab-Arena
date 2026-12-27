# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""
- **手掌角度**：相对环境坐标系，滚转 / 俯仰 / 偏航为 **`(80.02°, 0.47°, −176.13°)`**。
- **离桌距离**：掌心坐标原点在桌面上方 **21.85 cm**。相对桌面中心的 XYZ 偏移为 **`(+25.07, −34.04, +21.85) cm`**。
前两台相机固定在场景里；腕部相机随手掌移动，代码里保存的是**手掌局部**偏移 `(20, 0, −6) cm` 和局部角度 `(0°, 55°, 180°)`。

相机	相对 reset 掌心的 XYZ 偏移（cm，环境轴）	镜头朝向（相对水平）
robot_pov_cam	(-25.07, -8.96, +43.15)	向下 67°
front_cam	(-25.07, +99.04, +13.15)	向下 15°
right_wrist_cam	(-19.86, -2.92, -1.21)
"""


"""Nominal workcell geometry for single-arm tasks using the right Sharpa hand."""

# E = local environment (+Z up), T = center of the tabletop, P = right_hand_C_MC.
# Distances are in meters. Angles are extrinsic XYZ (roll, pitch, yaw) in degrees.
TABLE_SIZE_XYZ_M = (2.0, 0.8, 1.0)
TABLE_SURFACE_Z_M = TABLE_SIZE_XYZ_M[2]
TABLE_SURFACE_CENTER_XYZ_M = (0.0, 0.55, TABLE_SURFACE_Z_M)
TABLE_CENTER_XYZ_M = (*TABLE_SURFACE_CENTER_XYZ_M[:2], TABLE_SURFACE_Z_M / 2)

# Home palm position relative to the tabletop center, with axes parallel to E.
# Z is the vertical clearance from the tabletop to the palm frame origin, not to the fingers.
# Preserve the original Panda defaults, measured by forward kinematics of the bundled USD.
HOME_PALM_FROM_TABLE_XYZ_M = (0.250696174748, -0.340445866200, 0.218478947519)
HOME_PALM_RPY_DEG = (80.016071908176, 0.474969874456, -176.125521674645)
HOME_PALM_XYZ_M = tuple(
    origin + offset
    for origin, offset in zip(TABLE_SURFACE_CENTER_XYZ_M, HOME_PALM_FROM_TABLE_XYZ_M, strict=True)
)

# Fixed cameras: XYZ offsets from the reset palm origin, expressed along E axes.
# Their RPY is relative to E, using Isaac Lab's world camera convention (+X forward).
ROBOT_POV_FROM_HOME_PALM_XYZ_M = (-0.250696174748, -0.089554133800, 0.431521052481)
ROBOT_POV_RPY_DEG = (0.0, 67.0, 90.0)
FRONT_FROM_HOME_PALM_XYZ_M = (-0.250696174748, 0.990445866200, 0.131521052481)
FRONT_RPY_DEG = (0.0, 15.0, -90.0)

# Moving wrist camera: both offset and orientation are relative to the live palm link P.
# It uses the ROS optical convention (+Z forward, +Y down).
WRIST_FROM_PALM_XYZ_M = (0.20, 0.0, -0.060)
WRIST_RPY_DEG = (0.0, 55.0, 180.0)
