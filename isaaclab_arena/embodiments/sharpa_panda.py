# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import json
import math
import os
from dataclasses import MISSING
from pathlib import Path
from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
import numpy as np
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from scipy.spatial.transform import Rotation

from isaaclab_arena.assets.register import register_asset
from isaaclab_arena.embodiments.common.arm_mode import ArmMode
from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
from isaaclab_arena.embodiments.sharpa_dual_arm import (
    SharpaDualArm,
    SharpaJointPositionActionCfg,
    _hand_joints,
    _joint_action,
    _joint_observation,
    _make_arm,
    _make_stand,
)
from isaaclab_arena.utils.cameras import ArenaCameraCfg
from isaaclab_arena.utils.physics_backend import PhysicsBackend
from isaaclab_arena.utils.sharpa_one_arm_geometry import (
    FRONT_FROM_HOME_PALM_XYZ_M,
    FRONT_RPY_DEG,
    HOME_PALM_RPY_DEG,
    HOME_PALM_XYZ_M,
    ROBOT_POV_FROM_HOME_PALM_XYZ_M,
    ROBOT_POV_RPY_DEG,
    TABLE_SURFACE_Z_M,
    WRIST_FROM_PALM_XYZ_M,
    WRIST_RPY_DEG,
)
from isaaclab_arena.utils.sharpa_schema import (
    AUBO_I5_ARM_JOINT_NAMES,
    PANDA_ARM_JOINT_NAMES,
    RIGHT_ARM_CAMERA_VIDEO_KEYS,
)

if TYPE_CHECKING:
    from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import IsaacLabArenaManagerBasedRLEnvCfg

_USD_DIR = Path(__file__).resolve().parents[2] / "assets" / "usd"
_PANDA_USD_DIR = _USD_DIR / "franka_panda"
_AUBO_RIGHT_SHARPA_USD = _USD_DIR / "aubo_i5" / "aubo_i5_right_sharpa.usd"
# Move the shorter Panda arms closer to the pickup slots without moving the table.
_PANDA_STAND_Y = -0.22
_PANDA_BASE_YAW_DEG = {"left": 155.0, "right": 25.0}
# Palms start above the tabletop, facing inward, with the elbows pointing outboard.
_PANDA_HOME_DEG = {
    "left": (32.9, 80.0, -73.7, -150.2, -145.0, 125.4, 46.4),
    "right": (-32.9, 80.0, 73.7, -150.2, 145.0, 125.3, 103.4),
}
# Actuator limits from the six revolute joints in assets/usd/aubo_i5/aubo_i5.urdf (N·m, rad/s).
_AUBO_I5_EFFORT_LIMITS = dict(zip(AUBO_I5_ARM_JOINT_NAMES, (133.0, 133.0, 133.0, 13.5, 13.5, 13.5), strict=True))
_AUBO_I5_VELOCITY_LIMITS = dict(
    zip(AUBO_I5_ARM_JOINT_NAMES, (2.5964, 2.5964, 2.5964, 3.1105, 3.1105, 3.1105), strict=True)
)
# Let the live XR target lead the measured joints without raising the simulated actuator limits.
_AUBO_I5_XR_TARGET_SPEED_RAD_S = 16.0


def _make_panda_arm(side: str) -> ArticulationCfg:
    return _make_arm(
        side,
        usd_path=_PANDA_USD_DIR / f"panda_{side}_sharpa_restricted.usd",
        arm_joints=PANDA_ARM_JOINT_NAMES,
        home_deg=_PANDA_HOME_DEG[side],
        base_yaw_deg=_PANDA_BASE_YAW_DEG[side],
        stand_y=_PANDA_STAND_Y,
        effort_limits={"panda_joint[1-4]": 87.0, "panda_joint[5-7]": 50.0},
        velocity_limits={"panda_joint[1-4]": 2.175, "panda_joint[5-7]": 2.61},
    )


@configclass
class SharpaPandaSceneCfg:
    left_arm: ArticulationCfg = _make_panda_arm("left")
    right_arm: ArticulationCfg = _make_panda_arm("right")
    stand: AssetBaseCfg = _make_stand(_PANDA_STAND_Y)


@register_asset
class SharpaPanda(SharpaDualArm):
    """Two fixed-base Franka Panda arms carrying the native Sharpa hands."""

    registry_name = "sharpa_panda"
    arm_joint_names = PANDA_ARM_JOINT_NAMES
    scene_cfg_type = SharpaPandaSceneCfg
    stand_y = _PANDA_STAND_Y


@configclass
class SharpaRightArmSceneCfg:
    right_arm: ArticulationCfg = MISSING
    stand: AssetBaseCfg = MISSING


@configclass
class SharpaRightArmPolicyCfg(ObservationGroupCfg):
    right_arm_joints: ObservationTermCfg | None = None
    right_hand_joints = _joint_observation("right", _hand_joints("right"))
    right_palm_pose: ObservationTermCfg | None = None
    concatenate_terms = False
    enable_corruption = False


@configclass
class SharpaRightArmObservationsCfg:
    policy: SharpaRightArmPolicyCfg = SharpaRightArmPolicyCfg()


@configclass
class SharpaRightArmJointActionsCfg:
    right_joint_pos: SharpaJointPositionActionCfg = MISSING


_RIGHT_PALM_PATH = "{ENV_REGEX_NS}/RightArm/right_hand_C_MC"


def _home_relative_camera_position(t_P_C_in_E: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(p + offset for p, offset in zip(HOME_PALM_XYZ_M, t_P_C_in_E, strict=True))


def _rpy_deg_to_xyzw(rpy_deg: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(Rotation.from_euler("xyz", rpy_deg, degrees=True).as_quat().tolist())


def _make_robot_pov_camera(offset: CameraCfg.OffsetCfg) -> CameraCfg:
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/RobotPovCam",
        height=512,
        width=512,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=18.15, clipping_range=(0.05, 5.0)),
        offset=offset,
    )


@configclass
class SharpaRightArmCameraCfg(ArenaCameraCfg):
    robot_pov_cam: CameraCfg = _make_robot_pov_camera(
        offset=CameraCfg.OffsetCfg(
            pos=_home_relative_camera_position(ROBOT_POV_FROM_HOME_PALM_XYZ_M),
            rot=_rpy_deg_to_xyzw(ROBOT_POV_RPY_DEG),
            convention="world",
        ),
    )
    right_wrist_cam = CameraCfg(
        prim_path=f"{_RIGHT_PALM_PATH}/RightWristCam",
        height=512,
        width=512,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=18.15, clipping_range=(0.025, 2.0)),
        offset=CameraCfg.OffsetCfg(
            pos=WRIST_FROM_PALM_XYZ_M,
            rot=_rpy_deg_to_xyzw(WRIST_RPY_DEG),
            convention="ros",
        ),
    )
    front_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/FrontCam",
        height=512,
        width=512,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=18.15, clipping_range=(0.05, 5.0)),
        offset=CameraCfg.OffsetCfg(
            pos=_home_relative_camera_position(FRONT_FROM_HOME_PALM_XYZ_M),
            rot=_rpy_deg_to_xyzw(FRONT_RPY_DEG),
            convention="world",
        ),
    )


@configclass
class SharpaAuboI5RightArmCameraCfg(SharpaRightArmCameraCfg):
    # View the shared task area from the side opposite the AUBO mount.
    # In the world convention, +X is forward. Aim at (0.10, 0.40, TABLE_SURFACE_Z_M).
    robot_pov_cam: CameraCfg = _make_robot_pov_camera(
        offset=CameraCfg.OffsetCfg(
            pos=(-0.35, 0.40, TABLE_SURFACE_Z_M + 0.95),
            rot=_rpy_deg_to_xyzw((0.0, math.degrees(math.atan2(0.95, 0.45)), 0.0)),
            convention="world",
        )
    )


class SharpaRightArm(EmbodimentBase):
    """A fixed-base arm with the canonical right Sharpa palm, fingers, and cameras."""

    default_arm_mode = ArmMode.SINGLE_ARM
    camera_cfg_type = SharpaRightArmCameraCfg
    arm_joint_names: tuple[str, ...]
    stand_y = _PANDA_STAND_Y
    workspace_min = (-0.12, 0.08, 1.02)
    workspace_max = (0.62, 0.60, 1.50)
    pose_arm_speed_rad_s: float | None = None
    xr_arm_speed_rad_s: float | None = None

    def __init__(self, enable_cameras: bool = False, enable_openxr: bool = False, enable_pose_control: bool = False):
        super().__init__(enable_cameras=enable_cameras)
        self.scene_config = self._make_scene_cfg()
        self.camera_config = self.camera_cfg_type()
        self.action_config = SharpaRightArmJointActionsCfg(right_joint_pos=_joint_action("right", self.arm_joint_names))
        self.observation_config = SharpaRightArmObservationsCfg()
        self.observation_config.policy.right_arm_joints = _joint_observation("right", list(self.arm_joint_names))
        self.enable_openxr = enable_openxr
        if enable_pose_control or enable_openxr:
            self._configure_pose_control()
        if enable_openxr:
            from isaaclab_teleop import XrCfg

            self.xr = XrCfg(anchor_pos=(0.0, self.stand_y, 0.0))

    def _make_scene_cfg(self) -> SharpaRightArmSceneCfg:
        raise NotImplementedError

    def _configure_pose_control(self) -> None:
        from isaaclab_arena.embodiments.sharpa_mimic import SharpaRightMimicEnv, palm_pose
        from isaaclab_arena.embodiments.sharpa_xr_action import SharpaXrActionCfg

        @configclass
        class SharpaRightArmPoseActionsCfg:
            right_hand_tracking = SharpaXrActionCfg(
                asset_name="right_arm",
                arm_joints=list(self.arm_joint_names),
                finger_joints=_hand_joints("right"),
                palm_body="right_hand_C_MC",
                workspace_min=self.workspace_min,
                workspace_max=self.workspace_max,
            )

        self.action_config = SharpaRightArmPoseActionsCfg()
        arm_speed_rad_s = self.pose_arm_speed_rad_s
        if self.enable_openxr and self.xr_arm_speed_rad_s is not None:
            arm_speed_rad_s = self.xr_arm_speed_rad_s
        if arm_speed_rad_s is not None:
            self.action_config.right_hand_tracking.arm_speed_rad_s = arm_speed_rad_s
        self.observation_config.policy.right_palm_pose = ObservationTermCfg(
            func=palm_pose,
            params={"asset_cfg": SceneEntityCfg("right_arm", body_names=["right_hand_C_MC"])},
        )
        self.mimic_env = SharpaRightMimicEnv

    def _configure_physics_backend(self, backend: PhysicsBackend) -> None:
        assert backend is PhysicsBackend.PHYSX, f"The {self.name} embodiment currently supports PhysX only."


@register_asset
class SharpaPandaRightArm(SharpaRightArm):
    """One fixed-base Franka Panda carrying a right Sharpa hand."""

    registry_name = "sharpa_panda_right_arm"
    arm_joint_names = PANDA_ARM_JOINT_NAMES

    def _make_scene_cfg(self) -> SharpaRightArmSceneCfg:
        right_arm = _make_panda_arm("right")
        _set_right_palm_home(right_arm, self.arm_joint_names)
        return SharpaRightArmSceneCfg(right_arm=right_arm, stand=_make_stand(self.stand_y))


@register_asset
class SharpaAuboI5RightArm(SharpaRightArm):
    """One fixed-base AUBO i5 carrying a right Sharpa hand."""

    registry_name = "sharpa_aubo_i5_right_arm"
    camera_cfg_type = SharpaAuboI5RightArmCameraCfg
    arm_joint_names = AUBO_I5_ARM_JOINT_NAMES
    pose_arm_speed_rad_s = min(_AUBO_I5_VELOCITY_LIMITS.values())
    xr_arm_speed_rad_s = _AUBO_I5_XR_TARGET_SPEED_RAD_S

    def _make_scene_cfg(self) -> SharpaRightArmSceneCfg:
        path = Path(os.environ.get("AUBO_I5_SHARPA_USD", _AUBO_RIGHT_SHARPA_USD)).expanduser()
        if path.suffix.lower() not in {".usd", ".usda", ".usdc"} or not path.is_file():
            raise ValueError(f"Missing preassembled AUBO i5 + right Sharpa USD: {path}")

        calibration_path = os.environ.get("AUBO_I5_SHARPA_CALIBRATION")
        calibration = json.loads(Path(calibration_path).expanduser().read_text()) if calibration_path else {}
        if not isinstance(calibration, dict):
            raise ValueError("AUBO_I5_SHARPA_CALIBRATION must contain a JSON object.")
        # Seed the compact IK branch for the bundled asset. Calibration can select another branch.
        home_deg = _calibration_vector(calibration, "home_deg", (85.0, 0.0, 128.0, -42.0, -74.0, -108.0))
        if any(abs(angle) > 360.0 for angle in home_deg):
            raise ValueError("AUBO home_deg must be within the URDF's [-360, 360] degree limits.")
        mount_xyz = _calibration_vector(calibration, "mount_xyz", (0.25, self.stand_y, 1.0))
        self.workspace_min = _calibration_vector(calibration, "workspace_min", self.workspace_min)
        self.workspace_max = _calibration_vector(calibration, "workspace_max", self.workspace_max)
        if any(lo >= hi for lo, hi in zip(self.workspace_min, self.workspace_max, strict=True)):
            raise ValueError("AUBO workspace_min must be below workspace_max on all axes.")
        yaw_deg = float(calibration.get("base_yaw_deg", 25.0))
        if not math.isfinite(yaw_deg):
            raise ValueError("AUBO base_yaw_deg must be finite.")
        self.stand_y = mount_xyz[1]
        right_arm = _make_arm(
            "right",
            usd_path=path.resolve(),
            arm_joints=self.arm_joint_names,
            home_deg=home_deg,
            base_yaw_deg=yaw_deg,
            stand_y=self.stand_y,
            mount_xyz=mount_xyz,
            effort_limits=_AUBO_I5_EFFORT_LIMITS,
            velocity_limits=_AUBO_I5_VELOCITY_LIMITS,
        )
        if any(
            not lo <= value <= hi
            for lo, value, hi in zip(self.workspace_min, HOME_PALM_XYZ_M, self.workspace_max, strict=True)
        ):
            raise ValueError("The common Sharpa home palm position is outside the AUBO workspace.")
        _set_right_palm_home(right_arm, self.arm_joint_names)
        return SharpaRightArmSceneCfg(right_arm=right_arm, stand=_make_stand(self.stand_y))


def _set_right_palm_home(arm: ArticulationCfg, joint_names: tuple[str, ...]) -> None:
    """Set only the arm joints to reach the shared palm reset pose."""
    from isaaclab_arena.embodiments.sharpa_home_ik import SharpaPalmKinematics

    T_E_P = np.eye(4)
    T_E_P[:3, :3] = Rotation.from_euler("xyz", HOME_PALM_RPY_DEG, degrees=True).as_matrix()
    T_E_P[:3, 3] = HOME_PALM_XYZ_M
    arm_kinematics = SharpaPalmKinematics(arm.spawn.usd_path, joint_names, arm.init_state.pos, arm.init_state.rot)
    seed_joint_pos = [arm.init_state.joint_pos[name] for name in joint_names]
    home = arm_kinematics.solve_home(T_E_P, seed_joint_pos)
    # Ordinary resets read these defaults; reset_to() can still restore a recorded state.
    arm.init_state.joint_pos.update(zip(joint_names, map(float, home), strict=True))


def _calibration_vector(calibration: dict, key: str, default: tuple[float, ...]) -> tuple[float, ...]:
    values = tuple(float(value) for value in calibration.get(key, default))
    if len(values) != len(default) or not all(math.isfinite(value) for value in values):
        raise ValueError(f"AUBO {key} must contain {len(default)} finite values.")
    return values


def configure_sharpa_right_arm_env(
    env_cfg: "IsaacLabArenaManagerBasedRLEnvCfg",
) -> "IsaacLabArenaManagerBasedRLEnvCfg":
    """Set the control rate and record calibrated right-hand commands for pose tasks."""
    from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import (
        IsaacArenaManagerBasedMimicEnvCfg,
        set_control_rate_50hz,
    )

    image_obs_list = [name for name in RIGHT_ARM_CAMERA_VIDEO_KEYS if getattr(env_cfg.scene, name, None) is not None]
    if image_obs_list:
        env_cfg.image_obs_list = image_obs_list
    if hasattr(env_cfg.actions, "right_hand_tracking"):
        from isaaclab_arena.embodiments.sharpa_mimic import SharpaDemoRecorderCfg

        recorder_cfg = SharpaDemoRecorderCfg()
        if not image_obs_list:
            recorder_cfg.record_pre_step_flat_camera_observations = None
        env_cfg.demo_recorder_config = recorder_cfg
        if isinstance(env_cfg, IsaacArenaManagerBasedMimicEnvCfg) and env_cfg.mimic_recorder_config is None:
            env_cfg.mimic_recorder_config = recorder_cfg.copy()
    return set_control_rate_50hz(env_cfg)
