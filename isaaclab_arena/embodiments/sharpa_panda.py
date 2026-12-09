# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import math
from pathlib import Path
from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass

from isaaclab_arena.assets.register import register_asset
from isaaclab_arena.embodiments.common.arm_mode import ArmMode
from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
from isaaclab_arena.embodiments.sharpa_dual_arm import (
    SharpaDualArm,
    _joint_action,
    _joint_observation,
    _make_arm,
    _make_stand,
    _tracked_finger_joints,
)
from isaaclab_arena.utils.cameras import ArenaCameraCfg
from isaaclab_arena.utils.physics_backend import PhysicsBackend
from isaaclab_arena.utils.sharpa_schema import PANDA_ARM_JOINT_NAMES, RIGHT_ARM_CAMERA_VIDEO_KEYS

if TYPE_CHECKING:
    from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import IsaacLabArenaManagerBasedRLEnvCfg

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

    name = "sharpa_panda"
    arm_joint_names = PANDA_ARM_JOINT_NAMES
    scene_cfg_type = SharpaPandaSceneCfg
    stand_y = _PANDA_STAND_Y


@configclass
class SharpaPandaRightArmSceneCfg:
    right_arm: ArticulationCfg = _make_panda_arm("right")
    stand: AssetBaseCfg = _make_stand(_PANDA_STAND_Y)


@configclass
class SharpaPandaRightArmPolicyCfg(ObservationGroupCfg):
    right_arm_joints = _joint_observation("right", list(PANDA_ARM_JOINT_NAMES))
    right_hand_joints = _joint_observation("right", _tracked_finger_joints("right"))
    right_palm_pose: ObservationTermCfg | None = None
    concatenate_terms = False
    enable_corruption = False


@configclass
class SharpaPandaRightArmObservationsCfg:
    policy: SharpaPandaRightArmPolicyCfg = SharpaPandaRightArmPolicyCfg()


@configclass
class SharpaPandaRightArmJointActionsCfg:
    right_joint_pos = _joint_action("right", PANDA_ARM_JOINT_NAMES)


_RIGHT_PALM_PATH = "{ENV_REGEX_NS}/RightArm/right_hand_C_MC"
_RIGHT_WRIST_TILT = math.radians(55.0) / 2


@configclass
class SharpaPandaRightArmCameraCfg(ArenaCameraCfg):
    robot_pov_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/RobotPovCam",
        height=512,
        width=512,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=18.15, clipping_range=(0.05, 5.0)),
        offset=CameraCfg.OffsetCfg(
            pos=(0.0, 0.12, 1.65),
            rot=(-0.39027839, 0.39027839, 0.58964632, 0.58964632),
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
            pos=(0.20, 0.0, -0.060),
            rot=(-math.sin(_RIGHT_WRIST_TILT), 0.0, math.cos(_RIGHT_WRIST_TILT), 0.0),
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
            pos=(0.0, 1.20, 1.35),
            rot=(0.0922959556, 0.0922959556, -0.7010573846, 0.7010573846),
            convention="world",
        ),
    )


@register_asset
class SharpaPandaRightArm(EmbodimentBase):
    """One fixed-base Franka Panda carrying a right Sharpa hand."""

    name = "sharpa_panda_right_arm"
    default_arm_mode = ArmMode.SINGLE_ARM

    def __init__(self, enable_cameras: bool = False, enable_openxr: bool = False, enable_pose_control: bool = False):
        super().__init__(enable_cameras=enable_cameras)
        self.scene_config = SharpaPandaRightArmSceneCfg()
        self.camera_config = SharpaPandaRightArmCameraCfg()
        self.action_config = SharpaPandaRightArmJointActionsCfg()
        self.observation_config = SharpaPandaRightArmObservationsCfg()
        self.enable_openxr = enable_openxr
        if enable_pose_control or enable_openxr:
            self._configure_pose_control()
        if enable_openxr:
            from isaaclab_teleop import XrCfg

            self.xr = XrCfg(anchor_pos=(0.0, _PANDA_STAND_Y, 0.0))

    def _configure_pose_control(self) -> None:
        from isaaclab_arena.embodiments.sharpa_mimic import SharpaRightMimicEnv, palm_pose
        from isaaclab_arena.embodiments.sharpa_xr_action import SharpaXrActionCfg

        @configclass
        class SharpaPandaRightArmPoseActionsCfg:
            right_hand_tracking = SharpaXrActionCfg(
                asset_name="right_arm",
                arm_joints=list(PANDA_ARM_JOINT_NAMES),
                finger_joints=_tracked_finger_joints("right"),
                palm_body="right_hand_C_MC",
                workspace_min=(-0.12, 0.08, 1.02),
                workspace_max=(0.62, 0.60, 1.50),
            )

        self.action_config = SharpaPandaRightArmPoseActionsCfg()
        self.observation_config.policy.right_palm_pose = ObservationTermCfg(
            func=palm_pose,
            params={"asset_cfg": SceneEntityCfg("right_arm", body_names=["right_hand_C_MC"])},
        )
        self.mimic_env = SharpaRightMimicEnv

    def _configure_physics_backend(self, backend: PhysicsBackend) -> None:
        assert backend is PhysicsBackend.PHYSX, f"The {self.name} embodiment currently supports PhysX only."


def configure_sharpa_panda_right_arm_env(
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
