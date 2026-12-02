# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from pathlib import Path

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_physx.sim.schemas import PhysxArticulationCfg

from isaaclab_arena.assets.register import register_asset
from isaaclab_arena.embodiments.common.arm_mode import ArmMode
from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
from isaaclab_arena.utils.physics_backend import PhysicsBackend

_ASSET_DIR = Path(__file__).resolve().parents[2] / "assets" / "usd"
_USD_NAMES = {
    "left": "iiwa14_left_sharpa_adjusted_restricted.usd",
    "right": "iiwa14_right_sharpa_mirror_restricted.usd",
}
STAND_HEIGHT = 1.0
_STAND_Y = -0.23
_MOUNT_X = {"left": -0.29, "right": 0.29}
_ARM_JOINTS = tuple(f"iiwa14_joint_{i}" for i in range(1, 8))
# The two hands have different collision geometry. Fit each home pose to 0.10 m of
# finger mesh clearance above the 1.0 m tray tabletop, keeping both palms at Y=0.48 m.
_ARM_HOME = {
    "left": (0.0, 0.8043, 0.0, -1.5949, 0.0, -0.15, 0.0),
    "right": (0.0, 0.7655, 0.0, -1.6048, 0.0, -0.15, 0.0),
}
_HAND_SUFFIXES = (
    "1_thumb_CMC_FE",
    "thumb_CMC_AA",
    "thumb_MCP_FE",
    "thumb_MCP_AA",
    "thumb_IP",
    "2_index_MCP_FE",
    "index_MCP_AA",
    "index_PIP",
    "index_DIP",
    "3_middle_MCP_FE",
    "middle_MCP_AA",
    "middle_PIP",
    "middle_DIP",
    "4_ring_MCP_FE",
    "ring_MCP_AA",
    "ring_PIP",
    "ring_DIP",
    "5_pinky_CMC",
    "pinky_MCP_FE",
    "pinky_MCP_AA",
    "pinky_PIP",
    "pinky_DIP",
)


def _hand_joints(side: str) -> list[str]:
    return [f"{side}_{suffix}" for suffix in _HAND_SUFFIXES]


def _make_arm(side: str) -> ArticulationCfg:
    return ArticulationCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{side.title()}Arm",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(_ASSET_DIR / _USD_NAMES[side]),
            fix_root_link=True,
            articulation_props=[PhysxArticulationCfg(enabled_self_collisions=False)],
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(_MOUNT_X[side], _STAND_Y, STAND_HEIGHT),
            rot=(0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)),  # XYZW
            joint_pos=dict(zip(_ARM_JOINTS, _ARM_HOME[side])) | dict.fromkeys(_hand_joints(side), 0.0),
            joint_vel={".*": 0.0},
        ),
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=list(_ARM_JOINTS),
                stiffness=600.0,
                damping=50.0,
                effort_limit_sim=300.0,
                velocity_limit_sim=10.0,
            ),
            # Keep the per-joint force limits authored in the USD.
            "hand": ImplicitActuatorCfg(joint_names_expr=_hand_joints(side), stiffness=5.0, damping=0.2),
        },
    )


def _joint_action(side: str) -> mdp.JointPositionActionCfg:
    # Zero commands hold the home pose, including in environment_runner.py.
    return mdp.JointPositionActionCfg(
        asset_name=f"{side}_arm",
        joint_names=[*_ARM_JOINTS, *_hand_joints(side)],
        preserve_order=True,
        use_default_offset=True,
    )


def _joint_observation(side: str) -> ObservationTermCfg:
    return ObservationTermCfg(
        func=mdp.joint_pos,
        params={
            "asset_cfg": SceneEntityCfg(
                f"{side}_arm", joint_names=[*_ARM_JOINTS, *_hand_joints(side)], preserve_order=True
            )
        },
    )


@configclass
class SharpaIiwa14SceneCfg:
    left_arm = _make_arm("left")
    right_arm = _make_arm("right")
    stand = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/SharpaStand",
        spawn=sim_utils.CuboidCfg(
            size=(0.90, 0.30, STAND_HEIGHT),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.22, 0.25, 0.30)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, _STAND_Y, STAND_HEIGHT / 2)),
    )


@configclass
class SharpaIiwa14JointActionsCfg:
    left_joint_pos = _joint_action("left")
    right_joint_pos = _joint_action("right")


@configclass
class SharpaIiwa14PolicyCfg(ObservationGroupCfg):
    left_joint_pos = _joint_observation("left")
    right_joint_pos = _joint_observation("right")
    concatenate_terms = False
    enable_corruption = False


@configclass
class SharpaIiwa14ObservationsCfg:
    policy: SharpaIiwa14PolicyCfg = SharpaIiwa14PolicyCfg()


@register_asset
class SharpaIiwa14(EmbodimentBase):
    """Two independent fixed-base IIWA14 arms, each carrying its native Sharpa hand."""

    name = "sharpa_iiwa14"
    default_arm_mode = ArmMode.DUAL_ARM

    def __init__(self, enable_cameras: bool = False, enable_openxr: bool = False, enable_pose_control: bool = False):
        super().__init__(enable_cameras=enable_cameras)
        self.scene_config = SharpaIiwa14SceneCfg()
        self.action_config = SharpaIiwa14JointActionsCfg()
        self.observation_config = SharpaIiwa14ObservationsCfg()
        self.enable_openxr = enable_openxr
        self.enable_pose_control = enable_pose_control or enable_openxr
        if self.enable_pose_control:
            self._configure_pose_control()
        if enable_openxr:
            from isaaclab_teleop import XrCfg

            # Static world anchor behind the shared stand, facing along the table's +Y axis.
            self.xr = XrCfg(anchor_pos=(0.0, -0.75, 0.0))

    def _configure_pose_control(self) -> None:
        from isaaclab_arena.embodiments.sharpa_iiwa14_mimic import SharpaIiwa14MimicEnv
        from isaaclab_arena.embodiments.sharpa_iiwa14_xr_action import SharpaIiwa14XrActionCfg
        from isaaclab_arena.utils.sharpa_iiwa14_schema import FLEX_JOINT_SUFFIXES

        def action(side: str) -> SharpaIiwa14XrActionCfg:
            return SharpaIiwa14XrActionCfg(
                asset_name=f"{side}_arm",
                arm_joints=list(_ARM_JOINTS),
                finger_joints=[f"{side}_{suffix}" for suffix in FLEX_JOINT_SUFFIXES],
                palm_body=f"{side}_hand_C_MC",
            )

        @configclass
        class SharpaIiwa14XrActionsCfg:
            left_hand_tracking = action("left")
            right_hand_tracking = action("right")

        self.action_config = SharpaIiwa14XrActionsCfg()
        self.mimic_env = SharpaIiwa14MimicEnv

    def _configure_physics_backend(self, backend: PhysicsBackend) -> None:
        assert backend is PhysicsBackend.PHYSX, "The Sharpa IIWA14 embodiment currently supports PhysX only."
