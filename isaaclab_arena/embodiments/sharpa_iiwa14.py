# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from pathlib import Path

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
import torch
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs.mdp.actions import JointPositionAction
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.sim.utils import clone
from isaaclab.utils import configclass
from isaaclab_physx.sim.schemas import PhysxArticulationCfg

from isaaclab_arena.assets.register import register_asset
from isaaclab_arena.embodiments.common.arm_mode import ArmMode
from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
from isaaclab_arena.utils.physics_backend import PhysicsBackend
from isaaclab_arena.utils.sharpa_iiwa14_schema import ARM_JOINT_NAMES, PANDA_ARM_JOINT_NAMES, TRACKED_FINGER_JOINT_SUFFIXES

_ASSET_DIR = Path(__file__).resolve().parents[2] / "assets" / "usd"
_USD_NAMES = {
    "left": "iiwa14_left_sharpa_adjusted_restricted.usd",
    "right": "iiwa14_right_sharpa_mirror_restricted.usd",
}
STAND_HEIGHT = 1.00
_ARM_SCALE = 1.0
_ARM_STIFFNESS = 800.0
_ARM_DAMPING = 55.0
# Set the mounts back from the table so J4 can retract farther before reaching its limit.
_STAND_Y = -0.37
_MOUNT_X = {"left": -0.25, "right": 0.25}
_ARM_JOINTS = ARM_JOINT_NAMES
_BASE_YAW_DEG = {"left": 115.0, "right": -115.0}
# Keep the palms at (±0.25, 0.21, 1.20) m, facing each other with thumbs up.
# The elbows stay outboard, with 26 degrees of J4 travel toward full flexion from home.
_ARM_HOME_DEG = {
    "left": (0.2, 63.0, -35.9, -93.9, 7.0, -58.3, 13.1),
    "right": (-0.2, -63.0, 35.9, 93.9, -7.0, 58.3, -43.1),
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


def _ensure_panda_arm_drives(arm) -> None:
    """Author angular drives on imported Panda axes before PhysX builds its articulation."""
    from pxr import Usd, UsdPhysics

    for prim in Usd.PrimRange(arm):
        if prim.GetName() not in PANDA_ARM_JOINT_NAMES or not prim.IsA(UsdPhysics.RevoluteJoint):
            continue
        if prim.HasAPI(UsdPhysics.DriveAPI, "angular"):
            continue
        # The imported arm joints lack DriveAPI, unlike the Sharpa finger joints.
        # Author nonzero gains in USD's per-degree units; Arena configures the
        # final gains and limits through the implicit actuator at runtime.
        drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(math.radians(_ARM_STIFFNESS))
        drive.CreateDampingAttr(math.radians(_ARM_DAMPING))


@clone
def _spawn_arm(prim_path: str, cfg: sim_utils.UsdFileCfg, translation=None, orientation=None, **kwargs):
    """Configure the arm drives and hand material before cloning the articulation."""
    from pxr import Usd, UsdPhysics

    arm = sim_utils.spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    _ensure_panda_arm_drives(arm)
    palm = next(
        (
            prim
            for prim in Usd.PrimRange(arm)
            if prim.GetName().endswith("_hand_C_MC") and prim.HasAPI(UsdPhysics.RigidBodyAPI)
        ),
        None,
    )
    assert palm is not None, f"Missing Sharpa palm rigid body under {prim_path}"
    stage = arm.GetStage()
    material_path = f"{prim_path}/HandGripMaterial"
    material = sim_utils.RigidBodyMaterialCfg(
        static_friction=2.0,
        dynamic_friction=1.6,
        restitution=0.0,
        friction_combine_mode="max",
    )
    sim_utils.spawn_rigid_body_material(material_path, material)
    # IIWA fingers are nested under the palm; Panda fingers are palm siblings.
    side = palm.GetName().removesuffix("_hand_C_MC")
    for link in palm.GetParent().GetChildren():
        if link.GetName().startswith(f"{side}_") and link.HasAPI(UsdPhysics.RigidBodyAPI):
            # The collision meshes can be instance proxies; only edit hand subtrees.
            sim_utils.make_uninstanceable(link.GetPath(), stage=stage)
            sim_utils.bind_physics_material(link.GetPath(), material_path, stage=stage)
    return arm


def _make_arm(
    side: str,
    *,
    usd_path: Path | None = None,
    arm_joints: tuple[str, ...] = _ARM_JOINTS,
    home_deg: tuple[float, ...] | None = None,
    base_yaw_deg: float | None = None,
    stand_y: float = _STAND_Y,
    effort_limits: dict[str, float] | None = None,
    velocity_limits: float | dict[str, float] = 10.0,
) -> ArticulationCfg:
    arm_home = dict(zip(arm_joints, map(math.radians, _ARM_HOME_DEG[side] if home_deg is None else home_deg)))
    half_yaw = math.radians(_BASE_YAW_DEG[side] if base_yaw_deg is None else base_yaw_deg) / 2
    return ArticulationCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{side.title()}Arm",
        spawn=sim_utils.UsdFileCfg(
            func=_spawn_arm,
            usd_path=str(_ASSET_DIR / _USD_NAMES[side] if usd_path is None else usd_path),
            scale=(_ARM_SCALE,) * 3,
            fix_root_link=True,
            articulation_props=[PhysxArticulationCfg(enabled_self_collisions=False)],
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(_MOUNT_X[side], stand_y, STAND_HEIGHT),
            rot=(0.0, 0.0, math.sin(half_yaw), math.cos(half_yaw)),  # XYZW
            joint_pos=arm_home | dict.fromkeys(_hand_joints(side), 0.0),
            joint_vel={".*": 0.0},
        ),
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=list(arm_joints),
                stiffness=_ARM_STIFFNESS,
                damping=_ARM_DAMPING,
                # Give the load-bearing IIWA axes more drive headroom without making the wrist stiffer.
                effort_limit_sim=(
                    {"iiwa14_joint_[1-3]": 60.0, "iiwa14_joint_4": 45.0, "iiwa14_joint_[5-7]": 35.0}
                    if effort_limits is None
                    else effort_limits
                ),
                velocity_limit_sim=velocity_limits,
            ),
            "hand": ImplicitActuatorCfg(
                joint_names_expr=_hand_joints(side),
                stiffness=14.0,
                damping=0.45,
                effort_limit_sim=20.0,
                velocity_limit_sim=12.0,
            ),
        },
    )


class SharpaJointPositionAction(JointPositionAction):
    """Apply the recorded joint targets with the same arm gravity feedforward as pose control."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        # Joint actions list the seven arm joints before the tracked fingers.
        self._arm_ids = self._joint_ids[: len(_ARM_JOINTS)]
        self._arm_columns = torch.tensor(self._arm_ids, dtype=torch.long, device=self.device)
        self._gravity = self.processed_actions.new_zeros((self.num_envs, len(self._arm_ids)))
        arm_limits = self._asset.data.soft_joint_pos_limits.torch[:, self._arm_ids]
        finger_ids = self._joint_ids[len(self._arm_ids) :]
        finger_limits = self._asset.data.joint_pos_limits.torch[:, finger_ids]
        self._target_limits = torch.cat((arm_limits, finger_limits), dim=1)

    def process_actions(self, actions: torch.Tensor) -> None:
        super().process_actions(actions)
        self.processed_actions.clamp_(self._target_limits[..., 0], self._target_limits[..., 1])
        gravity = self._asset.data.gravity_compensation_forces.torch
        torch.index_select(gravity, -1, self._arm_columns, out=self._gravity)
        self._gravity.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)

    def apply_actions(self) -> None:
        super().apply_actions()
        self._asset.set_joint_effort_target_index(target=self._gravity, joint_ids=self._arm_ids)


@configclass
class SharpaJointPositionActionCfg(mdp.JointPositionActionCfg):
    class_type: type = SharpaJointPositionAction


def _tracked_finger_joints(side: str) -> list[str]:
    return [f"{side}_{suffix}" for suffix in TRACKED_FINGER_JOINT_SUFFIXES]


def _joint_action(side: str, arm_joints: tuple[str, ...] = _ARM_JOINTS) -> SharpaJointPositionActionCfg:
    return SharpaJointPositionActionCfg(
        asset_name=f"{side}_arm",
        joint_names=[*arm_joints, *_tracked_finger_joints(side)],
        preserve_order=True,
        scale=1.0,
        use_default_offset=False,
    )


def _joint_observation(side: str, joint_names: list[str]) -> ObservationTermCfg:
    return ObservationTermCfg(
        func=mdp.joint_pos,
        params={"asset_cfg": SceneEntityCfg(f"{side}_arm", joint_names=joint_names, preserve_order=True)},
    )


def _make_stand(stand_y: float) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/SharpaStand",
        spawn=sim_utils.CuboidCfg(
            size=(0.90, 0.30, STAND_HEIGHT),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.22, 0.25, 0.30)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, stand_y, STAND_HEIGHT / 2)),
    )


@configclass
class SharpaIiwa14SceneCfg:
    left_arm = _make_arm("left")
    right_arm = _make_arm("right")
    stand = _make_stand(_STAND_Y)


@configclass
class SharpaIiwa14JointActionsCfg:
    left_joint_pos = _joint_action("left")
    right_joint_pos = _joint_action("right")


@configclass
class SharpaIiwa14PolicyCfg(ObservationGroupCfg):
    left_arm_joints = _joint_observation("left", list(_ARM_JOINTS))
    left_hand_joints = _joint_observation("left", _tracked_finger_joints("left"))
    right_arm_joints = _joint_observation("right", list(_ARM_JOINTS))
    right_hand_joints = _joint_observation("right", _tracked_finger_joints("right"))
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
    arm_joint_names = _ARM_JOINTS
    scene_cfg_type = SharpaIiwa14SceneCfg
    stand_y = _STAND_Y

    def __init__(self, enable_cameras: bool = False, enable_openxr: bool = False, enable_pose_control: bool = False):
        super().__init__(enable_cameras=enable_cameras)
        self.scene_config = self.scene_cfg_type()
        self.action_config = SharpaIiwa14JointActionsCfg(
            left_joint_pos=_joint_action("left", self.arm_joint_names),
            right_joint_pos=_joint_action("right", self.arm_joint_names),
        )
        self.observation_config = SharpaIiwa14ObservationsCfg(
            policy=SharpaIiwa14PolicyCfg(
                left_arm_joints=_joint_observation("left", list(self.arm_joint_names)),
                right_arm_joints=_joint_observation("right", list(self.arm_joint_names)),
            ),
        )
        self.enable_openxr = enable_openxr
        self.enable_pose_control = enable_pose_control or enable_openxr
        if self.enable_pose_control:
            self._configure_pose_control()
        if enable_openxr:
            from isaaclab_teleop import XrCfg

            # Place the XR user's initial position at the shared stand, facing the table along +Y.
            self.xr = XrCfg(anchor_pos=(0.0, self.stand_y, 0.0))

    def _configure_pose_control(self) -> None:
        from isaaclab_arena.embodiments.sharpa_iiwa14_mimic import SharpaIiwa14MimicEnv
        from isaaclab_arena.embodiments.sharpa_iiwa14_xr_action import SharpaIiwa14XrActionCfg

        def action(side: str) -> SharpaIiwa14XrActionCfg:
            # Keep the tabletop workspace fixed when moving the arm mounts.
            workspace_x = -0.25 if side == "left" else 0.25
            return SharpaIiwa14XrActionCfg(
                asset_name=f"{side}_arm",
                arm_joints=list(self.arm_joint_names),
                finger_joints=_tracked_finger_joints(side),
                palm_body=f"{side}_hand_C_MC",
                # Env-local bounds cover the tray and this arm's pickup slot on the 1 m table.
                workspace_min=(workspace_x - 0.37, 0.08, 1.02),
                workspace_max=(workspace_x + 0.37, 0.58, 1.50),
            )

        @configclass
        class SharpaIiwa14XrActionsCfg:
            left_hand_tracking = action("left")
            right_hand_tracking = action("right")

        self.action_config = SharpaIiwa14XrActionsCfg()
        self.mimic_env = SharpaIiwa14MimicEnv

    def _configure_physics_backend(self, backend: PhysicsBackend) -> None:
        assert backend is PhysicsBackend.PHYSX, "The Sharpa IIWA14 embodiment currently supports PhysX only."
