from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from isaaclab_arena.assets.register import register_environment
from isaaclab_arena.environments.arena_environment_factory import ArenaEnvironmentCfg, ArenaEnvironmentFactory

if TYPE_CHECKING:
    import torch

    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import SceneEntityCfg

    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import IsaacLabArenaManagerBasedRLEnvCfg


_ASSET_DIR = Path(__file__).resolve().parents[1] / "assets" / "usd"
TABLE_SURFACE_HEIGHT = 1.0
ENABLE_FRONT_CAM = True  # Set to False to omit the front camera while keeping the other cameras.
SPAWN_CLEARANCE = 0.000
MUG_POSITION_XY = (-0.10, 0.30)
DRAWER_POSITION_XY = (-0.10, 0.55)
MUG_SCALE = (0.1, 0.1, 0.1)
DRAWER_SCALE = (0.6, 0.6, 0.6)
DRAWER_HANDLE_EXTENSION = 0.02  # Additional handle clearance after scaling [m].
DRAWER_TRAVEL_MARGIN = 0.03  # Keep this much of the drawer inside at full opening [m].
DRAWER_JOINT_NAME = "goal_slidey"
DRAWER_BODY_NAME = "drawer_link_joint_frame_0"
_DRAWER_BODY_REL_PATH = f"Geometry/body_0/object/base/{DRAWER_BODY_NAME}"


@dataclass
class GR1TwoArmDrawerCleanupEnvironmentCfg(ArenaEnvironmentCfg):
    """Configure the GR1T2 two-arm drawer-cleanup environment."""

    embodiment: str = "gr1_pink"
    teleop_device: str | None = None
    episode_length_s: float = 10.0
    finger_effort_limit: float = 10.0
    """Per-finger-joint drive torque limit [N m] for the left hand only; preserve right-hand defaults."""
    randomize_object_poses: bool = True
    """Randomize object positions and rotations within the configured reset ranges."""
    randomization_seed: int | None = 42
    """Layout seed, independent of Arena's seed; defaults to 42. None samples a fresh seed on each launch."""
    drawer_cabinet_path: str = str(_ASSET_DIR / "drawer_cabinet.usd")
    drawer_mug_path: str = str(_ASSET_DIR / "drawer_hollow_mug.usd")
    success_max_xy_distance: float = 0.10
    success_max_height_difference: float = 0.08
    success_max_speed: float = 0.20
    """Componentwise mug velocity limits in m/s (linear) and rad/s (angular)."""
    drawer_open_distance: float = 0.15
    """Minimum opening displacement of the drawer's negative-Y slide joint [m]."""
    drawer_closed_max_distance: float = 0.01
    """Maximum absolute slide-joint displacement for a closed drawer at success [m]."""
    mug_reference_offset: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    """Offset from the mug's bottom reference point in its scaled root frame [m]."""
    drawer_reference_offset: list[float] = field(default_factory=lambda: [0.0, 0.0, -0.08])
    """Placement reference point on the drawer floor in the moving drawer body's frame [m]."""

    def __post_init__(self) -> None:
        assert math.isfinite(self.episode_length_s) and self.episode_length_s > 0, "episode_length_s must be positive"
        assert self.randomization_seed is None or (
            isinstance(self.randomization_seed, int) and 0 <= self.randomization_seed < 2**63
        ), "randomization_seed must be None or an integer in [0, 2**63)"
        if self.embodiment not in ("gr1_pink", "gr1_joint"):
            raise ValueError(
                f"Two-arm drawer cleanup requires a GR1T2 embodiment ('gr1_pink' or 'gr1_joint'); "
                f"got {self.embodiment!r}."
            )
        for name in (
            "finger_effort_limit",
            "success_max_xy_distance",
            "success_max_height_difference",
            "success_max_speed",
            "drawer_open_distance",
            "drawer_closed_max_distance",
        ):
            value = getattr(self, name)
            assert math.isfinite(value) and value > 0, f"{name} must be finite and positive"
        for name in ("mug_reference_offset", "drawer_reference_offset"):
            offset = getattr(self, name)
            assert len(offset) == 3 and all(math.isfinite(value) for value in offset), (
                f"{name} must contain three finite coordinates"
            )


def _spawn_packing_table_without_container(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Spawn the table and deactivate its default container in every cloned environment."""
    import isaaclab.sim as sim_utils
    from pxr import Usd

    table_prim = sim_utils.spawn_from_usd(
        prim_path,
        cfg,
        translation=translation,
        orientation=orientation,
        **kwargs,
    )
    stage = sim_utils.get_current_stage()
    table_paths = sim_utils.find_matching_prim_paths(prim_path)
    found_container = False
    for table_path in table_paths:
        table = stage.GetPrimAtPath(table_path)
        for child in Usd.PrimRange(table):
            if child.GetName().casefold() == "container_h20":
                child.SetActive(False)
                found_container = True
    if not found_container:
        child_paths = []
        for table_path in table_paths:
            for child in Usd.PrimRange(stage.GetPrimAtPath(table_path)):
                child_paths.append(child.GetPath().pathString)
        raise RuntimeError(f"Could not find container_h20 below packing table(s). Descendants: {child_paths}")
    return table_prim


def _object_lifted(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg,
    min_height: float,
) -> torch.Tensor:
    """Use object lift above an environment-local height [m] as a grasp proxy."""
    obj = env.scene[object_cfg.name]
    return obj.data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2] > min_height


def _spawn_drawer_mug(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Preserve explicit mug colliders, with mesh collision fallback for legacy assets."""
    import isaaclab.sim as sim_utils
    from pxr import Usd, UsdGeom, UsdPhysics

    mug_prim = sim_utils.spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    stage = sim_utils.get_current_stage()
    for mug_path in sim_utils.find_matching_prim_paths(prim_path):
        root = stage.GetPrimAtPath(mug_path)
        # The hollow asset separates visual geometry from explicitly authored convex colliders.
        # Adding collision to its visual mesh would fill the cavity and handle hole again.
        if not root.GetChild("Colliders").IsValid():
            for child in Usd.PrimRange(root):
                if child.IsA(UsdGeom.Mesh):
                    UsdPhysics.CollisionAPI.Apply(child).CreateCollisionEnabledAttr(True)
                    mesh_collision = UsdPhysics.MeshCollisionAPI.Apply(child)
                    if not mesh_collision.GetApproximationAttr().HasAuthoredValueOpinion():
                        mesh_collision.CreateApproximationAttr("convexDecomposition")
        # Legacy colliders may be added after spawn_from_usd applies its material.
        if cfg.physics_material is not None:
            material_path = cfg.physics_material_path
            if not material_path.startswith("/"):
                material_path = f"{mug_path}/{material_path}"
            sim_utils.bind_physics_material(mug_path, material_path)
    return mug_prim


def _drawer_max_travel(body_prim) -> tuple[float, float]:
    """Return the maximum opening in drawer-local units and in scaled simulation meters."""
    from pxr import Gf, Usd, UsdGeom

    bottom_prim = body_prim.GetChild("drawer_bottom_collision")
    assert bottom_prim.IsValid(), f"Expected drawer floor geometry below {body_prim.GetPath()}"
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), includedPurposes=[UsdGeom.Tokens.guide])
    bounds = bbox_cache.ComputeRelativeBound(bottom_prim, body_prim).ComputeAlignedRange()
    T_W_D = UsdGeom.XformCache().GetLocalToWorldTransform(body_prim)
    scale_y = T_W_D.TransformDir(Gf.Vec3d(0, 1, 0)).GetLength()
    travel_m = bounds.GetSize()[1] * scale_y - DRAWER_TRAVEL_MARGIN
    assert math.isfinite(travel_m) and travel_m > 0, "Scaled drawer length must exceed the travel margin"
    return travel_m / scale_y, travel_m


def _spawn_drawer_cabinet(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Spawn the cabinet with drawer-length travel limits and extended handle supports."""
    import isaaclab.sim as sim_utils
    from pxr import UsdGeom, UsdPhysics

    drawer_prim = sim_utils.spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    stage = sim_utils.get_current_stage()
    # The supports run along local -Y; convert the desired world-space extension to asset units.
    extension = DRAWER_HANDLE_EXTENSION / cfg.scale[1]
    for drawer_path in sim_utils.find_matching_prim_paths(prim_path):
        body_path = f"{drawer_path}/{_DRAWER_BODY_REL_PATH}"
        body_prim = stage.GetPrimAtPath(body_path)
        joint = UsdPhysics.PrismaticJoint(stage.GetPrimAtPath(f"{drawer_path}/Physics/{DRAWER_JOINT_NAME}"))
        assert joint, f"Expected prismatic drawer joint below {drawer_path}/Physics"
        travel_local, _ = _drawer_max_travel(body_prim)
        joint.CreateLowerLimitAttr(-travel_local)
        joint.CreateUpperLimitAttr(0.0)
        for purpose in ("visual", "collision"):
            for geom_id in (12, 13, 14):
                handle_path = f"{body_path}/geom_{geom_id}_{purpose}"
                handle_prim = stage.GetPrimAtPath(handle_path)
                assert handle_prim.IsValid() and handle_prim.IsA(UsdGeom.Cylinder), (
                    f"Expected a cylindrical drawer handle at {handle_path}"
                )
                cylinder = UsdGeom.Cylinder(handle_prim)
                translate_attr = handle_prim.GetAttribute("xformOp:translate")
                x, y, z = translate_attr.Get()
                if geom_id == 13:
                    # Move the grip without changing its width or thickness.
                    translate_attr.Set((x, y - extension, z))
                else:
                    # Lengthen each support outward while keeping its cabinet-side endpoint fixed.
                    height = cylinder.GetHeightAttr().Get() + extension
                    radius = cylinder.GetRadiusAttr().Get()
                    cylinder.GetHeightAttr().Set(height)
                    cylinder.GetExtentAttr().Set(
                        [(-radius, -radius, -height / 2), (radius, radius, height / 2)]
                    )
                    translate_attr.Set((x, y - extension / 2, z))
    return drawer_prim


def _set_drawer_travel_limits(env: ManagerBasedRLEnv, env_ids: torch.Tensor | None) -> None:
    """Set the simulated slide range while retaining the full-opening margin."""
    import torch

    import isaaclab.sim as sim_utils

    drawer = env.scene["drawer"]
    body_prim = sim_utils.find_first_matching_prim(f"{drawer.cfg.prim_path}/{_DRAWER_BODY_REL_PATH}")
    assert body_prim is not None, "Expected a moving drawer body in the spawned cabinet"
    _, travel_m = _drawer_max_travel(body_prim)
    num_envs = env.num_envs if env_ids is None else len(env_ids)
    limits = torch.tensor([-travel_m, 0.0], dtype=torch.float32, device=env.device).repeat(num_envs, 1, 1)
    # Set the initialized physics joint in simulation units, independent of how USD scaling is imported.
    drawer.write_joint_position_limit_to_sim_index(
        limits=limits, joint_ids=[drawer.joint_names.index(DRAWER_JOINT_NAME)], env_ids=env_ids
    )


def _drawer_opened(
    env: ManagerBasedRLEnv,
    drawer_cfg: SceneEntityCfg,
    min_distance: float,
) -> torch.Tensor:
    """Check opening displacement of the negative-Y drawer slide [m]."""
    drawer = env.scene[drawer_cfg.name]
    joint_id = drawer.joint_names.index(DRAWER_JOINT_NAME)
    return drawer.data.joint_pos.torch[:, joint_id] < -min_distance


def _mug_in_drawer(
    env: ManagerBasedRLEnv,
    mug_cfg: SceneEntityCfg,
    drawer_cfg: SceneEntityCfg,
    drawer_closed_max_distance: float,
    max_xy_distance: float,
    max_height_difference: float,
    max_speed: float,
    mug_reference_offset: tuple[float, float, float],
    drawer_reference_offset: tuple[float, float, float],
) -> torch.Tensor:
    """Check mug placement and velocity limits with the drawer closed within tolerance."""
    import torch

    from isaaclab.utils.math import quat_apply, quat_apply_inverse

    mug = env.scene[mug_cfg.name]
    drawer = env.scene[drawer_cfg.name]
    body_id = drawer.body_names.index(DRAWER_BODY_NAME)
    # W/M/D denote world, mug root, and moving drawer body frames.
    T_W_D = drawer.data.body_link_pose_w.torch[:, body_id]
    mug_offset_M = T_W_D.new_tensor(mug_reference_offset).expand_as(mug.data.root_pos_w.torch)
    mug_point_W = mug.data.root_pos_w.torch + quat_apply(mug.data.root_quat_w.torch, mug_offset_M)
    mug_point_D = quat_apply_inverse(T_W_D[:, 3:7], mug_point_W - T_W_D[:, :3])
    delta_D = mug_point_D - mug_point_D.new_tensor(drawer_reference_offset)
    joint_id = drawer.joint_names.index(DRAWER_JOINT_NAME)
    return (
        (torch.abs(drawer.data.joint_pos.torch[:, joint_id]) <= drawer_closed_max_distance)
        & (torch.linalg.vector_norm(delta_D[:, :2], dim=1) < max_xy_distance)
        & (torch.abs(delta_D[:, 2]) < max_height_difference)
        & torch.all(torch.abs(mug.data.root_vel_w.torch) < max_speed, dim=1)
    )


def _configure_two_arm_drawer_cleanup(
    env_cfg: IsaacLabArenaManagerBasedRLEnvCfg,
) -> IsaacLabArenaManagerBasedRLEnvCfg:
    """Apply 50 Hz control, glove feedback, and camera recording settings."""
    from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import set_control_rate_50hz
    from isaaclab_arena_environments.gr1_pick_place_environment import _configure_gr1_pick_place

    env_cfg = _configure_gr1_pick_place(env_cfg)
    env_cfg = set_control_rate_50hz(env_cfg)
    camera_names = ("robot_pov_cam", "left_wrist_cam", "right_wrist_cam", "front_cam")
    if hasattr(env_cfg.scene, "robot_pov_cam"):
        env_cfg.image_obs_list = [name for name in camera_names if getattr(env_cfg.scene, name, None) is not None]
    return env_cfg


@register_environment
class GR1TwoArmDrawerCleanupEnvironment(ArenaEnvironmentFactory[GR1TwoArmDrawerCleanupEnvironmentCfg]):
    """Place a mug in the drawer using both hands, then close the drawer."""

    name = "gr1_two_arm_drawer_cleanup"
    _legacy_argparse_cfg_type = GR1TwoArmDrawerCleanupEnvironmentCfg

    @staticmethod
    def _add_legacy_cli_only_args(parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--object",
            type=str,
            default=None,
            help=(
                "Accepted for CLI compatibility only; use --drawer_mug_path and --drawer_cabinet_path to select assets."
            ),
        )

    def build(self, cfg: GR1TwoArmDrawerCleanupEnvironmentCfg) -> IsaacLabArenaEnvironment:
        """Build the custom task from stock GR1 configs without importing the custom Lab environment."""
        import isaaclab.envs.mdp as mdp
        import isaaclab.sim as sim_utils
        import isaaclab.utils.math as pose_utils
        from isaaclab.envs.mimic_env_cfg import (
            MimicEnvCfg,
            SubTaskConfig,
            SubTaskConstraintConfig,
            SubTaskConstraintType,
        )
        from isaaclab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
        from isaaclab.scene import InteractiveSceneCfg
        from isaaclab.sensors import CameraCfg
        from isaaclab.utils.configclass import configclass
        from isaaclab_tasks.contrib.pick_place.pickplace_gr1t2_env_cfg import (
            EventCfg,
            PickPlaceGR1T2SceneCfg,
            TerminationsCfg,
        )

        from isaaclab_arena.assets.object import Object
        from isaaclab_arena.assets.object_type import ObjectType
        from isaaclab_arena.embodiments.common.arm_mode import ArmMode
        from isaaclab_arena.embodiments.gr1t2.gr1t2 import GR1T2CameraCfg, GR1T2MimicEnv
        from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
        from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
        from isaaclab_arena.scene.scene import Scene
        from isaaclab_arena.tasks.common.mimic_default_params import MIMIC_DATAGEN_CONFIG_DEFAULTS
        from isaaclab_arena.tasks.goal_pose_task import GoalPoseTask
        from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg
        from isaaclab_arena.utils.configclass import combine_configclass_instances
        from isaaclab_arena.utils.pose import Pose
        from isaaclab_arena.utils.usd.helpers import compute_local_bounding_box_from_usd
        from isaaclab_arena_environments.mdp.gr1_layout import reset_object_pose

        source_scene = PickPlaceGR1T2SceneCfg(num_envs=1, env_spacing=2.5, replicate_physics=True)
        source_events = EventCfg()
        # Use scaled USD extents so each object's bottom starts just above the table.
        positions = {}
        for name, path, scale, xy in (
            ("mug", cfg.drawer_mug_path, MUG_SCALE, MUG_POSITION_XY),
            ("drawer", cfg.drawer_cabinet_path, DRAWER_SCALE, DRAWER_POSITION_XY),
        ):
            bounds = compute_local_bounding_box_from_usd(path, scale)
            positions[name] = (*xy, TABLE_SURFACE_HEIGHT + SPAWN_CLEARANCE - bounds.min_point[0, 2].item())
        mug_bounds = compute_local_bounding_box_from_usd(cfg.drawer_mug_path, MUG_SCALE)
        mug_reference_offset = list(cfg.mug_reference_offset)
        mug_reference_offset[2] += mug_bounds.min_point[0, 2].item()

        @configclass
        class DrawerCleanupSceneCfg(InteractiveSceneCfg):
            left_hand_contact = source_scene.left_hand_contact.replace(filter_prim_paths_expr=["{ENV_REGEX_NS}/Mug"])
            right_hand_contact = source_scene.right_hand_contact.replace(
                filter_prim_paths_expr=[f"{{ENV_REGEX_NS}}/Drawer/{_DRAWER_BODY_REL_PATH}"]
            )

        @configclass
        class DrawerCleanupEventsCfg(EventCfg):
            set_drawer_travel_limits = EventTermCfg(func=_set_drawer_travel_limits, mode="startup")
            reset_object = None
            reset_mug = source_events.reset_object.replace(
                func=reset_object_pose,
                params={
                    "pose_range": (
                        {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "yaw": (-1.57079, 1.57079)}
                        if cfg.randomize_object_poses
                        else {}
                    ),
                    "randomization_seed": cfg.randomization_seed,
                    "asset_cfg": SceneEntityCfg("mug"),
                }
            )
            reset_drawer = source_events.reset_object.replace(
                func=reset_object_pose,
                params={
                    "pose_range": {"x": (-0.05, 0.05), "y": (0.0, 0.05)} if cfg.randomize_object_poses else {},
                    "randomization_seed": cfg.randomization_seed,
                    "asset_cfg": SceneEntityCfg("drawer"),
                }
            )

        @configclass
        class DrawerCleanupPolicyCfg(ObservationGroupCfg):
            mug_pos = ObservationTermCfg(func=mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("mug")})
            mug_rot = ObservationTermCfg(func=mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("mug")})
            drawer_pos = ObservationTermCfg(func=mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("drawer")})
            drawer_rot = ObservationTermCfg(func=mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("drawer")})
            drawer_joint_pos = ObservationTermCfg(
                func=mdp.joint_pos,
                params={"asset_cfg": SceneEntityCfg("drawer", joint_names=[DRAWER_JOINT_NAME])},
            )
            concatenate_terms = False
            enable_corruption = False

        @configclass
        class DrawerCleanupSubtaskTermsCfg(ObservationGroupCfg):
            mug_lifted = ObservationTermCfg(
                func=_object_lifted,
                params={"object_cfg": SceneEntityCfg("mug"), "min_height": positions["mug"][2] + 0.05},
            )
            drawer_opened = ObservationTermCfg(
                func=_drawer_opened,
                params={"drawer_cfg": SceneEntityCfg("drawer"), "min_distance": cfg.drawer_open_distance},
            )
            concatenate_terms = False
            enable_corruption = False

        @configclass
        class DrawerCleanupObservationsCfg:
            subtask_terms: DrawerCleanupSubtaskTermsCfg = DrawerCleanupSubtaskTermsCfg()

        class DrawerCleanupMimicEnv(GR1T2MimicEnv):
            def get_object_poses(self, env_ids=None):
                if env_ids is None:
                    env_ids = slice(None)
                poses = super().get_object_poses(env_ids)
                drawer = self.scene["drawer"]
                body_id = drawer.body_names.index(DRAWER_BODY_NAME)
                T_W_D = drawer.data.body_link_pose_w.torch[env_ids, body_id]
                drawer_pos = T_W_D[:, :3] - self.scene.env_origins[env_ids]
                poses["drawer_inside"] = pose_utils.make_pose(
                    drawer_pos, pose_utils.matrix_from_quat(T_W_D[:, 3:7])
                )
                return poses

            def get_subtask_term_signals(self, env_ids=None):
                if env_ids is None:
                    env_ids = slice(None)
                terms = self.obs_buf["subtask_terms"]
                return {name: terms[name][env_ids] for name in ("mug_lifted", "drawer_opened")}

        robot_x, robot_y, _ = source_scene.robot.init_state.pos

        @configclass
        class DrawerCleanupCameraCfg(GR1T2CameraCfg):
            if ENABLE_FRONT_CAM:
                front_cam = CameraCfg(
                    prim_path="{ENV_REGEX_NS}/FrontCam",
                    update_period=0.0,
                    height=512,
                    width=512,
                    data_types=["rgb"],
                    spawn=sim_utils.PinholeCameraCfg(focal_length=18.15, clipping_range=(0.05, 5.0)),
                    offset=CameraCfg.OffsetCfg(
                        # Keep the heading along -Y and tilt 15 degrees below horizontal (XYZW).
                        pos=(robot_x, robot_y + 1.0, TABLE_SURFACE_HEIGHT + 0.35),
                        rot=(0.0922959556, 0.0922959556, -0.7010573846, 0.7010573846),
                        convention="world",
                    ),
                )

            left_wrist_cam = CameraCfg(
                prim_path="{ENV_REGEX_NS}/Robot/left_hand_pitch_link/LeftWristCam",
                update_period=0.0,
                height=512,
                width=512,
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=18.15, clipping_range=(0.1, 2.0)),
                offset=CameraCfg.OffsetCfg(
                    # Palm side; ROS +Z points inward toward the palm and fingers (quaternion XYZW).
                    pos=(0.0, -0.15, 0.0), rot=(-0.92387953, 0.0, 0.0, 0.38268343), convention="ros"
                ),
            )
            right_wrist_cam = CameraCfg(
                prim_path="{ENV_REGEX_NS}/Robot/right_hand_pitch_link/RightWristCam",
                update_period=0.0,
                height=512,
                width=512,
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=18.15, clipping_range=(0.1, 2.0)),
                offset=CameraCfg.OffsetCfg(
                    # Mirror the left camera across the hand's local XZ plane.
                    pos=(0.0, 0.15, 0.0), rot=(0.92387953, 0.0, 0.0, 0.38268343), convention="ros"
                ),
            )

        class DrawerCleanupCompletionCriteria(CompletionCriteria):
            """Keep derived predicate tuples out of the serialized environment config."""

            def __post_init__(self):
                # Retain stock validation, but store only constructor fields for Hydra.
                self.logical = CompletionCriteria(**vars(self)).logical

            @property
            def canonical_predicate_sequences(self):
                return CompletionCriteria(**vars(self)).canonical_predicate_sequences

        class TwoArmDrawerCleanupTask(GoalPoseTask):
            def get_observation_cfg(self):
                return DrawerCleanupObservationsCfg()

            def get_termination_cfg(self) -> TaskTerminationCfg:
                source_terminations = TerminationsCfg()
                success = source_terminations.success.replace(
                    func=_mug_in_drawer,
                    params={
                        "mug_cfg": SceneEntityCfg("mug"),
                        "drawer_cfg": SceneEntityCfg("drawer"),
                        "drawer_closed_max_distance": cfg.drawer_closed_max_distance,
                        "max_xy_distance": cfg.success_max_xy_distance,
                        "max_height_difference": cfg.success_max_height_difference,
                        "max_speed": cfg.success_max_speed,
                        "mug_reference_offset": tuple(mug_reference_offset),
                        "drawer_reference_offset": tuple(cfg.drawer_reference_offset),
                    },
                )
                return TaskTerminationCfg(
                    timeout_s=self.episode_length_s,
                    success=[DrawerCleanupCompletionCriteria(name="drawer_cleanup", predicate_sequence=[success])],
                    failures={
                        "mug_dropping": source_terminations.object_dropping.replace(
                            params={"minimum_height": 0.5, "asset_cfg": SceneEntityCfg("mug")}
                        )
                    },
                )

            def get_mimic_env_cfg(self, arm_mode: ArmMode):
                assert arm_mode == ArmMode.DUAL_ARM, "Drawer cleanup requires both arms in Mimic demonstrations"
                mimic_cfg = MimicEnvCfg()
                mimic_cfg.datagen_config.name = "gr1_two_arm_drawer_cleanup_D0"
                for key, value in MIMIC_DATAGEN_CONFIG_DEFAULTS.items():
                    setattr(mimic_cfg.datagen_config, key, value)
                for arm, pickup_ref, term_signal in (
                    ("left", "mug", "mug_lifted"),
                    ("right", "drawer", "drawer_opened"),
                ):
                    mimic_cfg.subtask_configs[arm] = [
                        SubTaskConfig(
                            object_ref=pickup_ref,
                            subtask_term_signal=term_signal,
                            first_subtask_start_offset_range=(0, 0),
                            subtask_term_offset_range=(0, 0),
                            selection_strategy="nearest_neighbor_object",
                            selection_strategy_kwargs={"nn_k": 3},
                            action_noise=0.003,
                            num_interpolation_steps=0,
                            num_fixed_steps=0,
                            apply_noise_during_interpolation=False,
                        ),
                        SubTaskConfig(
                            object_ref="drawer_inside",
                            subtask_term_signal=None,
                            subtask_term_offset_range=(0, 0),
                            selection_strategy="nearest_neighbor_object",
                            selection_strategy_kwargs={"nn_k": 3},
                            action_noise=0.003,
                            num_interpolation_steps=3,
                            num_fixed_steps=0,
                            apply_noise_during_interpolation=False,
                        ),
                    ]
                # Keep the right hand idle until pickup; separate stages avoid overlapping constraints.
                mimic_cfg.subtask_configs["right"].insert(
                    0,
                    SubTaskConfig(
                        object_ref=None,
                        subtask_term_signal="mug_lifted",
                        subtask_term_offset_range=(0, 0),
                        selection_strategy="random",
                        action_noise=0.0,
                        num_interpolation_steps=0,
                        num_fixed_steps=0,
                        apply_noise_during_interpolation=False,
                    ),
                )
                mimic_cfg.task_constraint_configs = [
                    SubTaskConstraintConfig(
                        eef_subtask_constraint_tuple=[("left", 0), ("right", 0)],
                        constraint_type=SubTaskConstraintType.SEQUENTIAL,
                        sequential_min_time_diff=1,
                    ),
                    SubTaskConstraintConfig(
                        eef_subtask_constraint_tuple=[("right", 1), ("left", 1)],
                        constraint_type=SubTaskConstraintType.SEQUENTIAL,
                    ),
                ]
                return mimic_cfg

        embodiment = self.asset_registry.get_asset_by_name(cfg.embodiment)(enable_cameras=cfg.enable_cameras)
        embodiment.arm_mode = ArmMode.DUAL_ARM
        embodiment.mimic_env = DrawerCleanupMimicEnv
        embodiment.scene_config.robot = source_scene.robot.copy()
        assert "left-hand" in embodiment.scene_config.robot.actuators, "Missing GR1 left-hand actuator"
        actuator = embodiment.scene_config.robot.actuators["left-hand"]
        # Limit only the left hand; preserve right-hand defaults and both hands' gains.
        actuator.effort_limit = cfg.finger_effort_limit
        actuator.effort_limit_sim = cfg.finger_effort_limit
        # The source robot faces +Y. XR forward maps to +Y with an identity anchor;
        # FOLLOW_PRIM_SMOOTHED follows only pelvis yaw changes, not its initial yaw.
        embodiment.xr.anchor_rot = (0.0, 0.0, 0.0, 1.0)
        # embodiment.scene_config.robot.init_state.joint_pos.update(
        #     {"right_elbow_pitch_joint": -2.260, "left_elbow_pitch_joint": -2.260}
        # )
        embodiment.set_initial_pose(
            Pose(
                position_xyz=tuple(source_scene.robot.init_state.pos),
                rotation_xyzw=tuple(source_scene.robot.init_state.rot),
            )
        )
        if cfg.embodiment == "gr1_pink":
            embodiment.action_config.upper_body_ik.controller.usd_path = embodiment.scene_config.robot.spawn.usd_path
        robot_pov_cam = source_scene.robot_pov_cam.copy()
        robot_pov_cam.height = 512
        robot_pov_cam.width = 512
        embodiment.camera_config = DrawerCleanupCameraCfg(robot_pov_cam=robot_pov_cam)
        embodiment.observation_config.policy = combine_configclass_instances(
            "GR1TwoArmDrawerCleanupPolicyCfg",
            embodiment.observation_config.policy,
            DrawerCleanupPolicyCfg(),
            bases=(ObservationGroupCfg,),
        )

        table = Object(
            name="packing_table",
            prim_path=source_scene.packing_table.prim_path,
            object_type=ObjectType.BASE,
            spawner_cfg=source_scene.packing_table.spawn.replace(
                func=_spawn_packing_table_without_container,
                make_uninstanceable=True,
            ),
            initial_pose=Pose(
                position_xyz=tuple(source_scene.packing_table.init_state.pos),
                rotation_xyzw=tuple(source_scene.packing_table.init_state.rot),
            ),
        )
        mug_spawn_cfg = sim_utils.UsdFileCfg(
            func=_spawn_drawer_mug,
            usd_path=cfg.drawer_mug_path,
            scale=MUG_SCALE,
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=False),
            mass_props=sim_utils.MassCfg(mass=0.15),
            mass_props_create_if_missing=True,
            activate_contact_sensors=True,
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.5, dynamic_friction=1.5),
        )
        mug = Object(
            name="mug",
            prim_path="{ENV_REGEX_NS}/Mug",
            object_type=ObjectType.RIGID,
            spawner_cfg=mug_spawn_cfg,
            initial_pose=Pose(position_xyz=positions["mug"]),
        )
        drawer = Object(
            name="drawer",
            prim_path="{ENV_REGEX_NS}/Drawer",
            object_type=ObjectType.ARTICULATION,
            spawner_cfg=sim_utils.UsdFileCfg(
                func=_spawn_drawer_cabinet,
                usd_path=cfg.drawer_cabinet_path,
                scale=DRAWER_SCALE,
                fix_root_link=True,
                activate_contact_sensors=True,
                joint_drive_props={
                    "/Physics/goal_slidey": [sim_utils.UsdPhysicsDriveCfg(stiffness=0.0, damping=0.0)]
                },
            ),
            initial_pose=Pose(position_xyz=positions["drawer"]),
        )
        # reset_all closes the drawer; pose events restore and optionally randomize the mug and cabinet.
        mug.disable_reset_pose()
        drawer.disable_reset_pose()
        ground = Object(
            name="ground",
            prim_path=source_scene.ground.prim_path,
            object_type=ObjectType.BASE,
            spawner_cfg=source_scene.ground.spawn.copy(),
        )
        light = Object(
            name="light",
            prim_path=source_scene.light.prim_path,
            object_type=ObjectType.BASE,
            spawner_cfg=source_scene.light.spawn.copy(),
        )
        scene = Scene(assets=[table, mug, drawer, ground, light])
        task = TwoArmDrawerCleanupTask(object=mug, episode_length_s=cfg.episode_length_s)
        task.task_description = (
            "Pick up the mug with the left hand, open the drawer with the right hand, "
            "then place the mug inside the drawer with the left hand and close the drawer to within 1 cm."
        )
        task.scene_config = DrawerCleanupSceneCfg(num_envs=1, env_spacing=2.5, replicate_physics=True)
        task.events_cfg = DrawerCleanupEventsCfg()

        teleop_device = None
        if cfg.teleop_device is not None:
            teleop_device = self.device_registry.get_device_by_name(cfg.teleop_device)()
        return IsaacLabArenaEnvironment(
            name=self.name,
            embodiment=embodiment,
            scene=scene,
            task=task,
            teleop_device=teleop_device,
            env_cfg_callback=_configure_two_arm_drawer_cleanup,
        )
