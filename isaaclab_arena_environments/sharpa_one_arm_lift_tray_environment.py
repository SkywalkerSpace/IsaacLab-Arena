# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from isaaclab_arena.assets.register import register_environment
from isaaclab_arena.environments.arena_environment_factory import ArenaEnvironmentFactory
from isaaclab_arena.environments.shared_tasks.sharpa_one_arm_cfg import SharpaOneArmCfg
from isaaclab_arena.utils.sharpa_one_arm_geometry import TABLE_CENTER_XYZ_M, TABLE_SIZE_XYZ_M, TABLE_SURFACE_Z_M

if TYPE_CHECKING:
    import torch
    from isaaclab.envs import ManagerBasedRLEnv

    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment


_ASSET_DIR = Path(__file__).resolve().parents[1] / "assets" / "usd"
_PICKUP_SLOT_X_M = (0.05, 0.15)
_PICKUP_SPLIT_X_M = 0.10
_PICKUP_MIN_GAP_M = 0.05
_PICKUP_Y_M = 0.50
_POT_XY_M = (0.10, 0.275)
_POT_YAW_JITTER_RAD = math.radians(3.0)


def _pickup_spawn_x_range(nominal_x: float, xy_radius_m: float) -> tuple[float, float]:
    """Keep the object's yaw-swept footprint on its side of the clearance strip."""
    # Leave 0.1 mm of slack for rounding when local poses are written in world coordinates.
    clearance_m = _PICKUP_MIN_GAP_M / 2 + 0.00005
    low, high = nominal_x - 0.10, nominal_x + 0.10
    if nominal_x < _PICKUP_SPLIT_X_M:
        high = min(high, _PICKUP_SPLIT_X_M - clearance_m - xy_radius_m)
    else:
        low = max(low, _PICKUP_SPLIT_X_M + clearance_m + xy_radius_m)
    assert low <= high, f"Pickup at x={nominal_x} m cannot fit with {_PICKUP_MIN_GAP_M} m of clearance"
    return low, high


def _reset_pickup_pair(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    obj0_slot_x_offsets: tuple[tuple[float, float], tuple[float, float]],
    obj1_slot_x_offsets: tuple[tuple[float, float], tuple[float, float]],
    randomize_object_poses: bool,
    randomization_seed: int | None,
) -> None:
    """Independently randomize which object occupies each X slot and Y band."""
    import torch
    from isaaclab.managers import SceneEntityCfg

    from isaaclab_arena.environments.shared_tasks.object_layout import get_layout_rng, reset_object_pose

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=env.device).reshape(-1)
    if len(env_ids) == 0:
        return
    obj0, obj1 = SceneEntityCfg("obj0"), SceneEntityCfg("obj1")
    if not randomize_object_poses:
        for asset_cfg in (obj0, obj1):
            reset_object_pose(env, env_ids, asset_cfg, {}, randomization_seed)
        return

    rng = get_layout_rng(env, randomization_seed)
    near_y_offsets = (-0.015, 0.005)
    far_y_offsets = (0.03, 0.05)
    yaw_range = (-math.pi / 2, math.pi / 2)
    layouts = (
        (0, near_y_offsets, far_y_offsets),
        (0, far_y_offsets, near_y_offsets),
        (1, near_y_offsets, far_y_offsets),
        (1, far_y_offsets, near_y_offsets),
    )
    layout_ids = torch.randint(len(layouts), (len(env_ids),), device=env.device, generator=rng)
    for layout_id, (obj0_slot, obj0_y, obj1_y) in enumerate(layouts):
        ids = env_ids[layout_ids == layout_id]
        if len(ids) == 0:
            continue
        for asset_cfg, x_offsets, y_offsets in (
            (obj0, obj0_slot_x_offsets[obj0_slot], obj0_y),
            (obj1, obj1_slot_x_offsets[1 - obj0_slot], obj1_y),
        ):
            reset_object_pose(env, ids, asset_cfg, {"x": x_offsets, "y": y_offsets, "yaw": yaw_range}, randomization_seed)


@dataclass
class SharpaOneArmLiftTrayEnvironmentCfg(SharpaOneArmCfg):
    """Configure the right-hand Sharpa pick-and-place tray task."""

    episode_length_s: float = 10.0
    pickup_height: float = 0.05
    randomize_object_poses: bool = True
    randomization_seed: int | None = 42
    lift_tray_obj0_path: str = str(_ASSET_DIR / "lift_tray_obj0.usd")
    lift_tray_obj1_path: str = str(_ASSET_DIR / "lift_tray_obj1.usd")
    lift_tray_pot_path: str = str(_ASSET_DIR / "lift_tray_pot.usd")
    success_max_xy_distance: float = 0.10
    success_max_height_difference: float = 0.10
    success_max_speed: float = 2.0
    obj0_reference_offset: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    obj1_reference_offset: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    pot_reference_offset: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])

    def __post_init__(self) -> None:
        super().__post_init__()
        assert self.randomization_seed is None or (
            isinstance(self.randomization_seed, int) and 0 <= self.randomization_seed < 2**63
        ), "randomization_seed must be None or an integer in [0, 2**63)"
        for name in (
            "episode_length_s",
            "pickup_height",
            "success_max_xy_distance",
            "success_max_height_difference",
            "success_max_speed",
        ):
            value = getattr(self, name)
            assert math.isfinite(value) and value > 0, f"{name} must be finite and positive"
        for name in ("obj0_reference_offset", "obj1_reference_offset", "pot_reference_offset"):
            offset = getattr(self, name)
            assert len(offset) == 3 and all(math.isfinite(value) for value in offset), (
                f"{name} must contain three finite coordinates"
            )


@register_environment
class SharpaOneArmLiftTrayEnvironment(ArenaEnvironmentFactory[SharpaOneArmLiftTrayEnvironmentCfg]):
    """Pick up both objects with the right hand and place them in the tray."""

    name = "sharpa_one_arm_lift_tray"
    _legacy_argparse_cfg_type = SharpaOneArmLiftTrayEnvironmentCfg

    def build(self, cfg: SharpaOneArmLiftTrayEnvironmentCfg) -> IsaacLabArenaEnvironment:
        import isaaclab.envs.mdp as mdp
        import isaaclab.sim as sim_utils
        from isaaclab.managers import EventTermCfg, SceneEntityCfg
        from isaaclab.utils import configclass

        from isaaclab_arena.assets.object import Object
        from isaaclab_arena.assets.object_type import ObjectType
        from isaaclab_arena.embodiments.sharpa_panda import configure_sharpa_right_arm_env
        from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
        from isaaclab_arena.environments.shared_tasks.object_layout import reset_object_pose
        from isaaclab_arena.scene.scene import Scene
        from isaaclab_arena.tasks.single_arm_lift_tray_task import SingleArmLiftTrayTask
        from isaaclab_arena.utils.pose import Pose
        from isaaclab_arena.utils.usd.helpers import compute_local_bounding_box_from_usd

        table = Object(
            name="packing_table",
            prim_path="{ENV_REGEX_NS}/PackingTable",
            object_type=ObjectType.BASE,
            spawner_cfg=sim_utils.CuboidCfg(
                size=TABLE_SIZE_XYZ_M,
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.42, 0.34, 0.27)),
            ),
            initial_pose=Pose(position_xyz=TABLE_CENTER_XYZ_M),
        )

        def make_object(name, prim_name, path, xyz, scale, yaw=0.0, is_pickup=False):
            asset = Object(
                name=name,
                prim_path=f"{{ENV_REGEX_NS}}/{prim_name}",
                object_type=ObjectType.RIGID,
                spawner_cfg=sim_utils.UsdFileCfg(
                    usd_path=path,
                    scale=scale,
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                    mass_props=sim_utils.MassPropertiesCfg(mass=0.2) if is_pickup else None,
                    physics_material=(
                        sim_utils.RigidBodyMaterialCfg(static_friction=1.5, dynamic_friction=1.5) if is_pickup else None
                    ),
                ),
                initial_pose=Pose(
                    position_xyz=xyz,
                    rotation_xyzw=(0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)),
                ),
            )
            asset.disable_reset_pose()
            return asset

        def make_pickup(name, prim_name, path, default_slot):
            scale = (1.0, 1.0, 1.0)
            box = compute_local_bounding_box_from_usd(path, scale)
            # The farthest XY corner bounds the footprint about the root at any yaw.
            max_abs_xy_O = box.min_point[0, :2].abs().maximum(box.max_point[0, :2].abs())
            xy_radius_m = math.hypot(*max_abs_xy_O.tolist())
            slot_x_ranges = tuple(_pickup_spawn_x_range(slot_x, xy_radius_m) for slot_x in _PICKUP_SLOT_X_M)
            low, high = slot_x_ranges[default_slot]
            x = min(max(_PICKUP_SLOT_X_M[default_slot], low), high)
            z = TABLE_SURFACE_Z_M - box.min_point[0, 2].item()
            asset = make_object(name, prim_name, path, (x, _PICKUP_Y_M, z), scale, is_pickup=True)
            slot_x_offsets = tuple((low - x, high - x) for low, high in slot_x_ranges)
            return asset, slot_x_offsets

        obj0, obj0_slot_x_offsets = make_pickup("obj0", "Obj0", cfg.lift_tray_obj0_path, default_slot=0)
        obj1, obj1_slot_x_offsets = make_pickup("obj1", "Obj1", cfg.lift_tray_obj1_path, default_slot=1)
        pot_scale = (1.65, 1.65, 1.10)
        pot_box = compute_local_bounding_box_from_usd(cfg.lift_tray_pot_path, pot_scale)
        pot_z = TABLE_SURFACE_Z_M - pot_box.min_point[0, 2].item()
        pot = make_object("pot", "Pot", cfg.lift_tray_pot_path, (*_POT_XY_M, pot_z), pot_scale, yaw=math.pi / 2)

        @configclass
        class SingleArmLiftTrayEventsCfg:
            reset_all = EventTermCfg(func=mdp.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True})
            reset_pickups = EventTermCfg(
                func=_reset_pickup_pair,
                mode="reset",
                params={
                    "obj0_slot_x_offsets": obj0_slot_x_offsets,
                    "obj1_slot_x_offsets": obj1_slot_x_offsets,
                    "randomize_object_poses": cfg.randomize_object_poses,
                    "randomization_seed": cfg.randomization_seed,
                },
            )
            reset_pot = EventTermCfg(
                func=reset_object_pose,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg("pot"),
                    # Keep the enlarged pot between the table edge and the pickup bands.
                    "pose_range": (
                        {"x": (-0.05, 0.05), "y": (0.0, 0.008), "yaw": (-_POT_YAW_JITTER_RAD, _POT_YAW_JITTER_RAD)}
                        if cfg.randomize_object_poses
                        else {}
                    ),
                    "randomization_seed": cfg.randomization_seed,
                },
            )

        ground = Object(
            name="ground",
            prim_path="/World/GroundPlane",
            object_type=ObjectType.BASE,
            spawner_cfg=sim_utils.GroundPlaneCfg(),
        )
        light = Object(
            name="light",
            prim_path="/World/light",
            object_type=ObjectType.BASE,
            spawner_cfg=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
        )
        enable_openxr = cfg.teleop_device == "openxr"
        enable_pose_control = cfg.control_mode == "pose" or enable_openxr
        embodiment = self.asset_registry.get_asset_by_name(cfg.arm_embodiment)(
            enable_cameras=cfg.enable_cameras,
            enable_openxr=enable_openxr,
            enable_pose_control=enable_pose_control,
        )
        teleop_device = self.device_registry.get_device_by_name(cfg.teleop_device)() if cfg.teleop_device else None
        task = SingleArmLiftTrayTask(
            obj0=obj0,
            obj1=obj1,
            pot=pot,
            episode_length_s=cfg.episode_length_s,
            pickup_height=cfg.pickup_height,
            success_max_xy_distance=cfg.success_max_xy_distance,
            success_max_height_difference=cfg.success_max_height_difference,
            success_max_speed=cfg.success_max_speed,
            obj0_reference_offset=tuple(cfg.obj0_reference_offset),
            obj1_reference_offset=tuple(cfg.obj1_reference_offset),
            pot_reference_offset=tuple(cfg.pot_reference_offset),
            enable_pose_control=enable_pose_control,
        )
        task.events_cfg = SingleArmLiftTrayEventsCfg()
        return IsaacLabArenaEnvironment(
            name=self.name,
            embodiment=embodiment,
            scene=Scene(assets=[table, obj0, obj1, pot, ground, light]),
            task=task,
            teleop_device=teleop_device,
            env_cfg_callback=configure_sharpa_right_arm_env,
        )
