# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from isaaclab_arena.assets.register import register_environment
from isaaclab_arena.environments.arena_environment_factory import ArenaEnvironmentFactory
from isaaclab_arena.environments.shared_tasks.sharpa_one_arm_cfg import SharpaOneArmCfg
from isaaclab_arena.environments.shared_tasks.can_sort_random import (
    BOX_CLOCKWISE_90_ROTATION_XYZW,
    BOX_SCALE,
    CAN_GRASP_MIN_LIFT,
    CAN_HOLDER_CLEARANCE,
    CAN_HOLDER_HEIGHT,
    CAN_HOLDER_INNER_RADIUS,
    CAN_HOLDER_PATH,
    CAN_SCALE,
)
from isaaclab_arena.environments.shared_tasks.object_layout import get_layout_rng
from isaaclab_arena.utils.sharpa_one_arm_geometry import TABLE_CENTER_XYZ_M, TABLE_SIZE_XYZ_M, TABLE_SURFACE_Z_M

if TYPE_CHECKING:
    import torch

    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.environments.isaaclab_arena_manager_based_env import IsaacLabArenaManagerBasedRLEnv


_ASSET_DIR = Path(__file__).resolve().parents[1] / "assets" / "usd"
# Slot Z is the support surface height (tabletop or floor).
_CAN_SLOTS_XYZ = ((0.065, 0.52, TABLE_SURFACE_Z_M), (0.195, 1.05, 0.0))
_BOX_SLOTS_XY = ((-0.02, 0.29), (0.21, 0.29))
_CAN_RESET_JITTER_XY_M = (0.10, 0.03)
_BOX_RESET_JITTER_XY_M = (0.05, 0.015)
# Keep the fixed pickup references for reset and Mimic even when the holders are disabled.
_USE_CAN_HOLDERS = True


@dataclass
class SharpaOneArmCanSortRandomEnvironmentCfg(SharpaOneArmCfg):
    """Configure the right-hand Sharpa color-sorting task."""

    episode_length_s: float = 10.0
    randomize_object_poses: bool = True
    """Independently swap can and tray colors and jitter the two rows at reset."""
    randomization_seed: int | None = 42
    can_sort_blue_box_path: str = str(_ASSET_DIR / "can_sort_blue_box.usd")
    can_sort_red_box_path: str = str(_ASSET_DIR / "can_sort_red_box.usd")
    can_sort_blue_can_path: str = str(_ASSET_DIR / "can_sort_blue_can.usd")
    can_sort_red_can_path: str = str(_ASSET_DIR / "can_sort_red_can.usd")
    success_max_speed: float = 0.25
    """Maximum can linear [m/s] and angular [rad/s] speed for a completed placement."""

    def __post_init__(self) -> None:
        super().__post_init__()
        assert self.randomization_seed is None or (
            isinstance(self.randomization_seed, int) and 0 <= self.randomization_seed < 2**63
        ), "randomization_seed must be None or an integer in [0, 2**63)"
        for name in ("episode_length_s", "success_max_speed"):
            value = getattr(self, name)
            assert math.isfinite(value) and value > 0, f"{name} must be finite and positive"


def _reset_can_sort_rows(
    env: IsaacLabArenaManagerBasedRLEnv, env_ids: torch.Tensor, randomization_seed: int | None
) -> None:
    """Swap colors independently per row and move each can together with its holder."""
    import torch

    if len(env_ids) == 0:
        return
    rng = get_layout_rng(env, randomization_seed)
    for slots, asset_pairs, max_jitter_xy in (
        (_CAN_SLOTS_XYZ, (("blue_can", "red_can"), ("blue_can_holder", "red_can_holder")), _CAN_RESET_JITTER_XY_M),
        (_BOX_SLOTS_XY, (("blue_box", "red_box"),), _BOX_RESET_JITTER_XY_M),
    ):
        swap = torch.rand((len(env_ids), 1), device=env.device, generator=rng) < 0.5
        jitter = 2.0 * torch.rand((len(env_ids), 2), device=env.device, generator=rng) - 1.0
        jitter *= jitter.new_tensor(max_jitter_xy)
        for blue_name, red_name in asset_pairs:
            for name, current_slot, other_slot in ((blue_name, slots[0], slots[1]), (red_name, slots[1], slots[0])):
                asset = env.scene[name]
                pose = asset.data.default_root_pose.torch[env_ids].clone()
                slot_delta = pose.new_tensor(other_slot) - pose.new_tensor(current_slot)
                pose[:, : len(current_slot)] += swap * slot_delta
                pose[:, :2] += jitter
                pose[:, :3] += env.scene.env_origins[env_ids]
                asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)


@register_environment
class SharpaOneArmCanSortRandomEnvironment(ArenaEnvironmentFactory[SharpaOneArmCanSortRandomEnvironmentCfg]):
    """Build the Sharpa right-hand sorting scene with both color sets from GR1 can-sort."""

    name = "sharpa_one_arm_can_sort_random"
    _legacy_argparse_cfg_type = SharpaOneArmCanSortRandomEnvironmentCfg

    def build(self, cfg: SharpaOneArmCanSortRandomEnvironmentCfg) -> IsaacLabArenaEnvironment:
        import isaaclab.envs.mdp as mdp
        import isaaclab.sim as sim_utils
        from isaaclab.managers import EventTermCfg
        from isaaclab.utils import configclass

        from isaaclab_arena.assets.object import Object
        from isaaclab_arena.assets.object_type import ObjectType
        from isaaclab_arena.embodiments.sharpa_panda import configure_sharpa_right_arm_env
        from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
        from isaaclab_arena.scene.scene import Scene
        from isaaclab_arena.tasks.single_arm_can_sort_task import (
            CAN_SORT_COLORS,
            SingleArmCanSortMimicEnv,
            SingleArmCanSortTask,
        )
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

        def make_prop(name, prim_name, path, scale, pose, **spawn_kwargs):
            asset = Object(
                name=name,
                prim_path=f"{{ENV_REGEX_NS}}/{prim_name}",
                object_type=ObjectType.RIGID,
                spawner_cfg=sim_utils.UsdFileCfg(usd_path=path, scale=scale, **spawn_kwargs),
                initial_pose=pose,
            )
            asset.disable_reset_pose()
            return asset

        def bounds(path, scale=(1.0, 1.0, 1.0)):
            bbox = compute_local_bounding_box_from_usd(path, scale)
            return tuple(bbox.min_point[0].tolist()), tuple(bbox.max_point[0].tolist())

        base_holder_min, base_holder_max = bounds(CAN_HOLDER_PATH)
        assets = [table, ground, light]
        can_geometry, box_bounds, min_height_by_color = {}, {}, {}
        can_colors = {"blue": (0.02, 0.08, 0.8), "red": (0.8, 0.02, 0.02)}
        for color, (can_x, can_y, support_z), box_xy in zip(
            CAN_SORT_COLORS, _CAN_SLOTS_XYZ, _BOX_SLOTS_XY, strict=True
        ):
            can_path = getattr(cfg, f"can_sort_{color}_can_path")
            can_lo, can_hi = bounds(can_path, CAN_SCALE)
            can_center = tuple((lo + hi) / 2 for lo, hi in zip(can_lo, can_hi, strict=True))
            can_radius = max(can_hi[0] - can_lo[0], can_hi[1] - can_lo[1]) / 2
            can_half_height = (can_hi[2] - can_lo[2]) / 2
            can_geometry[color] = (can_center, can_radius, can_half_height)
            can_z = support_z - can_lo[2]
            # Either color can occupy the tabletop target slot after reset.
            min_height_by_color[color] = TABLE_SURFACE_Z_M - can_lo[2] + CAN_GRASP_MIN_LIFT
            can = make_prop(
                f"{color}_can",
                f"{color.title()}Can",
                can_path,
                CAN_SCALE,
                Pose(position_xyz=(can_x, can_y, can_z)),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.2),
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.5, dynamic_friction=1.5),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=can_colors[color], metallic=0.0),
            )

            box_path = getattr(cfg, f"can_sort_{color}_box_path")
            box_lo, box_hi = bounds(box_path, BOX_SCALE)
            # The scaled sorting trays have 10 mm walls and a 10 mm floor above the outer base.
            box_bounds[color] = (
                (box_lo[0] + 0.01, box_lo[1] + 0.01, box_lo[2] + 0.01),
                (box_hi[0] - 0.01, box_hi[1] - 0.01, box_hi[2]),
            )
            box = make_prop(
                f"{color}_box",
                f"{color.title()}Box",
                box_path,
                BOX_SCALE,
                Pose(position_xyz=(*box_xy, TABLE_SURFACE_Z_M - box_lo[2]), rotation_xyzw=BOX_CLOCKWISE_90_ROTATION_XYZW),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            )

            scale_xy = (can_radius + CAN_HOLDER_CLEARANCE) / CAN_HOLDER_INNER_RADIUS
            holder_scale = (scale_xy, scale_xy, CAN_HOLDER_HEIGHT / (base_holder_max[2] - base_holder_min[2]))
            holder_lo, holder_hi = bounds(CAN_HOLDER_PATH, holder_scale)
            holder_pos = (
                can_x + can_center[0] - (holder_lo[0] + holder_hi[0]) / 2,
                can_y + can_center[1] - (holder_lo[1] + holder_hi[1]) / 2,
                support_z - holder_lo[2],
            )
            holder = make_prop(
                f"{color}_can_holder",
                f"{color.title()}CanHolder",
                CAN_HOLDER_PATH,
                holder_scale,
                Pose(position_xyz=holder_pos),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                visible=_USE_CAN_HOLDERS,
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=_USE_CAN_HOLDERS, contact_offset=0.002),
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=0.2, dynamic_friction=0.15, restitution=0.0, friction_combine_mode="min"
                ),
            )
            assets.extend((can, box, holder))

        @configclass
        class CanSortEventsCfg:
            reset_all = EventTermCfg(
                func=mdp.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True}
            )
            reset_rows = (
                EventTermCfg(
                    func=_reset_can_sort_rows, mode="reset", params={"randomization_seed": cfg.randomization_seed}
                )
                if cfg.randomize_object_poses
                else None
            )

        enable_openxr = cfg.teleop_device == "openxr"
        enable_pose_control = cfg.control_mode == "pose" or enable_openxr
        embodiment = self.asset_registry.get_asset_by_name(cfg.arm_embodiment)(
            enable_cameras=cfg.enable_cameras, enable_openxr=enable_openxr, enable_pose_control=enable_pose_control
        )
        if enable_pose_control:
            embodiment.mimic_env = SingleArmCanSortMimicEnv
        task = SingleArmCanSortTask(
            episode_length_s=cfg.episode_length_s,
            min_height_by_color=min_height_by_color,
            can_geometry=can_geometry,
            box_bounds=box_bounds,
            success_max_speed=cfg.success_max_speed,
            enable_pose_control=enable_pose_control,
        )
        task.events_cfg = CanSortEventsCfg()
        teleop_device = self.device_registry.get_device_by_name(cfg.teleop_device)() if cfg.teleop_device else None
        return IsaacLabArenaEnvironment(
            name=self.name,
            embodiment=embodiment,
            scene=Scene(assets=assets),
            task=task,
            teleop_device=teleop_device,
            env_cfg_callback=configure_sharpa_right_arm_env,
        )
