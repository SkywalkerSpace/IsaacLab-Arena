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
from isaaclab_arena.environments.arena_environment_factory import ArenaEnvironmentCfg, ArenaEnvironmentFactory

if TYPE_CHECKING:
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment


_ASSET_DIR = Path(__file__).resolve().parents[1] / "assets" / "usd"
_TABLE_HEIGHT = 1.0


@dataclass
class PandaOneArmDrawerCleanupEnvironmentCfg(ArenaEnvironmentCfg):
    """Configure the Panda right-arm drawer cleanup task."""

    embodiment: str = "sharpa_panda_right_arm"
    teleop_device: str | None = None
    control_mode: str = "joint"
    """Use 'pose' for XR recording, replay and Mimic, and 'joint' for joint-target rollout."""
    episode_length_s: float = 20.0
    randomize_object_poses: bool = True
    randomization_seed: int | None = 42
    drawer_cabinet_path: str = str(_ASSET_DIR / "drawer_cabinet.usd")
    drawer_mug_path: str = str(_ASSET_DIR / "drawer_hollow_mug.usd")

    def __post_init__(self) -> None:
        if self.embodiment != "sharpa_panda_right_arm":
            raise ValueError("Panda one-arm drawer cleanup requires the 'sharpa_panda_right_arm' embodiment.")
        if self.teleop_device not in (None, "openxr"):
            raise ValueError("Panda one-arm drawer cleanup supports only 'openxr' for teleoperation.")
        if self.control_mode not in ("joint", "pose"):
            raise ValueError("Panda one-arm drawer cleanup control_mode must be 'joint' or 'pose'.")
        assert math.isfinite(self.episode_length_s) and self.episode_length_s > 0, "episode_length_s must be positive"
        assert self.randomization_seed is None or (
            isinstance(self.randomization_seed, int) and 0 <= self.randomization_seed < 2**63
        ), "randomization_seed must be None or an integer in [0, 2**63)"


@register_environment
class PandaOneArmDrawerCleanupEnvironment(ArenaEnvironmentFactory[PandaOneArmDrawerCleanupEnvironmentCfg]):
    """Open the original GR1 drawer, put the mug inside, and close it with one right hand."""

    name = "panda_one_arm_drawer_cleanup"
    _legacy_argparse_cfg_type = PandaOneArmDrawerCleanupEnvironmentCfg

    def build(self, cfg: PandaOneArmDrawerCleanupEnvironmentCfg) -> IsaacLabArenaEnvironment:
        import isaaclab.envs.mdp as mdp
        import isaaclab.sim as sim_utils
        from isaaclab.managers import EventTermCfg, SceneEntityCfg
        from isaaclab.utils import configclass

        from isaaclab_arena.assets.object import Object
        from isaaclab_arena.assets.object_type import ObjectType
        from isaaclab_arena.embodiments.sharpa_panda import configure_sharpa_panda_right_arm_env
        from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
        from isaaclab_arena.scene.scene import Scene
        from isaaclab_arena.tasks.single_arm_drawer_cleanup_task import (
            SingleArmDrawerCleanupMimicEnv,
            SingleArmDrawerCleanupTask,
        )
        from isaaclab_arena.utils.pose import Pose
        from isaaclab_arena.utils.usd.helpers import compute_local_bounding_box_from_usd
        from isaaclab_arena_environments.gr1_two_arm_drawer_cleanup_environment import (
            DRAWER_JOINT_NAME,
            DRAWER_SCALE,
            MUG_SCALE,
            _set_drawer_travel_limits,
            _spawn_drawer_cabinet,
            _spawn_drawer_mug,
        )
        from isaaclab_arena_environments.mdp.gr1_layout import reset_object_pose

        table = Object(
            name="packing_table",
            prim_path="{ENV_REGEX_NS}/PackingTable",
            object_type=ObjectType.BASE,
            spawner_cfg=sim_utils.CuboidCfg(
                size=(0.90, 0.78, _TABLE_HEIGHT),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.42, 0.34, 0.27)),
            ),
            initial_pose=Pose(position_xyz=(0.0, 0.55, _TABLE_HEIGHT / 2)),
        )
        mug_bounds = compute_local_bounding_box_from_usd(cfg.drawer_mug_path, MUG_SCALE)
        mug_z = _TABLE_HEIGHT - mug_bounds.min_point[0, 2].item()
        mug = Object(
            name="mug",
            prim_path="{ENV_REGEX_NS}/Mug",
            object_type=ObjectType.RIGID,
            spawner_cfg=sim_utils.UsdFileCfg(
                func=_spawn_drawer_mug,
                usd_path=cfg.drawer_mug_path,
                scale=MUG_SCALE,
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=False),
                mass_props=sim_utils.MassCfg(mass=0.15),
                mass_props_create_if_missing=True,
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.5, dynamic_friction=1.5),
            ),
            # Keep the mug beside the drawer's sweep and away from the table edge.
            initial_pose=Pose(position_xyz=(0.375, 0.35, mug_z)),
        )
        cabinet_bounds = compute_local_bounding_box_from_usd(cfg.drawer_cabinet_path, DRAWER_SCALE)
        cabinet_z = _TABLE_HEIGHT - cabinet_bounds.min_point[0, 2].item()
        drawer = Object(
            name="drawer",
            prim_path="{ENV_REGEX_NS}/Drawer",
            object_type=ObjectType.ARTICULATION,
            spawner_cfg=sim_utils.UsdFileCfg(
                func=_spawn_drawer_cabinet,
                usd_path=cfg.drawer_cabinet_path,
                scale=DRAWER_SCALE,
                fix_root_link=True,
                joint_drive_props={
                    f"/Physics/{DRAWER_JOINT_NAME}": [sim_utils.UsdPhysicsDriveCfg(stiffness=0.0, damping=0.0)]
                },
            ),
            # The moving link is 18 cm to the right of the USD root, at X=0.15 m here.
            initial_pose=Pose(position_xyz=(-0.03, 0.55, cabinet_z)),
        )
        mug.disable_reset_pose()
        drawer.disable_reset_pose()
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

        def reset_prop(name: str, pose_range: dict[str, tuple[float, float]]) -> EventTermCfg:
            return EventTermCfg(
                func=reset_object_pose,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg(name),
                    "pose_range": pose_range if cfg.randomize_object_poses else {},
                    "randomization_seed": cfg.randomization_seed,
                },
            )

        @configclass
        class DrawerCleanupEventsCfg:
            set_drawer_travel_limits = EventTermCfg(func=_set_drawer_travel_limits, mode="startup")
            reset_all = EventTermCfg(
                func=mdp.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True}
            )
            reset_mug = reset_prop("mug", {"x": (-0.01, 0.01), "y": (-0.015, 0.015), "yaw": (-0.6, 0.6)})
            reset_drawer = reset_prop("drawer", {"x": (-0.01, 0.01), "y": (-0.008, 0.008)})

        enable_openxr = cfg.teleop_device == "openxr"
        enable_pose_control = cfg.control_mode == "pose" or enable_openxr
        embodiment = self.asset_registry.get_asset_by_name(cfg.embodiment)(
            enable_cameras=cfg.enable_cameras, enable_openxr=enable_openxr, enable_pose_control=enable_pose_control
        )
        if enable_pose_control:
            embodiment.mimic_env = SingleArmDrawerCleanupMimicEnv
        task = SingleArmDrawerCleanupTask(
            episode_length_s=cfg.episode_length_s,
            mug_min_height=mug_z + 0.05,
            mug_bounds=(tuple(mug_bounds.min_point[0].tolist()), tuple(mug_bounds.max_point[0].tolist())),
            enable_pose_control=enable_pose_control,
        )
        task.events_cfg = DrawerCleanupEventsCfg()
        teleop_device = self.device_registry.get_device_by_name(cfg.teleop_device)() if cfg.teleop_device else None
        return IsaacLabArenaEnvironment(
            name=self.name,
            embodiment=embodiment,
            scene=Scene(assets=[table, mug, drawer, ground, light]),
            task=task,
            teleop_device=teleop_device,
            env_cfg_callback=configure_sharpa_panda_right_arm_env,
        )
