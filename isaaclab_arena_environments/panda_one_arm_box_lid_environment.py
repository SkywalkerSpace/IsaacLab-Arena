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
_LID_SCALE = (0.72, 0.72, 0.72)
_BOX_SCALE = (0.45, 0.45, 0.45)


@dataclass
class PandaOneArmBoxLidEnvironmentCfg(ArenaEnvironmentCfg):
    """Configure the Panda right-arm box lid placement task."""

    embodiment: str = "sharpa_panda_right_arm"
    teleop_device: str | None = None
    control_mode: str = "joint"
    """Use 'pose' for recording, replay and Mimic, and 'joint' for joint-target rollout."""
    episode_length_s: float = 15.0
    randomize_object_poses: bool = True
    randomization_seed: int | None = 42

    def __post_init__(self) -> None:
        if self.embodiment != "sharpa_panda_right_arm":
            raise ValueError("Panda one-arm box lid requires the 'sharpa_panda_right_arm' embodiment.")
        if self.teleop_device not in (None, "openxr"):
            raise ValueError("Panda one-arm box lid supports only 'openxr' for teleoperation.")
        if self.control_mode not in ("joint", "pose"):
            raise ValueError("Panda one-arm box lid control_mode must be 'joint' or 'pose'.")
        assert math.isfinite(self.episode_length_s) and self.episode_length_s > 0, "episode_length_s must be positive"
        assert self.randomization_seed is None or (
            isinstance(self.randomization_seed, int) and 0 <= self.randomization_seed < 2**63
        ), "randomization_seed must be None or an integer in [0, 2**63)"


@register_environment
class PandaOneArmBoxLidEnvironment(ArenaEnvironmentFactory[PandaOneArmBoxLidEnvironmentCfg]):
    """Pick up the handled lid with the right hand and seat it on the box."""

    name = "panda_one_arm_box_lid"
    _legacy_argparse_cfg_type = PandaOneArmBoxLidEnvironmentCfg

    def build(self, cfg: PandaOneArmBoxLidEnvironmentCfg) -> IsaacLabArenaEnvironment:
        import isaaclab.envs.mdp as mdp
        import isaaclab.sim as sim_utils
        from isaaclab.managers import EventTermCfg, SceneEntityCfg
        from isaaclab.utils import configclass

        from isaaclab_arena.assets.object import Object
        from isaaclab_arena.assets.object_type import ObjectType
        from isaaclab_arena.embodiments.sharpa_panda import configure_sharpa_panda_right_arm_env
        from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
        from isaaclab_arena.scene.scene import Scene
        from isaaclab_arena.tasks.single_arm_box_lid_task import SingleArmBoxLidTask
        from isaaclab_arena.utils.pose import Pose
        from isaaclab_arena.utils.usd.helpers import compute_local_bounding_box_from_usd
        from isaaclab_arena_environments.mdp.gr1_layout import reset_object_pose

        lid_path = str(_ASSET_DIR / "box_cleanup_lid_with_handle.usda")
        box_path = str(_ASSET_DIR / "box_cleanup_bin.usd")
        lid_bounds = compute_local_bounding_box_from_usd(lid_path, _LID_SCALE)
        box_bounds = compute_local_bounding_box_from_usd(box_path, _BOX_SCALE)
        # The wide upper plate rests on the rim; the narrow lower step fits inside the box.
        plate_bounds = compute_local_bounding_box_from_usd(
            lid_path, _LID_SCALE, "/box_cleanup_lid/Geometry/box_cleanup_lid/box_cleanup_lid_geom_1_visual"
        )
        lid_bottom = lid_bounds.min_point[0, 2].item()
        # Start just above the tabletop so the lid can settle without initial penetration.
        lid_z = _TABLE_HEIGHT - lid_bottom + 0.003
        box_z = _TABLE_HEIGHT - box_bounds.min_point[0, 2].item()
        rim_z = box_bounds.max_point[0, 2].item()

        table = Object(
            name="packing_table",
            prim_path="{ENV_REGEX_NS}/PackingTable",
            object_type=ObjectType.BASE,
            spawner_cfg=sim_utils.CuboidCfg(
                size=(2.0, 0.8, _TABLE_HEIGHT),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.42, 0.34, 0.27)),
            ),
            initial_pose=Pose(position_xyz=(0.0, 0.55, _TABLE_HEIGHT / 2)),
        )
        lid = Object(
            name="lid",
            prim_path="{ENV_REGEX_NS}/Lid",
            object_type=ObjectType.RIGID,
            usd_path=lid_path,
            scale=_LID_SCALE,
            spawn_cfg_addon={
                "physics_material": sim_utils.RigidBodyMaterialCfg(static_friction=1.5, dynamic_friction=1.3),
            },
            # Move inward from the front edge while staying to the right of the box.
            initial_pose=Pose(position_xyz=(0.40, 0.42, lid_z)),
        )
        box = Object(
            name="box",
            prim_path="{ENV_REGEX_NS}/Box",
            object_type=ObjectType.RIGID,
            usd_path=box_path,
            scale=_BOX_SCALE,
            spawn_cfg_addon={"rigid_props": sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True)},
            initial_pose=Pose(position_xyz=(0.16, 0.54, box_z)),
        )
        lid.disable_reset_pose()
        box.disable_reset_pose()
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

        def reset_prop(name: str) -> EventTermCfg:
            return EventTermCfg(
                func=reset_object_pose,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg(name),
                    "pose_range": (
                        {"x": (-0.01, 0.01), "y": (-0.01, 0.01), "yaw": (-0.12, 0.12)}
                        if cfg.randomize_object_poses
                        else {}
                    ),
                    "randomization_seed": cfg.randomization_seed,
                },
            )

        @configclass
        class BoxLidEventsCfg:
            reset_all = EventTermCfg(
                func=mdp.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True}
            )
            reset_lid = reset_prop("lid")
            reset_box = reset_prop("box")

        enable_openxr = cfg.teleop_device == "openxr"
        enable_pose_control = cfg.control_mode == "pose" or enable_openxr
        embodiment = self.asset_registry.get_asset_by_name(cfg.embodiment)(
            enable_cameras=cfg.enable_cameras, enable_openxr=enable_openxr, enable_pose_control=enable_pose_control
        )
        task = SingleArmBoxLidTask(
            episode_length_s=cfg.episode_length_s,
            # End the lid-relative Mimic phase once the entire lid can clear the rim.
            pickup_height=box_z + rim_z - lid_bottom + 0.01,
            lid_plate_bottom_z=plate_bounds.min_point[0, 2].item(),
            box_rim_z=rim_z,
            enable_pose_control=enable_pose_control,
        )
        task.events_cfg = BoxLidEventsCfg()
        teleop_device = self.device_registry.get_device_by_name(cfg.teleop_device)() if cfg.teleop_device else None
        return IsaacLabArenaEnvironment(
            name=self.name,
            embodiment=embodiment,
            scene=Scene(assets=[table, lid, box, ground, light]),
            task=task,
            teleop_device=teleop_device,
            env_cfg_callback=configure_sharpa_panda_right_arm_env,
        )
