# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from isaaclab_arena.assets.register import register_environment
from isaaclab_arena.environments.arena_environment_factory import ArenaEnvironmentCfg, ArenaEnvironmentFactory

if TYPE_CHECKING:
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment


_ASSET_DIR = Path(__file__).resolve().parents[1] / "assets" / "usd"
_TABLE_HEIGHT = 1.0


@dataclass
class PandaOneArmLiftTrayEnvironmentCfg(ArenaEnvironmentCfg):
    """Configure the right-arm Panda pick-and-place tray task."""

    _required_embodiment: ClassVar[str] = "sharpa_panda_right_arm"
    embodiment: str = _required_embodiment
    teleop_device: str | None = None
    control_mode: str = "joint"
    """Use 'pose' for XR recording, replay and Mimic, and 'joint' for joint-target rollout."""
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
        if self.embodiment != self._required_embodiment:
            raise ValueError(f"This task requires the {self._required_embodiment!r} embodiment; got {self.embodiment!r}.")
        if self.teleop_device not in (None, "openxr"):
            raise ValueError("Panda one-arm lift-tray supports only 'openxr' for teleoperation.")
        if self.control_mode not in ("joint", "pose"):
            raise ValueError("Panda one-arm lift-tray control_mode must be 'joint' or 'pose'.")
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
class PandaOneArmLiftTrayEnvironment(ArenaEnvironmentFactory[PandaOneArmLiftTrayEnvironmentCfg]):
    """Pick up both objects with the right hand and place them in the tray."""

    name = "panda_one_arm_lift_tray"
    _legacy_argparse_cfg_type = PandaOneArmLiftTrayEnvironmentCfg

    def build(self, cfg: PandaOneArmLiftTrayEnvironmentCfg) -> IsaacLabArenaEnvironment:
        import isaaclab.envs.mdp as mdp
        import isaaclab.sim as sim_utils
        from isaaclab.managers import EventTermCfg, SceneEntityCfg
        from isaaclab.utils import configclass

        from isaaclab_arena.assets.object import Object
        from isaaclab_arena.assets.object_type import ObjectType
        from isaaclab_arena.embodiments.sharpa_panda import configure_sharpa_panda_right_arm_env
        from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
        from isaaclab_arena.scene.scene import Scene
        from isaaclab_arena.tasks.single_arm_lift_tray_task import SingleArmLiftTrayTask
        from isaaclab_arena.utils.pose import Pose
        from isaaclab_arena.utils.usd.helpers import compute_local_bounding_box_from_usd
        from isaaclab_arena.environments.shared_tasks.object_layout import reset_object_pose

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

        def make_object(name, prim_name, path, xy, scale, yaw=0.0, is_pickup=False):
            box = compute_local_bounding_box_from_usd(path, scale)
            z = _TABLE_HEIGHT - box.min_point[0, 2].item()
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
                    position_xyz=(*xy, z), rotation_xyzw=(0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
                ),
            )
            asset.disable_reset_pose()
            return asset

        # Shift the dual-arm left slot toward the right arm so XY jitter stays inside its workspace.
        obj0 = make_object("obj0", "Obj0", cfg.lift_tray_obj0_path, (0.05, 0.55), (1.0, 1.0, 1.0), is_pickup=True)
        obj1 = make_object("obj1", "Obj1", cfg.lift_tray_obj1_path, (0.15, 0.55), (1.0, 1.0, 1.0), is_pickup=True)
        pot = make_object("pot", "Pot", cfg.lift_tray_pot_path, (0.0, 0.30), (1.5, 1.5, 1.0), yaw=math.pi / 2)

        def reset_object(name, yaw):
            return EventTermCfg(
                func=reset_object_pose,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg(name),
                    "pose_range": (
                        {"x": (-0.05, 0.05), "y": (0.0, 0.05), "yaw": (-yaw, yaw)}
                        if cfg.randomize_object_poses
                        else {}
                    ),
                    "randomization_seed": cfg.randomization_seed,
                },
            )

        @configclass
        class SingleArmLiftTrayEventsCfg:
            reset_all = EventTermCfg(func=mdp.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True})
            reset_obj1 = reset_object("obj1", math.pi / 2)
            reset_obj0 = reset_object("obj0", math.pi / 2)
            reset_pot = reset_object("pot", math.pi / 9)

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
        embodiment = self.asset_registry.get_asset_by_name(cfg.embodiment)(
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
            env_cfg_callback=configure_sharpa_panda_right_arm_env,
        )
