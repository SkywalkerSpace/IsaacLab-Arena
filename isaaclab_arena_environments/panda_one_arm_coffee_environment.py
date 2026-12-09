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
class PandaOneArmCoffeeEnvironmentCfg(ArenaEnvironmentCfg):
    """Configure the Panda right-arm coffee pod insertion and lid-closing task."""

    embodiment: str = "sharpa_panda_right_arm"
    teleop_device: str | None = None
    control_mode: str = "joint"
    """Use 'pose' for XR recording, replay and Mimic, and 'joint' for joint-target rollout."""
    episode_length_s: float = 15.0
    randomize_object_poses: bool = True
    randomization_seed: int | None = 42
    coffee_machine_path: str = str(_ASSET_DIR / "coffee_machine.usd")
    coffee_pod_path: str = str(_ASSET_DIR / "coffee_pod.usd")
    success_max_lid_angle: float = math.radians(10.0)
    """Maximum hinge angle from fully closed for success [rad]."""

    def __post_init__(self) -> None:
        if self.embodiment != "sharpa_panda_right_arm":
            raise ValueError("Panda one-arm coffee requires the 'sharpa_panda_right_arm' embodiment.")
        if self.teleop_device not in (None, "openxr"):
            raise ValueError("Panda one-arm coffee supports only 'openxr' for teleoperation.")
        if self.control_mode not in ("joint", "pose"):
            raise ValueError("Panda one-arm coffee control_mode must be 'joint' or 'pose'.")
        assert math.isfinite(self.episode_length_s) and self.episode_length_s > 0, "episode_length_s must be positive"
        assert 0 < self.success_max_lid_angle < math.pi / 2, "success_max_lid_angle must be in (0, pi/2)"
        assert self.randomization_seed is None or (
            isinstance(self.randomization_seed, int) and 0 <= self.randomization_seed < 2**63
        ), "randomization_seed must be None or an integer in [0, 2**63)"


@register_environment
class PandaOneArmCoffeeEnvironment(ArenaEnvironmentFactory[PandaOneArmCoffeeEnvironmentCfg]):
    """Use the right hand to insert the original coffee pod and close the original machine's lid."""

    name = "panda_one_arm_coffee"
    _legacy_argparse_cfg_type = PandaOneArmCoffeeEnvironmentCfg

    def build(self, cfg: PandaOneArmCoffeeEnvironmentCfg) -> IsaacLabArenaEnvironment:
        import isaaclab.envs.mdp as mdp
        import isaaclab.sim as sim_utils
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.managers import EventTermCfg, SceneEntityCfg
        from isaaclab.utils import configclass
        from pxr import Usd, UsdGeom, UsdPhysics

        from isaaclab_arena.assets.object import Object
        from isaaclab_arena.assets.object_type import ObjectType
        from isaaclab_arena.embodiments.sharpa_panda import configure_sharpa_panda_right_arm_env
        from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
        from isaaclab_arena.scene.scene import Scene
        from isaaclab_arena.tasks.single_arm_coffee_task import SingleArmCoffeeMimicEnv, SingleArmCoffeeTask
        from isaaclab_arena.utils.pose import Pose
        from isaaclab_arena.utils.usd.helpers import compute_local_bounding_box_from_usd
        from isaaclab_arena_environments.gr1_two_arm_coffee_environment import (
            COFFEE_OBJECT_SCALE,
            COFFEE_POD_GRASP_MIN_LIFT,
            _spawn_coffee_object,
            _validate_coffee_pod_mass_properties,
        )
        from isaaclab_arena_environments.mdp.gr1_layout import reset_object_pose

        machine_stage = Usd.Stage.Open(cfg.coffee_machine_path)
        machine_root = machine_stage.GetDefaultPrim()
        (hinge_prim,) = (prim for prim in Usd.PrimRange(machine_root) if prim.IsA(UsdPhysics.RevoluteJoint))
        hinge = UsdPhysics.RevoluteJoint(hinge_prim)
        joint_name = hinge_prim.GetName()
        (base_path,) = hinge.GetBody0Rel().GetTargets()
        lid_open = math.radians(min(120.0, hinge.GetUpperLimitAttr().Get()))
        lid_closed = math.radians(hinge.GetLowerLimitAttr().Get())
        assert lid_open - lid_closed > cfg.success_max_lid_angle, "Initial hinge opening must exceed the tolerance"
        machine_base = machine_stage.GetPrimAtPath(base_path)
        (holder,) = (p for p in Usd.PrimRange(machine_base) if p.GetName().casefold().endswith("_pod_holder_root"))
        (floor,) = (p for p in Usd.PrimRange(holder) if p.IsA(UsdGeom.Cylinder) and p.HasAPI(UsdPhysics.CollisionAPI))
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide])
        floor_bounds = cache.ComputeRelativeBound(floor, machine_base).ComputeAlignedRange()
        floor_center = floor_bounds.GetMidpoint()
        holder_floor = tuple(
            value * scale
            for value, scale in zip((*floor_center[:2], floor_bounds.GetMax()[2]), COFFEE_OBJECT_SCALE, strict=True)
        )
        pod_bounds = compute_local_bounding_box_from_usd(cfg.coffee_pod_path, COFFEE_OBJECT_SCALE)
        pod_lo, pod_hi = pod_bounds.min_point[0].tolist(), pod_bounds.max_point[0].tolist()
        pod_bottom = ((pod_lo[0] + pod_hi[0]) / 2, (pod_lo[1] + pod_hi[1]) / 2, pod_lo[2])
        pod_z = _TABLE_HEIGHT - pod_bottom[2]
        machine_bounds = compute_local_bounding_box_from_usd(cfg.coffee_machine_path, COFFEE_OBJECT_SCALE)
        machine_z = _TABLE_HEIGHT - machine_bounds.min_point[0, 2].item()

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
        pod = Object(
            name="coffee_pod",
            prim_path="{ENV_REGEX_NS}/CoffeePod",
            object_type=ObjectType.RIGID,
            usd_path=cfg.coffee_pod_path,
            scale=COFFEE_OBJECT_SCALE,
            spawn_cfg_addon={
                "func": _spawn_coffee_object,
                "make_uninstanceable": True,
                "physics_material": sim_utils.RigidBodyMaterialCfg(static_friction=1.5, dynamic_friction=1.5),
            },
            initial_pose=Pose(position_xyz=(0.33, 0.35, pod_z)),
        )
        machine = Object(
            name="coffee_machine",
            prim_path="{ENV_REGEX_NS}/CoffeeMachine",
            object_type=ObjectType.ARTICULATION,
            usd_path=cfg.coffee_machine_path,
            scale=COFFEE_OBJECT_SCALE,
            spawn_cfg_addon={
                "make_uninstanceable": True,
                "fix_root_link": True,
                "rigid_props": sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=False),
            },
            # The receptacle is along local +Y; face it toward the right arm.
            initial_pose=Pose(position_xyz=(0.16, 0.52, machine_z), rotation_xyzw=(0.0, 0.0, 1.0, 0.0)),
        )
        # Keep the original passive hinge at its open limit for one-handed insertion.
        machine.object_cfg.init_state.joint_pos = {joint_name: lid_open}
        machine.object_cfg.actuators = {
            "lid": ImplicitActuatorCfg(joint_names_expr=[joint_name], stiffness=0.0, damping=0.005)
        }
        pod.disable_reset_pose()
        machine.disable_reset_pose()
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
                    "pose_range": {"x": (-0.01, 0.01), "y": (-0.01, 0.01)} if cfg.randomize_object_poses else {},
                    "randomization_seed": cfg.randomization_seed,
                },
            )

        @configclass
        class CoffeeEventsCfg:
            validate_pod_mass = EventTermCfg(func=_validate_coffee_pod_mass_properties, mode="startup")
            reset_all = EventTermCfg(
                func=mdp.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True}
            )
            reset_pod = reset_prop("coffee_pod")
            reset_machine = reset_prop("coffee_machine")

        enable_openxr = cfg.teleop_device == "openxr"
        enable_pose_control = cfg.control_mode == "pose" or enable_openxr
        embodiment = self.asset_registry.get_asset_by_name(cfg.embodiment)(
            enable_cameras=cfg.enable_cameras, enable_openxr=enable_openxr, enable_pose_control=enable_pose_control
        )
        if enable_pose_control:
            embodiment.mimic_env = SingleArmCoffeeMimicEnv
        task = SingleArmCoffeeTask(
            episode_length_s=cfg.episode_length_s,
            pickup_height=pod_z + COFFEE_POD_GRASP_MIN_LIFT,
            pod_bottom=pod_bottom,
            holder_floor=holder_floor,
            joint_name=joint_name,
            lid_closed=lid_closed,
            success_max_lid_angle=cfg.success_max_lid_angle,
            enable_pose_control=enable_pose_control,
        )
        task.events_cfg = CoffeeEventsCfg()
        teleop_device = self.device_registry.get_device_by_name(cfg.teleop_device)() if cfg.teleop_device else None
        return IsaacLabArenaEnvironment(
            name=self.name,
            embodiment=embodiment,
            scene=Scene(assets=[table, pod, machine, ground, light]),
            task=task,
            teleop_device=teleop_device,
            env_cfg_callback=configure_sharpa_panda_right_arm_env,
        )
