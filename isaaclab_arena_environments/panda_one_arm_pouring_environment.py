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
from isaaclab_arena_environments.gr1_two_arm_pouring_environment import (
    BALL_SCALE,
    CUP_GRASP_MIN_LIFT,
    CUP_HOLDER_SCALE,
    CUP_SCALE,
    TABLE_SURFACE_HEIGHT,
    _pouring_collision_body,
    _spawn_packing_table_without_container,
    _spawn_pouring_ball,
    _spawn_pouring_object,
)
from isaaclab_arena_environments.mdp.gr1_layout import get_layout_rng

if TYPE_CHECKING:
    import torch
    from isaaclab.envs import ManagerBasedRLEnv

    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment


_ASSET_DIR = Path(__file__).resolve().parents[1] / "assets" / "usd"
# Keep all three workstations in front of the right arm and leave clearance for rim grasps.
_CUP_XY = (0.32, 0.25)
_BOWL_XY = (0.14, 0.35)
_PAD_XY = (0.34, 0.44)
_XY_JITTER = 0.015
_CUP_YAW_JITTER = math.radians(25.0)


@dataclass
class PandaOneArmPouringEnvironmentCfg(ArenaEnvironmentCfg):
    """Configure the Panda right-arm pouring task."""

    embodiment: str = "sharpa_panda_right_arm"
    teleop_device: str | None = None
    control_mode: str = "joint"
    """Use 'pose' for XR recording, replay and Mimic, and 'joint' for joint-target rollout."""
    episode_length_s: float = 25.0
    randomize_object_poses: bool = True
    randomization_seed: int | None = 42
    pouring_ball_path: str = str(_ASSET_DIR / "pouring_ball.usd")
    pouring_bowl_path: str = str(_ASSET_DIR / "pouring_bowl.usd")
    pouring_cup_path: str = str(_ASSET_DIR / "pouring_rectangular_cup.usd")
    pouring_cup_holder_path: str = str(_ASSET_DIR / "pouring_rectangular_cup_holder.usd")
    pouring_pad_path: str = str(_ASSET_DIR / "pouring_pad.usd")

    def __post_init__(self) -> None:
        if self.embodiment != "sharpa_panda_right_arm":
            raise ValueError("Panda one-arm pouring requires the 'sharpa_panda_right_arm' embodiment.")
        if self.teleop_device not in (None, "openxr"):
            raise ValueError("Panda one-arm pouring supports only 'openxr' for teleoperation.")
        if self.control_mode not in ("joint", "pose"):
            raise ValueError("Panda one-arm pouring control_mode must be 'joint' or 'pose'.")
        assert math.isfinite(self.episode_length_s) and self.episode_length_s > 0, "episode_length_s must be positive"
        assert self.randomization_seed is None or (
            isinstance(self.randomization_seed, int) and 0 <= self.randomization_seed < 2**63
        ), "randomization_seed must be None or an integer in [0, 2**63)"


@register_environment
class PandaOneArmPouringEnvironment(ArenaEnvironmentFactory[PandaOneArmPouringEnvironmentCfg]):
    """Pour from the original GR1 cup and move the filled bowl using only the right hand."""

    name = "panda_one_arm_pouring"
    _legacy_argparse_cfg_type = PandaOneArmPouringEnvironmentCfg

    def build(self, cfg: PandaOneArmPouringEnvironmentCfg) -> IsaacLabArenaEnvironment:
        import isaaclab.envs.mdp as mdp
        import isaaclab.sim as sim_utils
        from isaaclab.managers import EventTermCfg
        from isaaclab.utils import configclass
        from isaaclab_tasks.contrib.pick_place.pickplace_gr1t2_env_cfg import ObjectTableSceneCfg
        from pxr import Usd

        from isaaclab_arena.assets.object import Object
        from isaaclab_arena.assets.object_type import ObjectType
        from isaaclab_arena.embodiments.sharpa_panda import configure_sharpa_panda_right_arm_env
        from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
        from isaaclab_arena.scene.scene import Scene
        from isaaclab_arena.tasks.single_arm_pouring_task import SingleArmPouringTask
        from isaaclab_arena.utils.pose import Pose
        from isaaclab_arena.utils.usd.helpers import compute_local_bounding_box_from_usd

        asset_paths = {
            "ball": cfg.pouring_ball_path,
            "cup": cfg.pouring_cup_path,
            "cup_holder": cfg.pouring_cup_holder_path,
            "bowl": cfg.pouring_bowl_path,
            "pad": cfg.pouring_pad_path,
        }
        asset_scales = {"ball": BALL_SCALE, "cup": CUP_SCALE, "cup_holder": CUP_HOLDER_SCALE}
        bounds = {}
        centers = {}
        contact_paths = {}
        for name, path in asset_paths.items():
            stage = Usd.Stage.Open(path)
            root = stage.GetDefaultPrim()
            body = _pouring_collision_body(root)
            body_suffix = str(body.GetPath())[len(str(root.GetPath())) :]
            contact_paths[name] = f"{{ENV_REGEX_NS}}/{name.capitalize()}{body_suffix}"
            box = compute_local_bounding_box_from_usd(path, asset_scales.get(name, (1.0, 1.0, 1.0)))
            lo, hi = box.min_point[0].tolist(), box.max_point[0].tolist()
            bounds[name] = (lo, hi)
            centers[name] = tuple((a + b) / 2.0 for a, b in zip(lo, hi, strict=True))

        positions = {}
        for name, (x, y) in (("cup", _CUP_XY), ("cup_holder", _CUP_XY), ("bowl", _BOWL_XY), ("pad", _PAD_XY)):
            # Align the cup and holder cavity centers even for USDs with offset roots.
            cx, cy, _ = centers[name]
            positions[name] = (x - cx, y - cy, TABLE_SURFACE_HEIGHT - bounds[name][0][2])
        ball_lo, ball_hi = bounds["ball"]
        ball_radius = max(hi - lo for lo, hi in zip(ball_lo, ball_hi, strict=True)) / 2.0
        cup_lo, cup_hi = bounds["cup"]
        assert cup_hi[2] - cup_lo[2] > 2.0 * ball_radius, "The ball must fit below the cup rim"
        positions["ball"] = (*_CUP_XY, positions["cup"][2] + centers["cup"][2])

        source_scene = ObjectTableSceneCfg(num_envs=1, env_spacing=2.5, replicate_physics=True)
        table = Object(
            name="packing_table",
            prim_path=source_scene.packing_table.prim_path,
            object_type=ObjectType.BASE,
            spawner_cfg=source_scene.packing_table.spawn.replace(
                func=_spawn_packing_table_without_container, make_uninstanceable=True
            ),
            initial_pose=Pose(
                position_xyz=tuple(source_scene.packing_table.init_state.pos),
                rotation_xyzw=tuple(source_scene.packing_table.init_state.rot),
            ),
        )
        props = []
        for name, path in asset_paths.items():
            addons = {
                "func": _spawn_pouring_ball if name == "ball" else _spawn_pouring_object,
                "make_uninstanceable": True,
                "rigid_props": sim_utils.RigidBodyPropertiesCfg(
                    rigid_body_enabled=True,
                    kinematic_enabled=name in ("pad", "cup_holder"),
                    disable_gravity=name == "cup_holder",
                    solver_position_iteration_count=32,
                    solver_velocity_iteration_count=8,
                ),
                "collision_props": sim_utils.CollisionPropertiesCfg(
                    collision_enabled=True, contact_offset=0.002, rest_offset=0.0
                ),
            }
            if name in ("cup", "bowl"):
                addons["physics_material"] = sim_utils.RigidBodyMaterialCfg(static_friction=1.5, dynamic_friction=1.5)
            elif name == "cup_holder":
                addons["physics_material"] = sim_utils.RigidBodyMaterialCfg(
                    static_friction=0.2, dynamic_friction=0.15, restitution=0.0, friction_combine_mode="min"
                )
            prop = Object(
                name=name,
                prim_path=f"{{ENV_REGEX_NS}}/{name.capitalize()}",
                object_type=ObjectType.RIGID,
                usd_path=path,
                scale=asset_scales.get(name, (1.0, 1.0, 1.0)),
                spawn_cfg_addon=addons,
                initial_pose=Pose(position_xyz=positions[name]),
            )
            prop.disable_reset_pose()
            props.append(prop)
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

        @configclass
        class PouringEventsCfg:
            reset_all = EventTermCfg(
                func=mdp.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True}
            )
            randomize_layout = (
                EventTermCfg(
                    func=_randomize_layout,
                    mode="reset",
                    params={"randomization_seed": cfg.randomization_seed},
                )
                if cfg.randomize_object_poses
                else None
            )

        enable_openxr = cfg.teleop_device == "openxr"
        enable_pose_control = cfg.control_mode == "pose" or enable_openxr
        embodiment = self.asset_registry.get_asset_by_name(cfg.embodiment)(
            enable_cameras=cfg.enable_cameras, enable_openxr=enable_openxr, enable_pose_control=enable_pose_control
        )
        task = SingleArmPouringTask(
            episode_length_s=cfg.episode_length_s,
            enable_pose_control=enable_pose_control,
            contact_paths=contact_paths,
            cup_min_height=positions["cup"][2] + CUP_GRASP_MIN_LIFT,
            bowl_min_height=positions["bowl"][2] + 0.05,
            cup_bottom_offset=(*centers["cup"][:2], cup_lo[2]),
            holder_bottom_offset=(*centers["cup_holder"][:2], bounds["cup_holder"][0][2]),
            ball_in_bowl_params={
                "max_xy_distance": 0.035,
                "min_height": bounds["bowl"][0][2] + ball_radius,
                "max_height": bounds["bowl"][1][2],
                "bowl_center_xy": centers["bowl"][:2],
            },
            bowl_bottom_offset=(*centers["bowl"][:2], bounds["bowl"][0][2]),
            pad_top_offset=(*centers["pad"][:2], bounds["pad"][1][2]),
        )
        task.events_cfg = PouringEventsCfg()
        teleop_device = self.device_registry.get_device_by_name(cfg.teleop_device)() if cfg.teleop_device else None
        return IsaacLabArenaEnvironment(
            name=self.name,
            embodiment=embodiment,
            scene=Scene(assets=[table, *props, ground, light]),
            task=task,
            teleop_device=teleop_device,
            env_cfg_callback=configure_sharpa_panda_right_arm_env,
        )


def _randomize_layout(
    env: ManagerBasedRLEnv, env_ids: torch.Tensor | None, randomization_seed: int | None
) -> None:
    """Apply shared planar motion to the cup assembly and independent XY jitter to the bowl."""
    import torch
    from isaaclab.utils.math import quat_apply, quat_from_euler_xyz

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if len(env_ids) == 0:
        return

    rng = get_layout_rng(env, randomization_seed)
    samples = 2.0 * torch.rand((len(env_ids), 5), generator=rng, device=env.device) - 1.0
    cup_xy_delta = samples[:, :2] * _XY_JITTER
    bowl_xy_delta = samples[:, 2:4] * _XY_JITTER
    yaw = samples[:, 4] * _CUP_YAW_JITTER
    cup_yaw = quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
    # Pivot the assembly around the ball's default center, i.e. the aligned cup and holder cavities.
    pivot_xy = env.scene["ball"].data.default_root_pose.torch[env_ids, :2]
    for name in ("cup", "cup_holder", "ball", "bowl"):
        prop = env.scene[name]
        pose = prop.data.default_root_pose.torch[env_ids].clone()
        if name == "bowl":
            pose[:, :2] += bowl_xy_delta
        else:
            offset = torch.zeros_like(pose[:, :3])
            offset[:, :2] = pose[:, :2] - pivot_xy
            pose[:, :2] = pivot_xy + cup_xy_delta + quat_apply(cup_yaw, offset)[:, :2]
            if name != "ball":
                pose[:, 3:7] = cup_yaw
        pose[:, :3] += env.scene.env_origins[env_ids]
        prop.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
