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
from isaaclab_arena.utils.sharpa_schema import PANDA_ARM_JOINT_NAMES

if TYPE_CHECKING:
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import IsaacLabArenaManagerBasedRLEnvCfg


_ASSET_DIR = Path(__file__).resolve().parents[1] / "assets" / "usd"
TABLE_SURFACE_HEIGHT = 1.0
ENABLE_FRONT_CAM = True  # Set to False to omit the front camera while keeping the other cameras.
SPAWN_CLEARANCE = 0.000
OBJ0_POSITION_XY = (-0.15, 0.55)
OBJ1_POSITION_XY = (0.15, 0.55)
POT_POSITION_XY = (0.0, 0.30)
OBJ0_SCALE = (1.0, 1.0, 1.0)
OBJ1_SCALE = (1.0, 1.0, 1.0)
POT_SCALE = (1.5, 1.5, 1.0)


# Enable for joint-mode evaluation against the Panda replay checkpoint. Set to False for the original home pose.
USE_TRAINING_START_POSE = False
# Pre-action observation.state from the first frame of all 92 Panda replay episodes, in radians (J1–J7).
_TRAINING_START_ARM_RAD = {
    "left": (0.21778296, 1.39148676, -1.38032401, -2.16381645, -2.89622307, 2.31985879, 0.95676756),
    "right": (-0.21795264, 1.39241469, 1.38053775, -2.16376543, 2.89616871, 2.32003069, 1.66032434),
}


@dataclass
class PandaTwoArmLiftTrayEnvironmentCfg(ArenaEnvironmentCfg):
    """Configure lift-tray for two fixed-base Franka Panda arms with Sharpa hands."""

    _required_embodiment: ClassVar[str] = "sharpa_panda"
    embodiment: str = _required_embodiment
    teleop_device: str | None = None
    control_mode: str = "joint"
    """Use 'pose' for XR recording, replay and Mimic, or 'joint' for absolute joint target rollout."""
    episode_length_s: float = 10.0
    pickup_height: float = 0.05
    """Raise each object by this much above its spawn height to end the pickup subtask [m]."""
    randomize_object_poses: bool = True
    """Randomize object poses and whether the two pickup objects swap slots on reset."""
    randomization_seed: int | None = 42
    """Layout seed, independent of Arena's seed. None samples a fresh seed on launch."""
    lift_tray_obj0_path: str = str(_ASSET_DIR / "lift_tray_obj0.usd")
    lift_tray_obj1_path: str = str(_ASSET_DIR / "lift_tray_obj1.usd")
    lift_tray_pot_path: str = str(_ASSET_DIR / "lift_tray_pot.usd")
    success_max_xy_distance: float = 0.10
    success_max_height_difference: float = 0.13
    """Pot-frame Z limit [m]: 0.03 m floor + 0.06 m lower cube + 0.03 m upper half-cube + 0.01 m margin."""
    success_max_speed: float = 0.20
    """Per-axis limit on object velocity relative to the pot [m/s and rad/s]."""
    success_consecutive_steps: int = 5
    """Consecutive control steps for which both objects must satisfy the placement check."""
    pot_lift_height: float = 0.03
    """Required pot lift above its initial root height for task success [m]."""
    obj0_reference_offset: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    obj1_reference_offset: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    pot_reference_offset: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])

    def __post_init__(self) -> None:
        if self.embodiment != self._required_embodiment:
            raise ValueError(f"This task requires the {self._required_embodiment!r} embodiment; got {self.embodiment!r}.")
        if self.teleop_device not in (None, "openxr"):
            raise ValueError("Sharpa lift-tray supports only 'openxr' for teleoperation.")
        if self.control_mode not in ("joint", "pose"):
            raise ValueError("Sharpa lift-tray control_mode must be 'joint' or 'pose'.")
        assert self.randomization_seed is None or (
            isinstance(self.randomization_seed, int) and 0 <= self.randomization_seed < 2**63
        ), "randomization_seed must be None or an integer in [0, 2**63)"
        for name in (
            "episode_length_s",
            "success_max_xy_distance",
            "success_max_height_difference",
            "success_max_speed",
            "pot_lift_height",
            "pickup_height",
        ):
            value = getattr(self, name)
            assert math.isfinite(value) and value > 0, f"{name} must be finite and positive"
        assert (
            isinstance(self.success_consecutive_steps, int)
            and not isinstance(self.success_consecutive_steps, bool)
            and self.success_consecutive_steps > 0
        ), "success_consecutive_steps must be a positive integer"
        for name in ("obj0_reference_offset", "obj1_reference_offset", "pot_reference_offset"):
            offset = getattr(self, name)
            assert len(offset) == 3 and all(math.isfinite(value) for value in offset), (
                f"{name} must contain three finite coordinates"
            )


def _configure_lift_tray(env_cfg: IsaacLabArenaManagerBasedRLEnvCfg) -> IsaacLabArenaManagerBasedRLEnvCfg:
    from isaaclab_arena.environments.isaaclab_arena_manager_based_env_cfg import set_control_rate_50hz

    from isaaclab_arena.utils.sharpa_schema import CAMERA_VIDEO_KEYS

    image_obs_list = [name for name in CAMERA_VIDEO_KEYS if getattr(env_cfg.scene, name, None) is not None]
    if image_obs_list:
        env_cfg.image_obs_list = image_obs_list
    if hasattr(env_cfg.actions, "left_hand_tracking"):
        from isaaclab_arena.embodiments.sharpa_mimic import SharpaDemoRecorderCfg

        env_cfg.demo_recorder_config = SharpaDemoRecorderCfg()
        if not image_obs_list:
            env_cfg.demo_recorder_config.record_pre_step_flat_camera_observations = None
    env_cfg = set_control_rate_50hz(env_cfg)
    # Render once per control step, after its last physics substep.
    env_cfg.sim.render_interval = env_cfg.decimation
    # Refresh RTX camera frames before returning observations from a reset.
    env_cfg.num_rerenders_on_reset = max(1, env_cfg.num_rerenders_on_reset)
    return env_cfg


@register_environment
class PandaTwoArmLiftTrayEnvironment(ArenaEnvironmentFactory[PandaTwoArmLiftTrayEnvironmentCfg]):
    """Put both objects into the tray using the two independent Panda arms."""

    name = "panda_two_arm_lift_tray"
    _legacy_argparse_cfg_type = PandaTwoArmLiftTrayEnvironmentCfg

    @staticmethod
    def _palm_prim_path(side: str) -> str:
        # The imported Panda USD stores each hand link directly under its articulation.
        return f"{{ENV_REGEX_NS}}/{side.title()}Arm/{side}_hand_C_MC"

    def build(
        self, cfg: PandaTwoArmLiftTrayEnvironmentCfg, *, use_training_start_pose: bool | None = None
    ) -> IsaacLabArenaEnvironment:
        """Build lift-tray, optionally overriding the module's joint-mode start pose setting."""
        import isaaclab.envs.mdp as mdp
        import isaaclab.sim as sim_utils
        # import isaaclab.utils.math as pose_utils  # Used by the disabled tray-lift stage.
        from isaaclab.envs.mimic_env_cfg import MimicEnvCfg, SubTaskConfig

        # from isaaclab.envs.mimic_env_cfg import (
        #     SubTaskConstraintConfig,
        #     SubTaskConstraintCoordinationScheme,
        #     SubTaskConstraintType,
        # )
        from isaaclab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
        from isaaclab.managers import TerminationTermCfg as DoneTerm
        from isaaclab.scene import InteractiveSceneCfg
        from isaaclab.sensors import CameraCfg
        from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
        from isaaclab.utils.configclass import configclass

        from isaaclab_arena.assets.object import Object
        from isaaclab_arena.assets.object_type import ObjectType
        from isaaclab_arena.embodiments.common.arm_mode import ArmMode
        from isaaclab_arena.embodiments.sharpa_mimic import palm_pose
        from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
        from isaaclab_arena.progress_tracking.completion_criteria import CompletionCriteria
        from isaaclab_arena.scene.scene import Scene
        from isaaclab_arena.tasks.common.mimic_default_params import MIMIC_DATAGEN_CONFIG_DEFAULTS
        from isaaclab_arena.tasks.goal_pose_task import GoalPoseTask
        from isaaclab_arena.tasks.predicates.temporal import TrueForConsecutiveStepsCfg
        from isaaclab_arena.tasks.task_termination_cfg import TaskTerminationCfg
        from isaaclab_arena.utils.cameras import ArenaCameraCfg
        from isaaclab_arena.utils.configclass import combine_configclass_instances
        from isaaclab_arena.utils.pose import Pose
        from isaaclab_arena.utils.sharpa_schema import TRACKED_FINGER_JOINT_SUFFIXES
        from isaaclab_arena.utils.usd.helpers import compute_local_bounding_box_from_usd

        # Share only the existing tray layout and robot-independent task terms, not GR1 robot configs.
        from isaaclab_arena_environments.gr1_two_arm_lift_tray_environment import (
            _object_lifted,
            _objects_in_pot,
            _reset_tray_objects,
            _spawn_packing_table_without_container,
        )
        from isaaclab_arena_environments.mdp.gr1_layout import reset_object_pose

        table = Object(
            name="packing_table",
            prim_path="{ENV_REGEX_NS}/PackingTable",
            object_type=ObjectType.BASE,
            spawner_cfg=sim_utils.UsdFileCfg(
                func=_spawn_packing_table_without_container,
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/PackingTable/packing_table.usd",
                make_uninstanceable=True,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            ),
            initial_pose=Pose(position_xyz=(0.0, 0.55, 0.0)),
        )
        tray_assets = {}
        for name, prim_name, path, scale, xy in (
            ("obj0", "Obj0", cfg.lift_tray_obj0_path, OBJ0_SCALE, OBJ0_POSITION_XY),
            ("obj1", "Obj1", cfg.lift_tray_obj1_path, OBJ1_SCALE, OBJ1_POSITION_XY),
            ("pot", "Pot", cfg.lift_tray_pot_path, POT_SCALE, POT_POSITION_XY),
        ):
            box = compute_local_bounding_box_from_usd(path, scale)
            z = TABLE_SURFACE_HEIGHT + SPAWN_CLEARANCE - box.min_point[0, 2].item()
            yaw = math.pi / 2 if name == "pot" else 0.0
            obj = Object(
                name=name,
                prim_path=f"{{ENV_REGEX_NS}}/{prim_name}",
                object_type=ObjectType.RIGID,
                spawner_cfg=sim_utils.UsdFileCfg(
                    usd_path=path,
                    scale=scale,
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                    mass_props=sim_utils.MassPropertiesCfg(mass=0.2) if name != "pot" else None,
                    physics_material=(
                        sim_utils.RigidBodyMaterialCfg(static_friction=1.5, dynamic_friction=1.5)
                        if name != "pot"
                        else None
                    ),
                ),
                initial_pose=Pose(
                    position_xyz=(*xy, z), rotation_xyzw=(0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))
                ),
            )
            # The task events below reset these assets, including the optional randomized poses.
            obj.disable_reset_pose()
            tray_assets[name] = obj
        pot = tray_assets["pot"]
        # minimum_pot_height = pot.get_initial_pose().position_xyz[2] + cfg.pot_lift_height
        pose_control = cfg.control_mode == "pose" or cfg.teleop_device == "openxr"
        containment_params = {
            "obj0_cfg": SceneEntityCfg("obj0"),
            "obj1_cfg": SceneEntityCfg("obj1"),
            "pot_cfg": SceneEntityCfg("pot"),
            "max_xy_distance": cfg.success_max_xy_distance,
            "max_height_difference": cfg.success_max_height_difference,
            "max_speed": cfg.success_max_speed,
            "obj0_reference_offset": tuple(cfg.obj0_reference_offset),
            "obj1_reference_offset": tuple(cfg.obj1_reference_offset),
            "pot_reference_offset": tuple(cfg.pot_reference_offset),
        }

        def palm_obs(side):
            return ObservationTermCfg(
                func=palm_pose,
                params={"asset_cfg": SceneEntityCfg(f"{side}_arm", body_names=[f"{side}_hand_C_MC"])},
            )

        def fingers_obs(side):
            return ObservationTermCfg(
                func=mdp.joint_pos,
                params={"asset_cfg": SceneEntityCfg(
                    f"{side}_arm",
                    joint_names=[f"{side}_{suffix}" for suffix in TRACKED_FINGER_JOINT_SUFFIXES],
                    preserve_order=True,
                )},
            )

        def pickup_obs(name):
            return ObservationTermCfg(
                func=_object_lifted,
                params={
                    "object_cfg": SceneEntityCfg(name),
                    "min_height": tray_assets[name].get_initial_pose().position_xyz[2] + cfg.pickup_height,
                },
            )

        @configclass
        class LiftTraySubtaskTermsCfg(ObservationGroupCfg):
            obj0_lifted = pickup_obs("obj0")
            obj1_lifted = pickup_obs("obj1")
            # Only needed to split placement from the disabled tray-lift stage.
            # objects_placed = ObservationTermCfg(func=_objects_in_pot, params=containment_params)
            concatenate_terms = False
            enable_corruption = False

        @configclass
        class LiftTrayObservationsCfg:
            subtask_terms: LiftTraySubtaskTermsCfg = LiftTraySubtaskTermsCfg()

        @configclass
        class LiftTrayEventsCfg:
            reset_all = EventTermCfg(
                func=mdp.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True}
            )
            reset_objects = EventTermCfg(
                func=_reset_tray_objects,
                mode="reset",
                params={
                    "pose_range": (
                        {"x": (-0.05, 0.05), "y": (0.0, 0.05), "yaw": (-1.57079, 1.57079)}
                        if cfg.randomize_object_poses
                        else {}
                    ),
                    "randomization_seed": cfg.randomization_seed,
                },
            )
            reset_pot = EventTermCfg(
                func=reset_object_pose,
                mode="reset",
                params={
                    "pose_range": (
                        {"x": (-0.05, 0.05), "y": (0.0, 0.05), "yaw": (-math.pi / 9, math.pi / 9)}
                        if cfg.randomize_object_poses
                        else {}
                    ),
                    "randomization_seed": cfg.randomization_seed,
                    "asset_cfg": SceneEntityCfg("pot"),
                },
            )

        @configclass
        class LiftTrayPolicyCfg(ObservationGroupCfg):
            left_palm_pose = palm_obs("left")
            left_hand = fingers_obs("left")
            right_palm_pose = palm_obs("right")
            right_hand = fingers_obs("right")
            obj0_pos = ObservationTermCfg(func=mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("obj0")})
            obj0_rot = ObservationTermCfg(func=mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("obj0")})
            obj1_pos = ObservationTermCfg(func=mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("obj1")})
            obj1_rot = ObservationTermCfg(func=mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("obj1")})
            pot_pos = ObservationTermCfg(func=mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("pot")})
            pot_rot = ObservationTermCfg(func=mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("pot")})
            concatenate_terms = False
            enable_corruption = False

        def wrist_camera(side: str) -> CameraCfg:
            # Aim the ROS optical axis (+Z) 55 degrees toward -X to frame the palm and fingers.
            half_tilt = math.radians(55.0) / 2
            s, c = math.sin(half_tilt), math.cos(half_tilt)
            # Keep the same optical direction on both sides, with a 180-degree roll on the right.
            rotation_xyzw = (0.0, -s, 0.0, c) if side == "left" else (-s, 0.0, c, 0.0)
            return CameraCfg(
                prim_path=f"{self._palm_prim_path(side)}/{side.title()}WristCam",
                height=512,
                width=512,
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=18.15, clipping_range=(0.025, 2.0)),
                offset=CameraCfg.OffsetCfg(
                    # Back the camera away along its optical axis to keep more of the hand in frame.
                    pos=(0.20, 0.0, -0.060),
                    rot=rotation_xyzw,
                    convention="ros",
                ),
            )

        @configclass
        class LiftTrayCameraCfg(ArenaCameraCfg):
            robot_pov_cam = CameraCfg(
                prim_path="{ENV_REGEX_NS}/RobotPovCam",
                height=512,
                width=512,
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=18.15, clipping_range=(0.05, 5.0)),
                offset=CameraCfg.OffsetCfg(
                    # Match the GR1 lift-tray POV's roughly 67-degree downward pitch.
                    # Move the fixed Sharpa view forward so its +Y sightline hits the work area.
                    pos=(0.0, 0.12, 1.65),
                    rot=(-0.39027839, 0.39027839, 0.58964632, 0.58964632),  # XYZW
                    convention="world",
                ),
            )
            left_wrist_cam = wrist_camera("left")
            right_wrist_cam = wrist_camera("right")
            if ENABLE_FRONT_CAM:
                front_cam = CameraCfg(
                    prim_path="{ENV_REGEX_NS}/FrontCam",
                    height=512,
                    width=512,
                    data_types=["rgb"],
                    spawn=sim_utils.PinholeCameraCfg(focal_length=18.15, clipping_range=(0.05, 5.0)),
                    offset=CameraCfg.OffsetCfg(
                        # Match GR1's tabletop clearance and pitch, centered between the Sharpa arms.
                        pos=(0.0, 1.20, TABLE_SURFACE_HEIGHT + 0.35),
                        rot=(0.0922959556, 0.0922959556, -0.7010573846, 0.7010573846),
                        convention="world",
                    ),
                )

        class LiftTrayCompletionCriteria(CompletionCriteria):
            def __post_init__(self):
                # Keep derived predicate tuples out of Hydra's serialized config.
                self.logical = CompletionCriteria(**vars(self)).logical

            @property
            def canonical_predicate_sequences(self):
                return CompletionCriteria(**vars(self)).canonical_predicate_sequences

        class TwoArmLiftTrayTask(GoalPoseTask):
            def get_observation_cfg(self):
                return LiftTrayObservationsCfg()

            def get_termination_cfg(self) -> TaskTerminationCfg:
                success = TrueForConsecutiveStepsCfg(
                    predicate=DoneTerm(
                        func=_objects_in_pot,
                        params={
                            **containment_params,
                            # "min_pot_height": minimum_pot_height,
                        },
                    ),
                    required_steps=cfg.success_consecutive_steps,
                )
                failures = {}
                for name in tray_assets:
                    failures[f"{name}_dropping"] = DoneTerm(
                        func=mdp.root_height_below_minimum,
                        params={"minimum_height": 0.5, "asset_cfg": SceneEntityCfg(name)},
                    )
                return TaskTerminationCfg(
                    timeout_s=self.episode_length_s,
                    success=[LiftTrayCompletionCriteria(name="lift_tray", predicate_sequence=[success])],
                    failures=failures,
                )

            def get_mimic_env_cfg(self, arm_mode: ArmMode):
                if arm_mode != ArmMode.DUAL_ARM or not pose_control:
                    raise ValueError("Sharpa lift-tray Mimic requires two arms and --control_mode pose.")
                # Compatibility helper for the disabled tray-lift TRANSFORM constraint.
                # if not hasattr(pose_utils, "get_delta_object_pose"):
                #     pose_utils.get_delta_object_pose = lambda cur_obj_pose, src_obj_pose: pose_utils.pose_in_A_to_pose_in_B(
                #         pose_in_A=pose_utils.pose_inv(src_obj_pose), pose_A_in_B=cur_obj_pose
                #     )
                mimic = MimicEnvCfg()
                mimic.datagen_config.name = f"{self.name}_D0"
                for key, value in MIMIC_DATAGEN_CONFIG_DEFAULTS.items():
                    setattr(mimic.datagen_config, key, value)
                for side, obj in (("left", "obj0"), ("right", "obj1")):
                    subtasks = (
                        (obj, f"{obj}_lifted", 0),
                        ("pot", None, 3),  # Placement is now the final segment and runs to the end of the demo.
                        # To re-enable tray lifting, replace the line above with these two stages:
                        # ("pot", "objects_placed", 3),
                        # ("pot", None, 3),
                    )
                    mimic.subtask_configs[side] = [
                        SubTaskConfig(
                            object_ref=ref,
                            subtask_term_signal=signal,
                            subtask_term_offset_range=(0, 0),
                            selection_strategy="nearest_neighbor_object",
                            selection_strategy_kwargs={"nn_k": 3},
                            action_noise=0.003,
                            num_interpolation_steps=steps,
                            num_fixed_steps=0,
                            apply_noise_during_interpolation=False,
                        )
                        for ref, signal, steps in subtasks
                    ]
                # Synchronize the disabled tray-lift stage across both arms.
                # mimic.task_constraint_configs = [
                #     SubTaskConstraintConfig(
                #         eef_subtask_constraint_tuple=[("left", 2), ("right", 2)],
                #         constraint_type=SubTaskConstraintType.COORDINATION,
                #         coordination_scheme=SubTaskConstraintCoordinationScheme.TRANSFORM,
                #         coordination_synchronize_start=True,
                #     )
                # ]
                return mimic

        embodiment = self.asset_registry.get_asset_by_name(cfg.embodiment)(
            enable_cameras=cfg.enable_cameras,
            enable_openxr=cfg.teleop_device == "openxr",
            enable_pose_control=pose_control,
        )
        teleop_device = self.device_registry.get_device_by_name(cfg.teleop_device)() if cfg.teleop_device else None
        embodiment.observation_config.policy = combine_configclass_instances(
            "SharpaLiftTrayPolicyCfg",
            embodiment.observation_config.policy,
            LiftTrayPolicyCfg(),
            bases=(ObservationGroupCfg,),
        )
        embodiment.camera_config = LiftTrayCameraCfg()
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
        task = TwoArmLiftTrayTask(object=pot, episode_length_s=cfg.episode_length_s)
        task.task_description = (
            "Independently pick up and place obj0 with the left hand and obj1 with the right hand into the pot, "
            "in either order or simultaneously."
            # " Then lift the pot with both hands."
        )
        task.scene_config = InteractiveSceneCfg(num_envs=1, env_spacing=2.5, replicate_physics=True)
        task.events_cfg = LiftTrayEventsCfg()
        arena = IsaacLabArenaEnvironment(
            name=self.name,
            embodiment=embodiment,
            scene=Scene(assets=[table, *tray_assets.values(), ground, light]),
            task=task,
            teleop_device=teleop_device,
            env_cfg_callback=_configure_lift_tray,
        )
        if use_training_start_pose is None:
            use_training_start_pose = USE_TRAINING_START_POSE
        if use_training_start_pose and cfg.control_mode == "joint" and cfg.teleop_device is None:
            assert arena.embodiment is not None
            scene_cfg = arena.embodiment.scene_config
            for side, arm_cfg in (("left", scene_cfg.left_arm), ("right", scene_cfg.right_arm)):
                arm_cfg.init_state.joint_pos = arm_cfg.init_state.joint_pos | dict(
                    zip(PANDA_ARM_JOINT_NAMES, _TRAINING_START_ARM_RAD[side], strict=True)
                )
        return arena
