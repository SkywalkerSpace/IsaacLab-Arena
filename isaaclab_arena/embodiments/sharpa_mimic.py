# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence

import isaaclab.utils.math as pose_utils
import torch
from isaaclab.managers import RecorderTerm, RecorderTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from isaaclab_arena.embodiments.sharpa_xr_action import standardize_quat
from isaaclab_arena.environments.isaaclab_arena_manager_based_env import IsaacLabArenaManagerBasedRLMimicEnv
from isaaclab_arena.terms.recorders import ArenaEnvRecorderManagerCfg
from isaaclab_arena.utils.sharpa_schema import (
    COMMAND_MODE,
    MOVE_ARM,
    MOVE_FINGERS,
    RIGHT_ARM_SIDES,
    SHARPA_LAYOUT,
    SIDES,
    WRIST_VALID,
)


def palm_pose(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Observe the palm as env-local position [m] and standardized XYZW orientation."""
    robot = env.scene[asset_cfg.name]
    (body_id,) = asset_cfg.body_ids
    p = robot.data.body_link_pos_w.torch[:, body_id] - env.scene.env_origins
    q = robot.data.body_link_quat_w.torch[:, body_id]
    return torch.cat((p, standardize_quat(q)), dim=-1)


def pack_command(pose: torch.Tensor, fingers: torch.Tensor) -> torch.Tensor:
    """Pack an absolute palm and finger command in the env's per-hand action format."""
    mode = torch.full_like(pose[..., :1], COMMAND_MODE)
    move_all = torch.full_like(mode, MOVE_ARM + MOVE_FINGERS)
    q = standardize_quat(pose_utils.normalize(pose[..., 3:7]))
    return torch.cat((pose[..., :3], q, mode, fingers, move_all), dim=-1)


class SharpaCommandRecorder(RecorderTerm):
    """Record robot commands after XR calibration and before physics, instead of the headset inputs."""

    def record_pre_step(self):
        manager = self._env.action_manager
        return "actions", torch.cat([manager.get_term(name).command_actions for name in manager.active_terms], dim=-1)


@configclass
class SharpaCommandRecorderCfg(RecorderTermCfg):
    class_type: type[RecorderTerm] = SharpaCommandRecorder


@configclass
class SharpaDemoRecorderCfg(ArenaEnvRecorderManagerCfg):
    record_pre_step_actions = SharpaCommandRecorderCfg()


class _SharpaMimicEnv(IsaacLabArenaManagerBasedRLMimicEnv):
    """Shared conversion between Mimic poses and absolute XR replay commands."""

    eef_names: tuple[str, ...]
    """End-effector names in the order used by the action space."""

    def get_robot_eef_pose(self, eef_name: str, env_ids: Sequence[int] | None = None) -> torch.Tensor:
        if eef_name not in self.eef_names:
            raise ValueError(f"Expected a Sharpa end effector in {self.eef_names}, got {eef_name!r}.")
        ids = slice(None) if env_ids is None else env_ids
        pose = self.obs_buf["policy"][f"{eef_name}_palm_pose"][ids, :]
        return pose_utils.make_pose(pose[..., :3], pose_utils.matrix_from_quat(pose[..., 3:7]))

    def target_eef_pose_to_action(
        self,
        target_eef_pose_dict: dict,
        gripper_action_dict: dict,
        action_noise_dict: dict | None = None,
        env_id: int = 0,
    ) -> torch.Tensor:
        hands = []
        for side in self.eef_names:
            p, matrix = pose_utils.unmake_pose(target_eef_pose_dict[side])
            if action_noise_dict is not None:
                p = p + action_noise_dict[side] * torch.randn_like(p)
            q = pose_utils.quat_from_matrix(matrix)
            fingers = gripper_action_dict[side]
            if fingers.shape[-1] != len(SHARPA_LAYOUT.hand_joint_suffixes):
                raise ValueError(f"Unexpected {side} hand width. Use demos recorded with 22 hand axes.")
            hands.append(pack_command(torch.cat((p, q), dim=-1), fingers))
        return torch.cat(hands, dim=-1)

    def action_to_target_eef_pose(self, action: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            side: pose_utils.make_pose(hand[..., :3], pose_utils.matrix_from_quat(hand[..., 3:7]))
            for side, hand in self._split_commands(action).items()
        }

    def actions_to_gripper_actions(self, actions: torch.Tensor) -> dict[str, torch.Tensor]:
        finger_bends = SHARPA_LAYOUT.finger_bends
        return {side: hand[..., finger_bends] for side, hand in self._split_commands(actions).items()}

    @classmethod
    def _split_commands(cls, actions: torch.Tensor) -> dict[str, torch.Tensor]:
        hand_dim = SHARPA_LAYOUT.xr_hand_dim
        action_dim = len(cls.eef_names) * hand_dim
        if actions.shape[-1] != action_dim:
            raise ValueError(
                f"Expected a {action_dim}-value Sharpa pose action. "
                "Use --control_mode pose and demos recorded with 22 hand axes."
            )
        hands = actions.split(hand_dim, dim=-1)
        if not all(torch.all(hand[..., WRIST_VALID] == COMMAND_MODE) for hand in hands):
            raise ValueError(
                "Mimic requires robot-frame commands. Re-record old raw XR demos with SharpaDemoRecorderCfg."
            )
        return dict(zip(cls.eef_names, hands, strict=True))

    def get_subtask_term_signals(self, env_ids: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        ids = slice(None) if env_ids is None else env_ids
        return {name: value[ids, ...] for name, value in self.obs_buf["subtask_terms"].items()}


class SharpaMimicEnv(_SharpaMimicEnv):
    """Mimic adapter for two Sharpa hands using absolute palm commands."""

    eef_names = SIDES


class SharpaRightMimicEnv(_SharpaMimicEnv):
    """Mimic adapter for a single right Sharpa hand using absolute palm commands."""

    eef_names = RIGHT_ARM_SIDES
