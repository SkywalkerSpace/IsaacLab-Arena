# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from dataclasses import MISSING

import torch
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import (
    axis_angle_from_quat,
    matrix_from_quat,
    normalize,
    quat_apply_inverse,
    quat_conjugate,
    quat_from_angle_axis,
    quat_mul,
    subtract_frame_transforms,
)

from isaaclab_arena.utils.sharpa_schema import (
    COMMAND_MODE,
    MOVE_ARM,
    MOVE_FINGERS,
    SHARPA_LAYOUT,
    WRIST_VALID,
)


def standardize_quat(q: torch.Tensor) -> torch.Tensor:
    """Choose the XYZW representation with a nonnegative scalar component."""
    return torch.where(q[..., 3:4] < 0, -q, q)


def _limit_norm(value: torch.Tensor, maximum: float) -> torch.Tensor:
    norm = torch.linalg.vector_norm(value, dim=-1, keepdim=True)
    return value * (maximum / norm.clamp_min(maximum))


_IK_DAMPING = 0.04
_LIMIT_MARGIN_RAD = math.radians(3.0)
_POSITION_RECOVERY_THRESHOLD_M = 0.02


def _recover_position_at_joint_limits(
    desired: torch.Tensor,
    position: torch.Tensor,
    limits: torch.Tensor,
    jacobian: torch.Tensor,
    position_error: torch.Tensor,
    moving: torch.Tensor,
) -> torch.Tensor:
    """Recover blocked translation with the remaining joints, allowing some wrist rotation."""
    lower, upper = limits.unbind(dim=-1)
    bounded = desired.clamp(lower, upper)
    blocked = ((bounded <= lower + _LIMIT_MARGIN_RAD) & (bounded <= position)) | (
        (bounded >= upper - _LIMIT_MARGIN_RAD) & (bounded >= position)
    )
    step = bounded - position
    residual = position_error - (jacobian @ step.unsqueeze(-1)).squeeze(-1)
    recover = (
        moving
        & blocked.any(dim=-1)
        & (position_error.norm(dim=-1) > _POSITION_RECOVERY_THRESHOLD_M)
        & (residual.norm(dim=-1) > _POSITION_RECOVERY_THRESHOLD_M)
    )
    if not torch.any(recover):
        return bounded

    # Preserve the pose solution away from the limits. At a limit, spend the remaining freedom
    # on positioning the palm instead of repeatedly asking the saturated joint to move farther.
    free_jacobian = jacobian.masked_fill(blocked.unsqueeze(-2), 0.0)
    jt = free_jacobian.transpose(-1, -2)
    regularizer = _IK_DAMPING**2 * torch.eye(3, device=jacobian.device, dtype=jacobian.dtype)
    correction = jt @ torch.linalg.solve_ex(free_jacobian @ jt + regularizer, residual.unsqueeze(-1)).result
    candidate = (bounded + correction.squeeze(-1)).clamp(lower, upper)
    candidate_residual = position_error - (jacobian @ (candidate - position).unsqueeze(-1)).squeeze(-1)
    improves = candidate_residual.norm(dim=-1) < residual.norm(dim=-1)
    return torch.where((recover & improves).unsqueeze(-1), candidate, bounded)


class SharpaXrAction(ActionTerm):
    """Convert one wrist/finger packet to bounded joint targets for one fixed-base arm."""

    def __init__(self, cfg: SharpaXrActionCfg, env):
        super().__init__(cfg, env)
        if not self._asset.is_fixed_base:
            raise ValueError(f"XR IK requires {cfg.asset_name} to be fixed to the pedestal.")
        self._arm_ids, arm_names = self._asset.find_joints(cfg.arm_joints, preserve_order=True)
        self._finger_ids, finger_names = self._asset.find_joints(cfg.finger_joints, preserve_order=True)
        body_ids, _ = self._asset.find_bodies(cfg.palm_body)
        side = cfg.asset_name.removesuffix("_arm")
        expected_fingers = SHARPA_LAYOUT.robot_joint_names((), (side,))
        if not arm_names or list(arm_names) != list(cfg.arm_joints) or set(self._arm_ids) & set(self._finger_ids):
            raise ValueError(f"Expected arm-only joints {cfg.arm_joints} on {cfg.asset_name}; got {arm_names}.")
        if list(finger_names) != expected_fingers:
            raise ValueError(f"Expected the 22 Sharpa axes in packet order on {cfg.asset_name}.")
        if len(body_ids) != 1 or body_ids[0] == 0:
            raise ValueError(f"Expected one non-root palm link {cfg.palm_body!r} on {cfg.asset_name}.")
        self._palm_id = body_ids[0]
        self._joint_ids = self._arm_ids + self._finger_ids
        self._num_arm = len(self._arm_ids)
        self._arm_columns = torch.tensor(self._arm_ids, dtype=torch.long, device=self.device)
        self._ik = DifferentialIKController(
            DifferentialIKControllerCfg(
                command_type="pose",
                ik_method="dls",
                ik_params={"lambda_val": _IK_DAMPING},
                # Favor reaching the palm position when the requested wrist rotation conflicts with it.
                orientation_weight=0.5,
                joint_limit_avoidance_gain=0.02,
            ),
            self.num_envs,
            self.device,
        )
        arm_limits = self._asset.data.soft_joint_pos_limits.torch[0, self._arm_ids]
        self._ik.set_joint_pos_limits(arm_limits[:, 0], arm_limits[:, 1])
        self._raw_actions = torch.zeros((self.num_envs, SHARPA_LAYOUT.xr_hand_dim), device=self.device)
        self.command_actions = torch.zeros_like(self._raw_actions)
        self._target = torch.zeros((self.num_envs, len(self._joint_ids)), device=self.device)
        self._initialized = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._wrist_tracked = torch.zeros_like(self._initialized)
        self._fingers_tracked = torch.zeros_like(self._initialized)
        self._prev_wrist = torch.zeros_like(self._raw_actions[:, :7])
        self._wrist_ref = torch.zeros_like(self._prev_wrist)
        self._palm_ref = torch.zeros_like(self._prev_wrist)
        self._finger_ref = torch.zeros_like(self._raw_actions[:, SHARPA_LAYOUT.finger_bends])
        self._finger_target_ref = torch.zeros_like(self._finger_ref)
        self._gravity = self._target.new_zeros((self.num_envs, self._num_arm))
        self._workspace_min = self._target.new_tensor(cfg.workspace_min)
        self._workspace_max = self._target.new_tensor(cfg.workspace_max)

    @property
    def action_dim(self) -> int:
        return SHARPA_LAYOUT.xr_hand_dim

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._target

    def reset(self, env_ids=None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._initialized[ids] = False
        self._wrist_tracked[ids] = False
        self._fingers_tracked[ids] = False
        self._raw_actions[ids] = 0.0
        self._gravity[ids] = 0.0

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions
        data = self._asset.data
        # Refresh arm gravity feedforward once per control step, not at every physics substep.
        torch.index_select(data.gravity_compensation_forces.torch, -1, self._arm_columns, out=self._gravity)
        self._gravity.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
        p_W_P = data.body_link_pos_w.torch[:, self._palm_id]
        q_W_P = data.body_link_quat_w.torch[:, self._palm_id]
        initialize = ~self._initialized
        # A replay reset can restore an articulation already posed at the first palm target.
        self._target[initialize] = data.joint_pos.torch[:, self._joint_ids][initialize]
        self._initialized[:] = True

        wrist = actions[:, :7]
        quat_norm = torch.linalg.vector_norm(wrist[:, 3:], dim=-1)
        command = actions[:, WRIST_VALID] == COMMAND_MODE
        flags = actions[:, SHARPA_LAYOUT.finger_valid]
        command_arm = command & ((flags == MOVE_ARM) | (flags == MOVE_ARM + MOVE_FINGERS))
        command_arm &= torch.isfinite(wrist).all(dim=-1) & (quat_norm > 0.5) & (quat_norm < 1.5)
        command_fingers = command & ((flags == MOVE_FINGERS) | (flags == MOVE_ARM + MOVE_FINGERS))
        command_fingers &= torch.isfinite(actions[:, SHARPA_LAYOUT.finger_bends]).all(dim=-1)
        origin_w = self._env.scene.env_origins
        self.command_actions[:, :3] = p_W_P - origin_w
        self.command_actions[:, 3:7] = standardize_quat(q_W_P)
        self.command_actions[:, WRIST_VALID] = COMMAND_MODE
        self.command_actions[:, SHARPA_LAYOUT.finger_bends] = self._target[:, self._num_arm :]
        self.command_actions[:, SHARPA_LAYOUT.finger_valid] = 0.0
        wrist_valid = (
            (actions[:, WRIST_VALID] == 1.0)
            & torch.isfinite(wrist).all(dim=-1)
            & (quat_norm > 0.5)
            & (quat_norm < 1.5)
        )
        wrist = torch.where(wrist_valid[:, None], wrist, 0.0)
        q_W_X = normalize(wrist[:, 3:])
        # Reject a discontinuity, including a headset recenter. q and -q represent the same orientation.
        position_jump = torch.linalg.vector_norm(wrist[:, :3] - self._prev_wrist[:, :3], dim=-1) > 0.15
        rotation_jump = (q_W_X * self._prev_wrist[:, 3:]).sum(dim=-1).abs() < math.cos(0.9 / 2)
        wrist_valid &= ~(self._wrist_tracked & (position_jump | rotation_jump))
        rebase = wrist_valid & ~self._wrist_tracked
        self._wrist_ref[rebase] = torch.cat((wrist[:, :3], q_W_X), dim=-1)[rebase]
        self._palm_ref[rebase] = torch.cat((p_W_P, q_W_P), dim=-1)[rebase]
        arm_moving = wrist_valid & self._wrist_tracked
        self._prev_wrist[:, :3] = wrist[:, :3]
        self._prev_wrist[:, 3:] = q_W_X
        self._wrist_tracked[:] = wrist_valid
        moving = arm_moving | command_arm
        if torch.any(moving):
            # X = tracked XR wrist, P = robot palm, W = world, B = this arm's base.
            displacement = self.cfg.translation_scale * (wrist[:, :3] - self._wrist_ref[:, :3])
            p_goal = torch.where(command_arm[:, None], actions[:, :3] + origin_w, self._palm_ref[:, :3] + displacement)
            q_delta = quat_mul(q_W_X, quat_conjugate(self._wrist_ref[:, 3:]))
            q_goal = torch.where(
                command_arm[:, None], normalize(actions[:, 3:7]), quat_mul(q_delta, self._palm_ref[:, 3:])
            )
            self._update_arm(moving, p_goal, q_goal, p_W_P, q_W_P)
        self._update_fingers(actions, wrist_valid, command_fingers)

    def _update_arm(self, moving, p_goal, q_goal, p_W_P, q_W_P) -> None:
        data = self._asset.data
        origin_w = self._env.scene.env_origins
        p_goal_e = (p_goal - origin_w).clamp(self._workspace_min, self._workspace_max)
        self.command_actions[moving, :3] = p_goal_e[moving]
        self.command_actions[moving, 3:7] = standardize_quat(q_goal[moving])
        self.command_actions[moving, SHARPA_LAYOUT.finger_valid] += MOVE_ARM
        p_goal = p_W_P + _limit_norm(p_goal_e + origin_w - p_W_P, self.cfg.max_position_error_m)
        rotation_error = axis_angle_from_quat(quat_mul(q_goal, quat_conjugate(q_W_P)))
        rotation_error = _limit_norm(rotation_error, self.cfg.max_rotation_error_rad)
        q_goal = quat_mul(quat_from_angle_axis(rotation_error.norm(dim=-1), rotation_error), q_W_P)
        # Invalid rows still go through the batched solver; send the current pose for those rows.
        p_goal = torch.where(moving[:, None], p_goal, p_W_P)
        q_goal = torch.where(moving[:, None], q_goal, q_W_P)
        p_W_B, q_W_B = data.root_link_pos_w.torch, data.root_link_quat_w.torch
        p_B_P, q_B_P = subtract_frame_transforms(p_W_B, q_W_B, p_W_P, q_W_P)
        p_B_goal = quat_apply_inverse(q_W_B, p_goal - p_W_B)
        q_B_goal = quat_mul(quat_conjugate(q_W_B), q_goal)
        self._ik.set_command(torch.cat((p_B_goal, q_B_goal), dim=-1))

        # Fixed-base Jacobians omit the root link; select only the seven arm joints.
        jac_w = data.body_link_jacobian_w.torch[:, self._palm_id - 1].index_select(-1, self._arm_columns)
        R_B_W = matrix_from_quat(quat_conjugate(q_W_B))
        jac_b = torch.cat((R_B_W @ jac_w[:, :3], R_B_W @ jac_w[:, 3:]), dim=1)
        position = data.joint_pos.torch[:, self._arm_ids]
        desired = self._ik.compute(p_B_P, q_B_P, jac_b, position)
        limits = data.soft_joint_pos_limits.torch[:, self._arm_ids]
        desired = _recover_position_at_joint_limits(desired, position, limits, jac_b[:, :3], p_B_goal - p_B_P, moving)
        self._slew_target(
            self._target[:, : self._num_arm],
            desired,
            limits,
            moving,
            self.cfg.arm_speed_rad_s,
            coordinated=True,
        )

    def _update_fingers(self, actions: torch.Tensor, wrist_valid: torch.Tensor, command_fingers: torch.Tensor) -> None:
        bends = actions[:, SHARPA_LAYOUT.finger_bends]
        valid = wrist_valid & (actions[:, SHARPA_LAYOUT.finger_valid] == 1.0) & torch.isfinite(bends).all(dim=-1)
        target = self._target[:, self._num_arm :]
        rebase = valid & ~self._fingers_tracked
        self._finger_ref[rebase] = bends[rebase]
        self._finger_target_ref[rebase] = target[rebase]
        moving = (valid & self._fingers_tracked) | command_fingers
        desired = torch.where(command_fingers[:, None], bends, self._finger_target_ref + (bends - self._finger_ref))
        limits = self._asset.data.joint_pos_limits.torch[:, self._finger_ids]
        # Permit calibrated zero, including joints whose hard lower limit is exactly zero.
        self.command_actions[moving, SHARPA_LAYOUT.finger_bends] = desired.clamp(limits[..., 0], limits[..., 1])[moving]
        self.command_actions[moving, SHARPA_LAYOUT.finger_valid] += MOVE_FINGERS
        self._slew_target(target, desired, limits, moving, self.cfg.finger_speed_rad_s)
        self._fingers_tracked[:] = valid

    def _slew_target(self, target, desired, limits, moving, speed_rad_s: float, *, coordinated: bool = False) -> None:
        bounded = desired.clamp(limits[..., 0], limits[..., 1])
        step = speed_rad_s * self._env.step_dt
        update = bounded - target
        if coordinated:
            # Keep the direction of the joint-space IK update when limiting the arm's speed.
            update = update * (step / update.abs().amax(dim=-1, keepdim=True).clamp_min(step))
        else:
            update = update.clamp(-step, step)
        target += torch.where(moving[:, None] & torch.isfinite(update), update, 0.0)

    def apply_actions(self) -> None:
        self._asset.set_joint_position_target_index(target=self._target, joint_ids=self._joint_ids)
        self._asset.set_joint_effort_target_index(target=self._gravity, joint_ids=self._arm_ids)


@configclass
class SharpaXrActionCfg(ActionTermCfg):
    class_type: type[ActionTerm] = SharpaXrAction
    arm_joints: list[str] = MISSING
    finger_joints: list[str] = MISSING
    palm_body: str = MISSING
    workspace_min: tuple[float, float, float] = MISSING
    """Lower XYZ palm goal bounds in the environment frame, in meters."""
    workspace_max: tuple[float, float, float] = MISSING
    """Upper XYZ palm goal bounds in the environment frame, in meters."""
    arm_speed_rad_s: float = 16.0
    """Maximum commanded angular rate per arm joint, in radians per second."""
    finger_speed_rad_s: float = 16.0
    """Maximum commanded angular rate per finger joint, in radians per second."""
    max_position_error_m: float = 0.11
    """Maximum palm position correction passed to IK per control step, in meters."""
    max_rotation_error_rad: float = 0.60
    """Maximum palm orientation correction passed to IK per control step, in radians."""
    translation_scale: float = 1.0
    """Robot palm displacement per meter of tracked wrist displacement."""
