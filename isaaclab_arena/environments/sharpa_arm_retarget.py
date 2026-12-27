# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Retarget absolute right Sharpa commands without transferring robot joint state."""

from __future__ import annotations

import json
import math

import numpy as np

from isaaclab_arena.utils.sharpa_schema import (
    COMMAND_MODE,
    FINGERS_VALID,
    HAND_ACTION_DIM,
    MOVE_ARM,
    MOVE_FINGERS,
    POSE_DIM,
    RIGHT_ARM_JOINT_NAMES_BY_EMBODIMENT,
    WRIST_VALID,
)

ROBOT = "right_arm"
POSE_ACTION = "right_hand_tracking"


def right_sharpa_embodiment(actions_cfg) -> str | None:
    """Identify the registered right-arm schema from the actual pose controller configuration."""
    action = getattr(actions_cfg, POSE_ACTION, None)
    if action is None or getattr(actions_cfg, "left_hand_tracking", None) is not None:
        return None
    if action.asset_name != ROBOT:
        return None
    return next(
        (name for name, joints in RIGHT_ARM_JOINT_NAMES_BY_EMBODIMENT.items() if tuple(action.arm_joints) == joints),
        None,
    )


def validate_source(file, task: str, step_dt: float) -> None:
    """Require the same task, quaternion convention, and control timestep on both arms."""
    data = file["data"]
    env_args = json.loads(data.attrs.get("env_args", "{}"))
    source_task = (env_args.get("env_name") or "").split(":")[-1]
    # Older calibrated recordings store the original single-arm task ID.
    if source_task.startswith("panda_one_arm_"):
        source_task = "sharpa_one_arm_" + source_task.removeprefix("panda_one_arm_")
    if source_task != task.split(":")[-1]:
        raise ValueError("Arm retargeting requires the source recording and target environment to use the same task.")
    if file.attrs.get("format_version", 0) != 1:
        raise ValueError("Arm retargeting requires an Isaac Lab XYZW (format_version=1) recording.")
    sim_args = env_args.get("sim_args", {})
    source_dt = data.attrs.get("step_dt")
    if source_dt is None and {"dt", "decimation"} <= sim_args.keys():
        source_dt = float(sim_args["dt"]) * int(sim_args["decimation"])
    if source_dt is None or not math.isclose(float(source_dt), step_dt, rel_tol=1e-6):
        raise ValueError(f"Source control timestep {source_dt!r} does not match target {step_dt:g} s.")


def read_commands(dataset) -> np.ndarray:
    """Read finite calibrated commands in environment-local XYZ + XYZW + fingers format."""
    commands = np.asarray(dataset, dtype=np.float32)
    if commands.ndim != 2 or commands.shape[1] != HAND_ACTION_DIM or not len(commands):
        raise ValueError(f"Expected nonempty (T, {HAND_ACTION_DIM}) Sharpa commands; got {commands.shape}.")
    if not np.isfinite(commands).all() or not (commands[:, WRIST_VALID] == COMMAND_MODE).all():
        raise ValueError("Expected finite calibrated Sharpa commands (mode 2), not raw XR or joint actions.")
    if not np.isin(commands[:, FINGERS_VALID], [0, MOVE_ARM, MOVE_FINGERS, MOVE_ARM + MOVE_FINGERS]).all():
        raise ValueError("Invalid Sharpa command flags.")
    if not np.allclose(np.linalg.norm(commands[:, 3:POSE_DIM], axis=1), 1.0, atol=1e-3):
        raise ValueError("Invalid Sharpa palm quaternion in source commands.")
    return commands


def _restore_task_state(target, source):
    """Copy task entity state into a target snapshot, leaving the retargeted robot untouched."""
    import torch

    if ROBOT not in source.get("articulation", {}):
        raise ValueError(f"The source recording lacks the {ROBOT!r} articulation.")
    for kind, entities in target.items():
        source_entities = source.get(kind, {})
        for entity, fields in entities.items():
            if kind == "articulation" and entity == ROBOT:
                continue
            for field, tensor in fields.items():
                path = f"{kind}/{entity}/{field}"
                if entity not in source_entities or field not in source_entities[entity]:
                    raise ValueError(f"Source recording is missing task state {path}.")
                value = torch.as_tensor(np.asarray(source_entities[entity][field]), device=tensor.device)
                if value.shape == tensor.shape[1:]:
                    value = value.unsqueeze(0)
                if value.shape != tensor.shape or not torch.isfinite(value).all():
                    raise ValueError(f"Source task state {path} must be finite with shape {tuple(tensor.shape)}.")
                if field == "root_pose" and not torch.allclose(value[:, 3:].norm(dim=-1), value.new_ones(1), atol=1e-3):
                    raise ValueError(f"Source task state {path} has an invalid root quaternion.")
                fields[field] = value.to(dtype=tensor.dtype)
    return target


def reset_retargeted_episode(env, source_state, first_action, seed, warmup_steps, is_running):
    """Preposition the target palm, then restore every recorded task entity before replay."""
    import torch

    env.reset(seed=seed)
    first_command = first_action.clone().unsqueeze(0)
    first_command[:, FINGERS_VALID] = MOVE_ARM + MOVE_FINGERS
    for _ in range(warmup_steps):
        if not is_running():
            raise RuntimeError("Simulation stopped during target arm prepositioning.")
        env.step(first_command)
    palm = env.obs_buf["policy"]["right_palm_pose"][0]
    position_error = (palm[:3] - first_action[:3]).norm().item()
    cosine = torch.dot(palm[3:POSE_DIM], first_action[3:POSE_DIM]).abs().clamp(max=1).item()
    angle_deg = math.degrees(2 * math.acos(cosine))
    print(f"Target start palm residual: {position_error * 1000:.1f} mm, {angle_deg:.1f} deg")
    if position_error > 0.04 or angle_deg > 20:
        raise ValueError("Target palm did not reach the recording start. Check arm mount, home, and reachability.")

    target_state = _restore_task_state(env.scene.get_state(is_relative=True), source_state)
    env.reset_to(target_state, env_ids=None, seed=seed, is_relative=True)
