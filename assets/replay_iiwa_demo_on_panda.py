# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Replay iiwa14 demos on Panda and record four synchronized RGB streams to HDF5.

From the repository root in the Isaac Lab runtime:
    python -m assets.replay_iiwa_demo_on_panda --device cpu --viz none \
        --dataset_file datasets/iiwa_recorded.hdf5 --output_file datasets/panda_replay.hdf5

Replays all demos by default. Pass --select_episodes 0 to replay only demo_0.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import re
from pathlib import Path

import h5py
import numpy as np

from assets.replay_record_demos import ReplayDatasetWriter, _camera_observation_names, _record_episode, _snapshot
from isaaclab_arena.utils.sharpa_iiwa14_schema import (
    COMMAND_MODE,
    FINGERS_VALID,
    HAND_ACTION_DIM,
    MOVE_ARM,
    MOVE_FINGERS,
    POSE_DIM,
    SIDES,
    WRIST_VALID,
)

SOURCE_TASK = "sharpa_iiwa14_two_arm_lift_tray"
OBJECTS = ("obj0", "obj1", "pot")
CAMERAS = ("robot_pov_cam", "left_wrist_cam", "right_wrist_cam", "front_cam")


def _source_info(data: h5py.Group, indices: list[int] | None) -> tuple[list[str], float]:
    env_args = json.loads(data.attrs.get("env_args", "{}"))
    if env_args.get("env_name", SOURCE_TASK) != SOURCE_TASK:
        raise ValueError(f"Expected source task {SOURCE_TASK!r}, got {env_args['env_name']!r}")
    sim_args = env_args.get("sim_args", {})
    step_dt = float(data.attrs.get("step_dt", sim_args.get("dt", 0.005) * sim_args.get("decimation", 4)))
    demos = {}
    for name in data:
        match = re.fullmatch(r"demo_(\d+)", name)
        if match and isinstance(data[name], h5py.Group):
            index = int(match[1])
            if index in demos:
                raise ValueError(f"Multiple demo groups with index {index}")
            demos[index] = name
    if not demos:
        raise ValueError("No /data/demo_<number> groups found")
    if indices is not None:
        if len(set(indices)) != len(indices):
            raise ValueError("--select_episodes must not contain duplicate indices")
        missing = set(indices) - demos.keys()
        if missing:
            raise ValueError(f"Demo indices not found: {sorted(missing)}")
    return [demos[index] for index in (sorted(demos) if indices is None else indices)], step_dt


def _read_demo(demo: h5py.Group) -> tuple[np.ndarray, dict, int | None]:
    """Load the commands and only the rigid-body portion of the source state."""
    actions = np.asarray(demo["actions"], dtype=np.float32)
    width = len(SIDES) * HAND_ACTION_DIM
    if actions.ndim != 2 or actions.shape[1] != width or not len(actions) or not np.isfinite(actions).all():
        raise ValueError(f"Expected nonempty finite actions of shape (T, {width}); got {actions.shape}")
    packets = actions.reshape(-1, len(SIDES), HAND_ACTION_DIM)
    flags = packets[..., FINGERS_VALID]
    if not np.all(packets[..., WRIST_VALID] == COMMAND_MODE) or not np.isin(flags, [0, 1, 2, 3]).all():
        raise ValueError("Expected absolute Sharpa commands (mode 2, flags 0–3)")
    moves_arm = np.isin(flags, [MOVE_ARM, MOVE_ARM + MOVE_FINGERS])
    moves_arm[0] = True  # The first packet's palm pose is also used for prepositioning.
    quat_norms = np.linalg.norm(packets[..., 3:POSE_DIM][moves_arm], axis=-1)
    if not np.allclose(quat_norms, 1.0, atol=1e-3):
        raise ValueError("A commanded or initial palm quaternion is not normalized")

    rigid_state = {}
    for name in OBJECTS:
        rigid_state[name] = {}
        for field, size in (("root_pose", 7), ("root_velocity", 6)):
            key = f"initial_state/rigid_object/{name}/{field}"
            value = np.asarray(demo[key], dtype=np.float32)
            if value.shape not in ((size,), (1, size)) or not np.isfinite(value).all():
                raise ValueError(f"{key}: expected finite values with shape (1, {size}), got {value.shape}")
            rigid_state[name][field] = value.reshape(1, size)
        if not np.isclose(np.linalg.norm(rigid_state[name]["root_pose"][0, 3:]), 1.0, atol=1e-3):
            raise ValueError(f"{name}: initial root quaternion is not normalized")
    seed = demo.attrs.get("seed")
    return actions, rigid_state, int(seed) if seed is not None else None


class _ActionStream:
    """Expose the episode interface consumed by the shared replay recorder."""

    def __init__(self, actions):
        self._actions = iter(actions)

    def get_next_action(self):
        return next(self._actions, None)


def _preposition(env, first_action, steps: int, is_running) -> None:
    """Reach the source starting palms without editing or recording source actions."""
    import torch

    if steps == 0:
        return
    command = first_action.clone().reshape(len(SIDES), HAND_ACTION_DIM)
    command[:, FINGERS_VALID] = MOVE_ARM + MOVE_FINGERS
    start_xyz = {side: env.obs_buf["policy"][f"{side}_palm_pose"][0, :3].clone() for side in SIDES}
    for _ in range(steps):
        if not is_running():
            raise RuntimeError("Simulation stopped during prepositioning")
        env.step(command.reshape(1, -1))

    for index, side in enumerate(SIDES):
        palm = env.obs_buf["policy"][f"{side}_palm_pose"][0]
        target = command[index, :POSE_DIM]
        pos_mm = 1000 * torch.linalg.vector_norm(palm[:3] - target[:3]).item()
        quat = torch.nn.functional.normalize(palm[3:POSE_DIM], dim=0)
        target_quat = torch.nn.functional.normalize(target[3:POSE_DIM], dim=0)
        angle_deg = math.degrees(2 * math.acos(min(1.0, abs(torch.dot(quat, target_quat).item()))))
        requested_mm = 1000 * torch.linalg.vector_norm(target[:3] - start_xyz[side]).item()
        moved_mm = 1000 * torch.linalg.vector_norm(palm[:3] - start_xyz[side]).item()
        print(
            f"{side} preposition: palm moved {moved_mm:.1f} mm (requested {requested_mm:.1f} mm), "
            f"residual {pos_mm:.1f} mm, {angle_deg:.1f} deg"
        )
        if steps >= 25 and requested_mm > 20.0 and moved_mm < 1.0:
            raise RuntimeError(f"{side} Panda arm did not move during prepositioning; no replay was recorded.")
        if pos_mm > 10.0 or angle_deg > 10.0:
            print(f"[WARNING] {side} palm is still away from the source start pose; replaying for diagnosis.")


def _restore_rigid_state(env, rigid_state) -> None:
    """Restore source objects after warmup without resetting Panda's IK targets."""
    for name, state in rigid_state.items():
        obj = env.scene.rigid_objects[name]
        pose = state["root_pose"].clone()
        pose[:, :3] += env.scene.env_origins
        obj.write_root_pose_to_sim(pose)
        obj.write_root_velocity_to_sim(state["root_velocity"])
    env.sim.forward()
    for _ in range(env.cfg.num_rerenders_on_reset):
        env.sim.render()
    env.obs_buf = env.observation_manager.compute()


def _replay_demo(env, name, actions, object_state, seed, preposition_steps, writer, cameras, success_term, is_running):
    import torch

    env.reset(seed=seed)
    initial_state = env.scene.get_state(is_relative=True)
    rigid_state = {
        name: {field: torch.as_tensor(value, device=env.device) for field, value in state.items()}
        for name, state in object_state.items()
    }
    initial_state["rigid_object"].update(rigid_state)
    env.reset_to(initial_state, env_ids=None, seed=seed, is_relative=True)
    commands = torch.as_tensor(actions, device=env.device)
    _preposition(env, commands[0], preposition_steps, is_running)
    if preposition_steps:
        _restore_rigid_state(env, rigid_state)

    writer.begin_episode(name, _snapshot(env.scene.get_state(is_relative=True), 0), seed)
    if not _record_episode(env, _ActionStream(commands), writer, cameras, is_running):
        raise RuntimeError("Simulation stopped before the episode finished")
    success = bool(success_term.func(env, **success_term.params)[0])
    writer.finish_episode(success, "replay")
    return success


def _replay_demos(env, data, names, preposition_steps, writer, cameras, success_term, is_running) -> tuple[int, int]:
    completed = successes = 0
    reset_sim = False
    for index, name in enumerate(names, start=1):
        if not is_running():
            break
        print(f"[{index}/{len(names)}] Replaying {name}")
        try:
            actions, object_state, seed = _read_demo(data[name])
        except (KeyError, ValueError) as exc:
            print(f"[WARNING] Skipping {name}: {exc}")
            continue
        if reset_sim:
            env.sim.reset()
        reset_sim = True
        try:
            success = _replay_demo(
                env, name, actions, object_state, seed, preposition_steps, writer, cameras, success_term, is_running
            )
        except (RuntimeError, ValueError) as exc:
            writer.discard_episode()
            print(f"[WARNING] Not recorded: {name}: {exc}")
            if not is_running():
                break
            continue
        completed += 1
        successes += int(success)
        print(f"{name}: saved {len(actions)} frames per camera; Panda success={success}")
    return completed, successes


def _run_replay(args, app, source, output, data, names, step_dt) -> bool:
    import gymnasium as gym
    import torch

    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena_environments.panda_two_arm_lift_tray_environment import (
        PandaTwoArmLiftTrayEnvironment,
        PandaTwoArmLiftTrayEnvironmentCfg,
    )

    arena = PandaTwoArmLiftTrayEnvironment().build(
        PandaTwoArmLiftTrayEnvironmentCfg(enable_cameras=True, control_mode="pose", randomize_object_poses=False)
    )
    builder = ArenaEnvBuilder(arena, ArenaEnvBuilderCfg(device=args.device, solve_relations=False))
    task, cfg, env_kwargs = builder.build_registered()
    success_term = getattr(cfg.terminations, "success", None)
    if success_term is None:
        raise RuntimeError("The Panda task has no success termination term")
    # Do not auto-reset at task success or timeout: record exactly the source rows.
    cfg.terminations = {}
    cfg.recorders = {}
    cfg.sim.render_interval = cfg.decimation
    cfg.num_rerenders_on_reset = max(1, cfg.num_rerenders_on_reset)
    cfg.observations.policy.concatenate_terms = False

    with contextlib.ExitStack() as stack, torch.inference_mode():
        wrapped = gym.make(task, cfg=cfg, **env_kwargs)
        stack.callback(wrapped.close)
        env = wrapped.unwrapped
        if not math.isclose(env.step_dt, step_dt, rel_tol=1e-6):
            raise ValueError(f"Source step_dt={step_dt:g} does not match Panda step_dt={env.step_dt:g}")
        if len(SIDES) * HAND_ACTION_DIM != env.action_manager.total_action_dim:
            raise ValueError("Source action width does not match Panda pose control")
        if env.action_manager.active_terms != ["left_hand_tracking", "right_hand_tracking"]:
            raise ValueError("Panda action terms do not match the source left/right command order")
        missing = set(CAMERAS) - env.scene.sensors.keys()
        if missing:
            raise RuntimeError(f"Missing Panda camera sensors: {sorted(missing)}")
        cameras = {name: env.scene.sensors[name] for name in CAMERAS}
        for camera in cameras.values():
            camera.cfg.update_period = 0.0
            camera.cfg.update_latest_camera_pose = True

        def is_running() -> bool:
            return app.is_running() and not app.is_exiting() and not env.sim.is_stopped()

        metadata = {
            "source_file": str(source),
            "source_task": SOURCE_TASK,
            "preposition_steps": args.preposition_steps,
            "observation_alignment": "pre_action",
            "state_alignment": "post_action",
            "image_layout": "HWC",
            "image_color_space": "RGB",
            "quaternion_order": "xyzw",
            "camera_pose_convention": "world (+X forward, +Z up)",
            "action_terms": list(env.action_manager.active_terms),
            "action_term_dims": list(env.action_manager.action_term_dim),
            "joint_names": {name: list(robot.joint_names) for name, robot in env.scene.articulations.items()},
            "camera_names": list(cameras),
            "camera_observation_names": _camera_observation_names(env, cameras),
        }
        writer = ReplayDatasetWriter(str(output), task, env.step_dt, metadata)
        stack.callback(writer.close)
        completed, successes = _replay_demos(
            env, data, names, args.preposition_steps, writer, cameras, success_term, is_running
        )
        print(f"Saved {completed}/{len(names)} episodes with {len(cameras)} Panda cameras to {output}")
        print(f"Panda task success: {successes}/{completed} recorded episodes (evaluated at the final frame)")
        return completed == len(names)


def main() -> None:
    import warp as wp

    wp.config.enable_backward = False

    from isaaclab.app import AppLauncher
    from isaaclab_tasks.utils import setup_preset_cli

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset_file", required=True, type=Path, help="Original iiwa14 Sharpa pose-recording HDF5.")
    parser.add_argument("--output_file", required=True, type=Path, help="New Panda replay HDF5; never overwritten.")
    parser.add_argument("--select_episodes", type=int, nargs="+", help="Source demo indices, e.g. 0 7; default: all.")
    parser.add_argument(
        "--preposition_steps", type=int, default=100, help="Unrecorded warmup steps (100 = 2 s; 0 disables)."
    )
    AppLauncher.add_app_launcher_args(parser)
    args, remaining = setup_preset_cli(parser)
    if remaining:
        parser.error(f"unexpected arguments: {remaining}")
    if args.preposition_steps < 0:
        parser.error("--preposition_steps must be nonnegative")
    source = args.dataset_file.expanduser().resolve()
    output = args.output_file.expanduser().resolve()
    if source == output or output.exists():
        parser.error("--output_file must be new and different from --dataset_file")
    with contextlib.ExitStack() as stack:
        try:
            data = stack.enter_context(h5py.File(source, "r"))["data"]
            names, step_dt = _source_info(data, args.select_episodes)
        except (KeyError, OSError, ValueError) as exc:
            parser.error(f"cannot read demos from {source}: {exc}")

        app = AppLauncher(args, enable_cameras=True).app
        stack.callback(app.close)
        from isaaclab_arena.environments.isaaclab_interop import _purge_leaked_isaaclab_assets_presets

        _purge_leaked_isaaclab_assets_presets()
        if not _run_replay(args, app, source, output, data, names, step_dt):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
