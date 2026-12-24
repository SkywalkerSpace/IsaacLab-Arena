# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Arena bimanual Panda lift-tray bridge for RLinf 0.3.0 and GR00T N1.6."""

import logging
from functools import partial
from pathlib import Path
from queue import Empty

import numpy as np
import torch

from isaaclab_arena.utils.sharpa_schema import (
    CAMERA_VIDEO_KEYS,
    JOINT_ACTION_TERMS,
    JOINT_FEATURE_GROUPS,
    LANGUAGE_KEY,
    SIDES,
)

TASK_ID = "panda_two_arm_lift_tray"
CONVERTER = "arena_sharpa_panda_dual_arm"
CAMERAS = tuple((f"{name}_rgb", key) for name, key in CAMERA_VIDEO_KEYS.items())
JOINTS = tuple(JOINT_FEATURE_GROUPS.items())
ACTION_DIM = sum(size for _, size in JOINTS)
ACTION_HORIZON = 16
JOINT_TERM_WIDTHS = {
    term: JOINT_FEATURE_GROUPS[f"{side}_arm_joints"] + JOINT_FEATURE_GROUPS[f"{side}_hand_joints"]
    for side, term in zip(SIDES, JOINT_ACTION_TERMS, strict=True)
}


class _CanonicalJointEnv:
    """Expose model-order actions to RLinf's simulator subprocess."""

    def __init__(self, env):
        self._env = env
        manager = env.action_manager
        terms = {name: manager.get_term(name).action_dim for name in manager.active_terms}
        if terms != JOINT_TERM_WIDTHS or manager.total_action_dim != ACTION_DIM:
            raise ValueError(f"Expected Panda joint action terms {JOINT_TERM_WIDTHS}; got {terms}")
        self._term_order = tuple(terms)

    @property
    def device(self):
        return self._env.device

    def reset(self, **kwargs):
        return self._env.reset(**kwargs)

    def close(self):
        return self._env.close()

    def step(self, actions):
        if self._term_order != JOINT_ACTION_TERMS:
            blocks = actions.split(tuple(JOINT_TERM_WIDTHS.values()), dim=-1)
            by_term = dict(zip(JOINT_ACTION_TERMS, blocks, strict=True))
            actions = torch.cat([by_term[term] for term in self._term_order], dim=-1)
        obs, reward, terminated, truncated, extras = self._env.step(actions)
        # The reward manager snapshots success before IsaacLab autoresets terminal slots.
        return obs, reward, terminated, truncated, {**extras, "task_success": self._env._panda_rlinf_task_success}


def pack_observations(obs: dict, instruction: str) -> dict:
    """Map Arena observations to the keys retained by RLinf's EnvOutput."""
    main, *extra = (obs["camera_obs"][key] for key, _ in CAMERAS)
    if main.ndim != 4 or main.shape[-1] != 3 or any(image.shape != main.shape for image in extra):
        raise ValueError("Expected four batched Arena RGB images with the same [B,H,W,3] shape")
    joints = []
    for key, size in JOINTS:
        value = obs["policy"][key]
        if value.shape != (main.shape[0], size):
            raise ValueError(f"Expected {key} with shape [{main.shape[0]},{size}]")
        joints.append(value)
    return {
        "main_images": main,
        "extra_view_images": torch.stack(extra, dim=1),
        "states": torch.cat(joints, dim=-1),
        "task_descriptions": [instruction] * main.shape[0],
    }


def convert_observations(obs: dict) -> dict:
    """Provide N1.6 with keyed RGB and measured joints, preserving camera order."""
    images = [obs["main_images"], *obs["extra_view_images"].unbind(1)]
    result = {
        f"video.{key}": image.detach().cpu().unsqueeze(1).numpy()
        for (_, key), image in zip(CAMERAS, images, strict=True)
    }
    widths = [size for _, size in JOINTS]
    states = obs["states"].detach().cpu().float().unsqueeze(1).split(widths, dim=-1)
    for (key, _), state in zip(JOINTS, states, strict=True):
        result[f"state.{key}"] = state.numpy()
    result[LANGUAGE_KEY] = obs["task_descriptions"]
    return result


def convert_actions(actions: dict, chunk_size: int = 1) -> np.ndarray:
    """Concatenate targets already decoded to absolute joints by N1.6."""
    parts = []
    for key, size in JOINTS:
        value = np.asarray(actions[key])
        if value.ndim != 3 or value.shape[-1] != size or not 0 < chunk_size <= value.shape[1]:
            raise ValueError(f"Expected {key} with shape [B,T,{size}] and at least {chunk_size} steps")
        if parts and value.shape[:2] != parts[0].shape[:2]:
            raise ValueError("Arm and hand action batches and horizons must match")
        parts.append(value)
    targets = np.concatenate([value[:, :chunk_size] for value in parts], axis=-1, dtype=np.float32)
    if not np.isfinite(targets).all():
        raise ValueError("GR00T decoded a non-finite joint target")
    return targets


def success_reward(env):
    """Read only the task success term, before IsaacLab resets completed environments."""
    env._panda_rlinf_task_success = env.termination_manager.get_term("success").clone()
    return env._panda_rlinf_task_success.float()


def _make_sim(
    num_envs: int,
    seed: int,
    randomize: bool,
    instruction: str,
    camera_size: int,
    sim_device: str,
    placement_bonus: float,
    pickup_bonus: float,
) -> tuple:
    """Construct Arena inside the spawned Isaac Sim process, not the Ray worker."""
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(headless=True, enable_cameras=True, device=sim_device, multi_gpu=False)
    try:
        from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
        from isaaclab.utils import configclass

        from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
        from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
        from isaaclab_arena.utils.physics_backend import PhysicsBackend
        from isaaclab_arena_environments.panda_two_arm_lift_tray_environment import (
            PandaTwoArmLiftTrayEnvironment,
            PandaTwoArmLiftTrayEnvironmentCfg,
        )

        from isaaclab_arena_environments.gr1_two_arm_lift_tray_environment import _object_in_pot, _object_lifted

        panda_cfg = PandaTwoArmLiftTrayEnvironmentCfg(
            control_mode="joint",
            enable_cameras=True,
            randomize_object_poses=randomize,
            randomization_seed=seed,
        )
        arena = PandaTwoArmLiftTrayEnvironment().build(panda_cfg)
        builder = ArenaEnvBuilder(
            arena,
            ArenaEnvBuilderCfg(
                num_envs=num_envs,
                seed=seed,
                solve_relations=False,
                device=sim_device,
                presets=PhysicsBackend.PHYSX,
                language_instruction=instruction,
            ),
        )
        cfg, kwargs = builder.compose_manager_cfg()
        cfg.sim.render_interval = 4
        for name in CAMERA_VIDEO_KEYS:
            camera = getattr(cfg.scene, name)
            camera.height = camera.width = camera_size

        class FirstPlacementBonus(ManagerTermBase):
            """Pay once per episode when either object first satisfies the containment test."""

            def __init__(self, cfg, env):
                super().__init__(cfg, env)
                self._paid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
                self._objects = (
                    (SceneEntityCfg("obj0"), tuple(panda_cfg.obj0_reference_offset)),
                    (SceneEntityCfg("obj1"), tuple(panda_cfg.obj1_reference_offset)),
                )
                self._pot = SceneEntityCfg("pot")

            def reset(self, env_ids=None):
                if env_ids is None:
                    self._paid.zero_()
                else:
                    self._paid[env_ids] = False

            def __call__(self, env):
                placed = torch.zeros_like(self._paid)
                for object_cfg, offset in self._objects:
                    placed |= _object_in_pot(
                        env,
                        object_cfg=object_cfg,
                        pot_cfg=self._pot,
                        max_xy_distance=panda_cfg.success_max_xy_distance,
                        max_height_difference=panda_cfg.success_max_height_difference,
                        max_speed=panda_cfg.success_max_speed,
                        object_reference_offset=offset,
                        pot_reference_offset=tuple(panda_cfg.pot_reference_offset),
                    )
                # Do not pay shaping on the terminal frame (success, drop, or timeout).
                bonus = placed & ~self._paid & ~env.termination_manager.dones
                self._paid |= bonus
                return bonus.float()

        class FirstPickupBonus(ManagerTermBase):
            """Pay once per object per episode when it first clears the pickup height."""

            def __init__(self, cfg, env):
                super().__init__(cfg, env)
                self._objects = (SceneEntityCfg("obj0"), SceneEntityCfg("obj1"))
                self._min_heights = tuple(
                    env.scene[obj.name].cfg.init_state.pos[2] + panda_cfg.pickup_height for obj in self._objects
                )
                self._paid = torch.zeros((env.num_envs, len(self._objects)), dtype=torch.bool, device=env.device)

            def reset(self, env_ids=None):
                if env_ids is None:
                    self._paid.zero_()
                else:
                    self._paid[env_ids] = False

            def __call__(self, env):
                lifted = torch.stack(
                    [_object_lifted(env, obj, height) for obj, height in zip(self._objects, self._min_heights)], dim=1
                )
                bonus = lifted & ~self._paid & ~env.termination_manager.dones[:, None]
                self._paid |= bonus
                return bonus.float().sum(dim=1)

        control_dt = cfg.sim.dt * cfg.decimation

        @configclass
        class RewardsCfg:
            # The reward manager multiplies by the control timestep.
            success = RewardTermCfg(func=success_reward, weight=1.0 / control_dt)
            first_placement = RewardTermCfg(func=FirstPlacementBonus, weight=placement_bonus / control_dt)
            first_pickup = RewardTermCfg(func=FirstPickupBonus, weight=pickup_bonus / control_dt)

        cfg.rewards = RewardsCfg()
        cfg.compute_final_obs = True
        # Refresh RTX frames before returning reset observations, including same-step autoresets.
        cfg.num_rerenders_on_reset = max(1, cfg.num_rerenders_on_reset)
        env = builder.make_registered(env_cfg=cfg, env_kwargs=kwargs, render_mode="rgb_array").unwrapped
        return _CanonicalJointEnv(env), launcher.app
    except Exception:
        launcher.app.close()
        raise


def _check_sim_process(process, command):
    exit_code = process.exitcode
    if exit_code is not None:
        raise RuntimeError(
            f"Isaac Sim subprocess (pid={process.pid}) exited with code {exit_code} during {command}. "
            "Check the first Isaac Sim Fatal/crash stack and Kit log above."
        )


def _receive_sim_observation(process, obs_queue, command):
    # A multiprocessing Queue does not deliver EOF when its producer dies while the reader also owns a writer.
    while True:
        _check_sim_process(process, command)
        try:
            return obs_queue.get(timeout=1.0)
        except Empty:
            # Allow slow startup/steps as long as the subprocess is still alive.
            continue


def _env_class():
    from rlinf.envs.isaaclab.isaaclab_env import IsaaclabBaseEnv
    from rlinf.envs.isaaclab.venv import SubProcIsaacLabEnv

    class CheckedSubProcIsaacLabEnv(SubProcIsaacLabEnv):
        def __init__(self, env_fn):
            super().__init__(env_fn)
            self._step_requests = 0

        def _send_command(self, command, operation):
            _check_sim_process(self.isaac_lab_process, operation)
            try:
                self.parent_remote.send(command)
            except (BrokenPipeError, EOFError):
                _check_sim_process(self.isaac_lab_process, operation)
                raise

        def reset(self, seed=None, env_ids=None):
            self._send_command("reset", "reset")
            self.reset_idx.put((env_ids, seed))
            return _receive_sim_observation(self.isaac_lab_process, self.obs_queue, "reset")

        def step(self, action):
            self._step_requests += 1
            operation = f"step request #{self._step_requests}"
            self._send_command("step", operation)
            self.action_queue.put(action)
            return _receive_sim_observation(self.isaac_lab_process, self.obs_queue, operation)

    class PandaTwoArmLiftTrayEnv(IsaaclabBaseEnv):
        def __init__(self, cfg, num_envs, seed_offset, total_num_processes, worker_info):
            if not cfg.auto_reset or cfg.ignore_terminations or cfg.use_rel_reward:
                raise ValueError("Panda lift-tray requires native autoreset, real terminations and absolute rewards")
            super().__init__(cfg, num_envs, seed_offset, total_num_processes, worker_info)
            self._report_eval_progress = cfg.get("is_eval", False)
            self._eval_completed = 0
            self._eval_successes = 0
            self._episode_video = None
            if cfg.get("episode_video", False):
                from episode_video import EpisodeVideoRecorder

                # The Panda task config sets its control rate to 50 Hz.
                video_dir = Path(cfg.video_cfg.video_base_dir)
                if video_root := cfg.get("episode_video_root"):
                    # Keep runs separate even when they share the same video root.
                    video_dir = Path(video_root) / video_dir.parent.name
                self._episode_video = EpisodeVideoRecorder(video_dir / f"seed_{self.seed}", num_envs, fps=50)

        def reset(self, seed=None, env_ids=None):
            obs, info = super().reset(seed=seed, env_ids=env_ids)
            if env_ids is None:
                self._eval_completed = self._eval_successes = 0
            if self._episode_video is not None:
                self._episode_video.reset(obs["main_images"].cpu().numpy())
            return obs, info

        def close(self):
            try:
                if self._episode_video is not None:
                    self._episode_video.close()
            finally:
                super().close()

        def _init_isaaclab_env(self):
            self.env = CheckedSubProcIsaacLabEnv(self._make_env_function())
            self.env.reset(seed=self.seed)

        def _make_env_function(self):
            return partial(
                _make_sim,
                self.num_envs,
                self.seed,
                bool(self.cfg.randomize_object_poses),
                self.cfg.init_params.task_description,
                self.cfg.camera_size,
                sim_device=self.cfg.get("sim_device", "cuda:0"),
                placement_bonus=self.cfg.get("placement_bonus", 0.0),
                pickup_bonus=self.cfg.get("pickup_bonus", 0.0),
            )

        def _wrap_obs(self, obs):
            return pack_observations(obs, self.task_description)

        def step(self, actions, auto_reset=True):
            # IsaacLab already performs same-step autoreset. Do not reset again in RLinf.
            obs, reward, terminated, truncated, extras = self.env.step(actions.contiguous().to(self.device))
            reward, terminated, truncated = reward.clone(), terminated.clone(), truncated.clone()
            self._elapsed_steps += 1
            # RLinf's base metric infers success from reward > 0, which includes shaping.
            self.returns += reward
            success = extras["task_success"]
            self.success_once |= success
            info = {
                "episode": {
                    "success_once": self.success_once.clone(),
                    "drop_failure": terminated & ~success,
                    "timeout_failure": truncated & ~terminated & ~success,
                    "return": self.returns.clone(),
                    "episode_len": self.elapsed_steps.clone(),
                    "reward": self.returns / self.elapsed_steps,
                }
            }
            obs = self._wrap_obs(obs)
            done = terminated | truncated
            if done.any():
                info = {
                    "final_observation": self._wrap_obs(extras["final_obs"]),
                    "final_info": info,
                    "_final_info": done,
                    "_final_observation": done,
                    "_elapsed_steps": done,
                }
                self._reset_metrics(done.nonzero(as_tuple=True)[0])
            if self._episode_video is not None:
                terminal_frames = None
                success = None
                if "final_info" in info:
                    terminal_frames = info["final_observation"]["main_images"].cpu().numpy()
                    success = info["final_info"]["episode"]["success_once"].cpu().numpy()
                self._episode_video.step(obs["main_images"].cpu().numpy(), terminal_frames, done.cpu().numpy(), success)
            return obs, reward, terminated, truncated, info

        def _print_eval_success_rate(self, info):
            if not self._report_eval_progress or "final_info" not in info:
                return
            # Count exactly the terminal slots passed to RLinf's final eval metrics.
            successes = info["final_info"]["episode"]["success_once"][info["_final_info"]]
            self._eval_completed += successes.numel()
            self._eval_successes += int(successes.sum().item())
            rate = self._eval_successes / self._eval_completed
            print(
                f"[Panda RLinf] Eval success rate: {rate:.1%} ({self._eval_successes}/{self._eval_completed})",
                flush=True,
            )

        def chunk_step(self, chunk_actions):
            steps = self.cfg.action_steps
            if chunk_actions.shape != (self.num_envs, steps, ACTION_DIM):
                raise ValueError(f"Expected actions shaped [{self.num_envs}, {steps}, {ACTION_DIM}]")
            if steps == 1:
                obs, reward, terminated, truncated, info = self.step(chunk_actions[:, 0])
                self._print_eval_success_rate(info)
                return [obs], reward[:, None], terminated[:, None], truncated[:, None], [info]

            # RLinf 0.3.0 train and eval consume the last observation/info and last done column.
            # Keep each slot's first terminal snapshot, even if it ended mid-chunk.
            chunk_actions = chunk_actions.to(self.device)
            rewards = chunk_actions.new_zeros((self.num_envs, steps))
            terminations = torch.zeros_like(rewards, dtype=torch.bool)
            truncations = torch.zeros_like(terminations)
            done = torch.zeros_like(terminations[:, 0])
            hold = torch.zeros_like(chunk_actions[:, 0])
            final_info = None
            video_frames = []
            for index in range(steps):
                actions = torch.where(done[:, None], hold, chunk_actions[:, index])
                obs, reward, terminated, truncated, info = self.step(actions)
                rewards[:, index] = reward.masked_fill(done, 0)
                newly_done = (terminated | truncated) & ~done
                terminations[:, -1] |= terminated & newly_done
                truncations[:, -1] |= truncated & newly_done
                if newly_done.any():
                    hold[newly_done] = obs["states"][newly_done]
                    if final_info is None:
                        final_info = info
                        # The simulator owns the tensors received over IPC.
                        final_obs = final_info["final_observation"]
                        for key in ("main_images", "extra_view_images", "states"):
                            final_obs[key] = final_obs[key].clone()
                    else:
                        # The prompt is shared and immutable; only merge per-slot tensors.
                        for key in ("main_images", "extra_view_images", "states"):
                            final_obs[key][newly_done] = info["final_observation"][key][newly_done]
                        for key, value in info["final_info"]["episode"].items():
                            final_info["final_info"]["episode"][key][newly_done] = value[newly_done]
                    done |= newly_done
                    if done.all():
                        break
                if self.cfg.video_cfg.save_video and index + 1 < steps:
                    # Record each control tick without retaining all four GPU views.
                    video_frames.append({"main_images": obs["main_images"].cpu()})
            if final_info is not None:
                for key in ("_final_info", "_final_observation", "_elapsed_steps"):
                    final_info[key] = done
                self._print_eval_success_rate(final_info)
            last_info = final_info if final_info is not None else info
            return [*video_frames, obs], rewards, terminations, truncations, [{} for _ in video_frames] + [last_info]

    return PandaTwoArmLiftTrayEnv


def _train_action_and_value_heads_only(model: torch.nn.Module) -> None:
    """Freeze the policy outside the action head, which contains the PPO value head."""
    action_head = model.action_head
    value_head = getattr(action_head, "value_head", None)
    if value_head is None:
        raise ValueError("Head-only PPO requires action_head.value_head.")

    model.requires_grad_(False)
    action_head.requires_grad_(True)

    head_params = sum(param.numel() for param in action_head.parameters())
    value_params = sum(param.numel() for param in value_head.parameters())
    frozen_params = sum(param.numel() for param in model.parameters() if not param.requires_grad)
    logging.getLogger(__name__).info(
        "Head-only PPO: action head=%s trainable, value head=%s trainable, outside heads=%s frozen",
        f"{head_params - value_params:,}",
        f"{value_params:,}",
        f"{frozen_params:,}",
    )


def _build_gr00t_n1d6(cfg, torch_dtype: torch.dtype) -> torch.nn.Module:
    from rlinf.models.embodiment.gr00t.gr00t_n1d6 import get_model

    model = get_model(cfg, torch_dtype)
    if cfg.get("freeze_vl_backbone", False):
        _train_action_and_value_heads_only(model)
    return model


def register() -> None:
    """Register the task, converters, and opt-in head-only builder in RLinf workers."""
    from rlinf.envs.isaaclab import REGISTER_ISAACLAB_ENVS
    from rlinf.models import register_model
    from rlinf.models.embodiment.gr00t.simulation_io import ACTION_CONVERSION_N1D6, OBS_CONVERSION

    register_model("gr00t_n1d6", _build_gr00t_n1d6, force=True)
    OBS_CONVERSION[CONVERTER] = convert_observations
    ACTION_CONVERSION_N1D6[CONVERTER] = convert_actions
    if TASK_ID not in REGISTER_ISAACLAB_ENVS:
        REGISTER_ISAACLAB_ENVS[TASK_ID] = _env_class()
