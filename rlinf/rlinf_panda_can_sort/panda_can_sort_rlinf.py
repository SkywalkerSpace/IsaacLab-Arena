# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Arena Panda can-sort bridge for RLinf 0.3.0 and GR00T N1.6."""

from functools import partial

import numpy as np
import torch

from isaaclab_arena.utils.sharpa_schema import LANGUAGE_KEY, RIGHT_ARM_JOINT_FEATURE_GROUPS

TASK_ID = "sharpa_one_arm_can_sort_random"
CONVERTER = "arena_sharpa_panda_right_arm"
CAMERAS = (
    ("robot_pov_cam_rgb", "ego_view"),
    ("right_wrist_cam_rgb", "right_wrist"),
    ("front_cam_rgb", "front_view"),
)
JOINTS = tuple(RIGHT_ARM_JOINT_FEATURE_GROUPS.items())
ACTION_DIM = sum(size for _, size in JOINTS)


def pack_observations(obs: dict, instruction: str) -> dict:
    """Map Arena observations to the keys retained by RLinf's EnvOutput."""
    cameras = [obs["camera_obs"][key] for key, _ in CAMERAS]
    main, *extra = cameras
    if main.ndim != 4 or main.shape[-1] != 3 or any(image.shape != main.shape for image in extra):
        raise ValueError("Expected three batched Arena RGB images with the same [B,H,W,3] shape")
    joints = [obs["policy"][key] for key, _ in JOINTS]
    if any(value.shape != (main.shape[0], size) for value, (_, size) in zip(joints, JOINTS, strict=True)):
        raise ValueError("Expected batched Panda–Sharpa joint observations with widths 7 and 22")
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
    parts = [np.asarray(actions[key]) for key, _ in JOINTS]
    for (key, size), value in zip(JOINTS, parts, strict=True):
        if value.ndim != 3 or value.shape[-1] != size or not 0 < chunk_size <= value.shape[1]:
            raise ValueError(f"Expected {key} with shape [B,T,{size}] and at least {chunk_size} steps")
    if parts[0].shape[:2] != parts[1].shape[:2]:
        raise ValueError("Arm and hand action horizons must match")
    return np.concatenate([value[:, :chunk_size] for value in parts], axis=-1, dtype=np.float32)


def success_reward(env):
    """Read only the success term, before IsaacLab resets completed environments."""
    return env.termination_manager.get_term("success").float()


def _make_sim(num_envs: int, seed: int, randomize: bool, instruction: str) -> tuple:
    """Construct Arena inside the spawned Isaac Sim process, not the Ray worker."""
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(headless=True, enable_cameras=True, device="cuda:0")
    try:
        from isaaclab.managers import RewardTermCfg
        from isaaclab.utils import configclass

        from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
        from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
        from isaaclab_arena.utils.physics_backend import PhysicsBackend
        from isaaclab_arena_environments.sharpa_one_arm_can_sort_random_environment import (
            SharpaOneArmCanSortRandomEnvironment,
            SharpaOneArmCanSortRandomEnvironmentCfg,
        )

        arena = SharpaOneArmCanSortRandomEnvironment().build(
            SharpaOneArmCanSortRandomEnvironmentCfg(
                control_mode="joint",
                enable_cameras=True,
                randomize_object_poses=randomize,
                randomization_seed=seed,
            )
        )
        builder = ArenaEnvBuilder(
            arena,
            ArenaEnvBuilderCfg(
                num_envs=num_envs,
                seed=seed,
                solve_relations=False,
                device="cuda:0",
                presets=PhysicsBackend.PHYSX,
                language_instruction=instruction,
            ),
        )
        cfg, kwargs = builder.compose_manager_cfg()

        @configclass
        class RewardsCfg:
            # The reward manager multiplies by the control timestep.
            success = RewardTermCfg(func=success_reward, weight=1.0 / (cfg.sim.dt * cfg.decimation))

        cfg.rewards = RewardsCfg()
        cfg.compute_final_obs = True
        env = builder.make_registered(env_cfg=cfg, env_kwargs=kwargs, render_mode="rgb_array").unwrapped
        return env, launcher.app
    except Exception:
        launcher.app.close()
        raise


def _env_class():
    from rlinf.envs.isaaclab.isaaclab_env import IsaaclabBaseEnv

    class PandaCanSortEnv(IsaaclabBaseEnv):
        def __init__(self, cfg, num_envs, seed_offset, total_num_processes, worker_info):
            if not cfg.auto_reset or cfg.ignore_terminations or cfg.use_rel_reward:
                raise ValueError("Panda can-sort requires native autoreset, real terminations and absolute rewards")
            super().__init__(cfg, num_envs, seed_offset, total_num_processes, worker_info)

        def _make_env_function(self):
            return partial(
                _make_sim,
                self.num_envs,
                self.seed,
                bool(self.cfg.randomize_object_poses),
                self.cfg.init_params.task_description,
            )

        def _wrap_obs(self, obs):
            return pack_observations(obs, self.task_description)

        def step(self, actions, auto_reset=True):
            # IsaacLab already performs same-step autoreset. Do not reset again in RLinf.
            obs, reward, terminated, truncated, extras = self.env.step(actions.contiguous().to(self.device))
            reward, terminated, truncated = reward.clone(), terminated.clone(), truncated.clone()
            self._elapsed_steps += 1
            info = self._record_metrics(reward, terminated, {})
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
            return obs, reward, terminated, truncated, info

        def chunk_step(self, chunk_actions):
            # One executed action per query keeps a predicted chunk from crossing an autoreset.
            if chunk_actions.shape != (self.num_envs, 1, ACTION_DIM):
                raise ValueError(f"Expected actions shaped [{self.num_envs}, 1, {ACTION_DIM}]")
            obs, reward, terminated, truncated, info = self.step(chunk_actions[:, 0])
            return [obs], reward[:, None], terminated[:, None], truncated[:, None], [info]

    return PandaCanSortEnv


def register() -> None:
    """Register the task and converters in every RLinf worker."""
    from rlinf.envs.isaaclab import REGISTER_ISAACLAB_ENVS
    from rlinf.models.embodiment.gr00t.simulation_io import ACTION_CONVERSION_N1D6, OBS_CONVERSION

    OBS_CONVERSION[CONVERTER] = convert_observations
    ACTION_CONVERSION_N1D6[CONVERTER] = convert_actions
    if TASK_ID not in REGISTER_ISAACLAB_ENVS:
        REGISTER_ISAACLAB_ENVS[TASK_ID] = _env_class()
