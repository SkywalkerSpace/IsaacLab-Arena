# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Batch two-arm Arena tasks behind one RLinf environment ID."""

import re
from functools import partial
from importlib import import_module

import torch
from omegaconf import OmegaConf
from panda_two_arm_lift_tray_rlinf import ACTION_DIM, ACTION_HORIZON, CAMERA_VIDEO_KEYS
from panda_two_arm_lift_tray_rlinf import TASK_ID as LIFT_TRAY_ID
from panda_two_arm_lift_tray_rlinf import _CanonicalJointEnv, _env_class, success_reward
from panda_two_arm_lift_tray_rlinf import register as register_lift_tray

TASK_ID = "panda_two_arm_multitask"


def select_tasks(cfg, num_envs):
    """Validate the task list and resolve the layout for this worker."""
    tasks = cfg.get("tasks")
    if not OmegaConf.is_list(tasks):
        raise ValueError("env.tasks must be a list of task mappings")
    if not tasks:
        raise ValueError("env.tasks must contain at least one task")
    ids = set()
    for task in tasks:
        if not OmegaConf.is_dict(task):
            raise ValueError("Each task must be a mapping")
        task_id = task.get("id")
        if not isinstance(task_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", task_id) or task_id in ids:
            raise ValueError(f"Expected a unique task id using letters, digits, '_' or '-'; got {task_id!r}")
        ids.add(task_id)
        count = task.get("num_envs")
        if type(count) is not int or count < 1:
            raise ValueError(f"{task_id}: num_envs must be a positive integer")
        instruction = task.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError(f"{task_id}: instruction must be nonempty")
        factory = task.get("factory")
        if factory is None and task_id != LIFT_TRAY_ID:
            raise ValueError(f"{task_id}: specify factory as 'python.module:function'")
        if factory is not None and (
            not isinstance(factory, str) or not re.fullmatch(r"\w+(\.\w+)*:\w+", factory)
        ):
            raise ValueError(f"{task_id}: invalid factory {factory!r}; expected 'python.module:function'")
        if "kwargs" in task and not OmegaConf.is_dict(task.kwargs):
            raise ValueError(f"{task_id}: kwargs must be a mapping")

    if cfg.get("is_eval", False):
        selected = cfg.get("task_filter")
        for task in tasks:
            if task.id == selected:
                return [(task, num_envs)]
        raise ValueError(f"Unknown eval task {selected!r}; choose from {sorted(ids)}")

    layout = [(task, task.num_envs) for task in tasks]
    if sum(count for _, count in layout) != num_envs:
        raise ValueError(f"Sum of tasks[].num_envs must equal env.train.total_num_envs ({num_envs})")
    return layout


def _build_lift_tray(*, seed, randomize_object_poses, **kwargs):
    from isaaclab_arena_environments.panda_two_arm_lift_tray_environment import (
        PandaTwoArmLiftTrayEnvironment,
        PandaTwoArmLiftTrayEnvironmentCfg,
    )

    cfg = PandaTwoArmLiftTrayEnvironmentCfg(
        control_mode="joint",
        enable_cameras=True,
        randomize_object_poses=randomize_object_poses,
        randomization_seed=seed,
        **kwargs,
    )
    return PandaTwoArmLiftTrayEnvironment().build(cfg)


def _make_sim(task, num_envs, seed, randomize, camera_size, max_episode_steps):
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(headless=True, enable_cameras=True, device="cuda:0", multi_gpu=False)
    try:
        from isaaclab.managers import RewardTermCfg
        from isaaclab.utils import configclass

        from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
        from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
        from isaaclab_arena.utils.physics_backend import PhysicsBackend

        factory = _build_lift_tray
        if spec := task.get("factory"):
            module, _, name = spec.partition(":")
            factory = getattr(import_module(module), name)
        arena = factory(seed=seed, randomize_object_poses=randomize, **task.get("kwargs", {}))
        builder = ArenaEnvBuilder(
            arena,
            ArenaEnvBuilderCfg(
                num_envs=num_envs,
                seed=seed,
                solve_relations=False,
                device="cuda:0",
                presets=PhysicsBackend.PHYSX,
                language_instruction=task["instruction"],
            ),
        )
        cfg, kwargs = builder.compose_manager_cfg()
        for name in CAMERA_VIDEO_KEYS:
            camera = getattr(cfg.scene, name, None)
            if camera is None:
                raise ValueError(f"{task['id']}: missing required camera {name}")
            camera.height = camera.width = camera_size
        if getattr(cfg.terminations, "success", None) is None:
            raise ValueError(f"{task['id']}: expected a termination term named 'success'")

        @configclass
        class RewardsCfg:
            # IsaacLab scales reward terms by the physics timestep times decimation.
            success = RewardTermCfg(func=success_reward, weight=1.0 / (cfg.sim.dt * cfg.decimation))

        cfg.rewards = RewardsCfg()
        cfg.compute_final_obs = True
        env = builder.make_registered(env_cfg=cfg, env_kwargs=kwargs, render_mode="rgb_array").unwrapped
        if env.max_episode_length > max_episode_steps:
            raise ValueError(f"{task['id']}: raise max_episode_steps to at least {env.max_episode_length}")
        return _CanonicalJointEnv(env), launcher.app
    except Exception:
        launcher.app.close()
        raise


def _task_env_class():
    from rlinf.envs.isaaclab.venv import SubProcIsaacLabEnv

    class TaskEnv(_env_class()):
        def _make_env_function(self):
            return partial(
                _make_sim,
                OmegaConf.to_container(self.cfg.task, resolve=True),
                self.num_envs,
                self.seed,
                self.cfg.randomize_object_poses,
                self.cfg.camera_size,
                self.cfg.max_episode_steps,
            )

        def _init_isaaclab_env(self):
            self.env = SubProcIsaacLabEnv(self._make_env_function())
            # Check startup via the pipe before using reset(), which waits on a queue even if init failed.
            try:
                self.env.device()
            except (EOFError, OSError) as exc:
                self.env.isaac_lab_process.join()
                raise RuntimeError(f"Isaac Sim failed to start task {self.cfg.task.id!r}; see worker logs") from exc
            self.env.reset(seed=self.seed)

    return TaskEnv


def _merge_observations(observations):
    merged = {
        key: torch.cat([obs[key] for obs in observations]) for key in ("main_images", "extra_view_images", "states")
    }
    merged["task_descriptions"] = [prompt for obs in observations for prompt in obs["task_descriptions"]]
    return merged


class PandaTwoArmMultitaskEnv:
    """Keep each task in an independent simulator and concatenate in stable slot order."""

    def __init__(self, cfg, num_envs, seed_offset, total_num_processes, worker_info):
        if total_num_processes != 1:
            raise ValueError("The multi-task bridge requires one env worker and one rollout pipeline stage")
        if cfg.video_cfg.save_video or cfg.get("episode_video", False) or cfg.get("enable_offload", False):
            raise ValueError("The multi-task bridge does not support video or env offload")
        if cfg.action_steps != ACTION_HORIZON:
            raise ValueError(f"The multi-task bridge requires {ACTION_HORIZON}-step action chunks")
        self.num_envs = num_envs
        self.children = []
        self.counts = []
        layout = select_tasks(cfg, num_envs)
        task_env_cls = _task_env_class()
        try:
            child_defaults = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
            for index, (task, count) in enumerate(layout):
                child_cfg = OmegaConf.merge(
                    child_defaults,
                    {
                        "init_params": {"id": task.id, "task_description": task.instruction},
                        "task": OmegaConf.to_container(task, resolve=True),
                    },
                )
                child = task_env_cls(child_cfg, count, seed_offset + index, total_num_processes, worker_info)
                self.children.append(child)
                self.counts.append(count)
        except Exception:
            self.close()
            raise

    def reset(self):
        observations = [child.reset()[0] for child in self.children]
        return _merge_observations(observations), {}

    def chunk_step(self, actions):
        if actions.shape != (self.num_envs, ACTION_HORIZON, ACTION_DIM):
            raise ValueError(f"Expected actions shaped [{self.num_envs}, {ACTION_HORIZON}, {ACTION_DIM}]")
        action_batches = actions.split(self.counts)
        results = [child.chunk_step(chunk) for child, chunk in zip(self.children, action_batches, strict=True)]
        obs_lists, rewards, terminations, truncations, info_lists = zip(*results, strict=True)
        observations = [obs[-1] for obs in obs_lists]
        obs = _merge_observations(observations)
        terminated, truncated = torch.cat(terminations), torch.cat(truncations)
        masks = [(term | trunc)[:, -1] for term, trunc in zip(terminations, truncations, strict=True)]
        final_info = {}
        episodes = [infos[-1]["final_info"]["episode"] for infos in info_lists if "final_info" in infos[-1]]
        if episodes:
            # RLinf masks episode metrics by the last done column. Keep them batch-aligned
            # even if a child completed no episodes in this chunk.
            episode = {}
            for key, example in episodes[0].items():
                parts = []
                for count, infos in zip(self.counts, info_lists, strict=True):
                    if "final_info" in infos[-1]:
                        parts.append(infos[-1]["final_info"]["episode"][key])
                    else:
                        parts.append(example.new_zeros((count, *example.shape[1:])))
                episode[key] = torch.cat(parts)
            final_obs = dict(obs)
            for key in ("main_images", "extra_view_images", "states"):
                final = obs[key].clone()
                for slots, mask, infos in zip(final.split(self.counts), masks, info_lists, strict=True):
                    if "final_observation" in infos[-1]:
                        slots[mask] = infos[-1]["final_observation"][key][mask]
                final_obs[key] = final
            done = (terminated | truncated)[:, -1]
            final_info = {
                "final_observation": final_obs,
                "final_info": {"episode": episode},
                "_final_info": done,
                "_final_observation": done,
                "_elapsed_steps": done,
            }
        return [obs], torch.cat(rewards), terminated, truncated, [final_info]

    def update_reset_state_ids(self):
        for child in self.children:
            child.update_reset_state_ids()

    def close(self):
        for child in self.children:
            child.close()
        self.children.clear()


def register():
    from rlinf.envs.isaaclab import REGISTER_ISAACLAB_ENVS

    register_lift_tray()
    REGISTER_ISAACLAB_ENVS[TASK_ID] = PandaTwoArmMultitaskEnv
