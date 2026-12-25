# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Validate the multi-task launcher configuration before starting Ray."""

import os
import sys
from importlib.metadata import version
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from panda_two_arm_multitask_rlinf import ACTION_HORIZON, TASK_ID, register, select_tasks
from preflight import check_checkpoint, check_eagle_config

CONFIG_NAME = "isaaclab_ppo_gr00t_n1d6_panda_two_arm"


def main():
    if sys.platform != "linux" or sys.version_info[:2] != (3, 12):
        raise RuntimeError("Use the Linux IsaacLab Python 3.12 environment")
    if version("rlinf") != "0.3.0":
        raise RuntimeError("This bridge requires RLinf 0.3.0")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The config requires CUDA with BF16 support")
    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parent), version_base="1.1"):
        cfg = compose(config_name=CONFIG_NAME)

    if cfg.cluster.num_nodes != 1 or cfg.rollout.pipeline_stage_num != 1:
        raise ValueError("The multi-task bridge requires one node and one rollout stage")
    if cfg.actor.model.num_action_chunks != ACTION_HORIZON:
        raise ValueError(f"Expected {ACTION_HORIZON}-step GR00T action chunks")
    for mode in ("train", "eval"):
        env = cfg.env[mode]
        if env.env_type != "isaaclab" or env.init_params.id != TASK_ID:
            raise ValueError(f"env.{mode} must select the {TASK_ID} IsaacLab bridge")
        if type(env.total_num_envs) is not int or env.total_num_envs < 1:
            raise ValueError(f"env.{mode}.total_num_envs must be a positive integer")
        if env.max_steps_per_rollout_epoch <= 0 or env.max_steps_per_rollout_epoch % ACTION_HORIZON:
            raise ValueError(f"env.{mode}.max_steps_per_rollout_epoch must be a positive multiple of {ACTION_HORIZON}")
        layout = select_tasks(env, env.total_num_envs)
        print(f"{mode}: " + ", ".join(f"{task.id}={slots}" for task, slots in layout), flush=True)

    if weights := os.environ.get("ARENA_RLINF_EVAL_WEIGHTS"):
        if not Path(weights).is_file():
            raise ValueError("ARENA_RLINF_EVAL_WEIGHTS must point to full_weights.pt")
    if resume := os.environ.get("ARENA_RLINF_RESUME_DIR"):
        if not (Path(resume) / "actor").is_dir():
            raise ValueError("ARENA_RLINF_RESUME_DIR must point to a global_step_N directory with actor/ inside")
    check_checkpoint(Path(cfg.actor.model.model_path), Path(cfg.actor.model.processor_path))
    register()
    check_eagle_config()
    print("Preflight passed (no simulator started)", flush=True)


if __name__ == "__main__":
    main()
