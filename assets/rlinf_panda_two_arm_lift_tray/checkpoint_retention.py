# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Keep the latest two checkpoints and comparison milestones from the current run."""

from functools import wraps
from pathlib import Path
from shutil import rmtree


def install_checkpoint_retention() -> None:
    """Add retention to the RLinf 0.3.0 runner in the training driver only."""
    from rlinf.runners.embodied_runner import EmbodiedRunner

    save_checkpoint = EmbodiedRunner._save_checkpoint

    @wraps(save_checkpoint)
    def save_and_prune(runner) -> None:
        cfg = runner.cfg
        warmup = cfg.actor.optim.critic_warmup_steps
        if warmup:
            chunks_per_env = cfg.env.train.max_steps_per_rollout_epoch // cfg.actor.model.num_action_chunks
            chunks_per_round = chunks_per_env * cfg.env.train.total_num_envs * cfg.env.train.rollout_epoch
            updates_per_round = chunks_per_round // cfg.actor.global_batch_size * cfg.algorithm.update_epoch
            if runner.global_step * updates_per_round < warmup:
                runner.logger.info("Skipping checkpoint during critic-only warmup (not resumable in RLinf 0.3).")
                return

        # RLinf waits for the actor save to finish before returning from this method.
        save_checkpoint(runner)
        logger = runner.cfg.runner.logger
        checkpoint = Path(logger.log_path) / logger.experiment_name / "checkpoints" / f"global_step_{runner.global_step}"
        if not checkpoint.is_dir() or checkpoint.is_symlink():
            raise RuntimeError(f"Expected a newly saved checkpoint directory: {checkpoint}")

        # Only prune saves made by this runner, never a resume source or other run.
        saved = vars(runner).setdefault("_arena_saved_checkpoints", [])
        if checkpoint not in saved:
            saved.append(checkpoint)
        milestones = {f"global_step_{step}" for step in cfg.runner.get("retain_checkpoint_steps", [])}
        for old_checkpoint in saved[:-2]:
            if old_checkpoint.name in milestones:
                continue
            rmtree(old_checkpoint)
            saved.remove(old_checkpoint)
            runner.logger.info(f"Removed old checkpoint: {old_checkpoint}")

    EmbodiedRunner._save_checkpoint = save_and_prune
