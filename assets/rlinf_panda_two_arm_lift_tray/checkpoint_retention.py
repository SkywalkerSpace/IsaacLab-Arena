# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Save critic warmup completion and retain the latest three periodic checkpoints."""

from functools import wraps
from pathlib import Path
from shutil import rmtree


def _checkpoint_dir(runner, *, warmup: bool = False) -> Path:
    logger = runner.cfg.runner.logger
    root = Path(logger.log_path) / logger.experiment_name / "checkpoints"
    if warmup:
        root /= "_warmup"  # RLinf resume expects the last component to be global_step_<int>.
    return root / f"global_step_{runner.global_step}"


def install_checkpoint_retention() -> None:
    """Install checkpoint scheduling and retention in the RLinf 0.3.0 training driver."""
    from rlinf.runners.embodied_runner import EmbodiedRunner

    maybe_eval_and_checkpoint = EmbodiedRunner._maybe_eval_and_checkpoint
    save_checkpoint = EmbodiedRunner._save_checkpoint

    @wraps(maybe_eval_and_checkpoint)
    def check_warmup_and_run(runner, step: int) -> dict:
        # Both RLinf training loops call this after all actor ranks finish the round.
        warmup_step = getattr(runner, "_arena_warmup_checkpoint_step", None)
        if runner.cfg.actor.optim.critic_warmup_steps and warmup_step is None:
            if not any(runner.actor.is_critic_warmup_active().wait()):
                checkpoint = _checkpoint_dir(runner, warmup=True)
                actor_path = checkpoint / "actor"
                actor_path.mkdir(parents=True)
                runner.logger.info(f"Saving critic warmup checkpoint: {checkpoint}")
                runner.actor.save_checkpoint(str(actor_path), runner.global_step).wait()
                runner._arena_warmup_checkpoint_step = runner.global_step
        return maybe_eval_and_checkpoint(runner, step)

    @wraps(save_checkpoint)
    def save_and_prune(runner) -> None:
        interval = runner.cfg.runner.save_interval
        if interval <= 0 or runner.global_step % interval:
            return  # RLinf also requests a save on the final step; keep only periodic saves.
        if runner.cfg.actor.optim.critic_warmup_steps:
            warmup_step = getattr(runner, "_arena_warmup_checkpoint_step", None)
            if warmup_step is None or runner.global_step <= warmup_step:
                return  # No resumable save during warmup, and no duplicate at completion.

        save_checkpoint(runner)  # RLinf waits for all actor ranks to finish saving.
        checkpoint = _checkpoint_dir(runner)
        assert checkpoint.is_dir() and not checkpoint.is_symlink(), f"Expected checkpoint directory: {checkpoint}"

        # Track only regular saves made by this runner. Warmup and resume sources are not pruned.
        saved = vars(runner).setdefault("_arena_saved_checkpoints", [])
        if checkpoint not in saved:
            saved.append(checkpoint)
        while len(saved) > 3:
            old_checkpoint = saved[0]
            rmtree(old_checkpoint)
            saved.pop(0)
            runner.logger.info(f"Removed old checkpoint: {old_checkpoint}")

    EmbodiedRunner._maybe_eval_and_checkpoint = check_warmup_and_run
    EmbodiedRunner._save_checkpoint = save_and_prune
