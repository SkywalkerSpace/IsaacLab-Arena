# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Keep the latest two checkpoints from the current Panda training run."""

from functools import wraps
from pathlib import Path
from shutil import rmtree


def install_checkpoint_retention() -> None:
    """Add retention to the RLinf 0.3.0 runner in the training driver only."""
    from rlinf.runners.embodied_runner import EmbodiedRunner

    save_checkpoint = EmbodiedRunner._save_checkpoint

    @wraps(save_checkpoint)
    def save_and_prune(runner) -> None:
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
        while len(saved) > 2:
            oldest = saved[0]
            rmtree(oldest)
            saved.pop(0)
            runner.logger.info(f"Removed old checkpoint: {oldest}")

    EmbodiedRunner._save_checkpoint = save_and_prune
