# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from h5py import Group
    from isaaclab.envs.mimic_env_cfg import MimicEnvCfg


def validate_mimic_annotations(episodes: Group, cfg: MimicEnvCfg) -> int:
    """Validate sequential Mimic boundaries against the registered environment config.

    Args:
        episodes: HDF5 `data` group containing annotated episodes.
        cfg: Environment config defining each end effector's ordered subtasks.

    Returns:
        Number of validated episodes.
    """
    if not cfg.subtask_configs or any(not subtasks for subtasks in cfg.subtask_configs.values()):
        raise ValueError("Mimic needs at least one subtask for each configured end effector.")
    if not len(episodes):
        raise ValueError("No annotated Mimic episodes.")
    for name, episode in episodes.items():
        try:
            action_count = len(episode["actions"])
        except KeyError as exc:
            raise ValueError(f"Invalid Mimic annotations in {name}: missing actions.") from exc
        for eef, subtasks in cfg.subtask_configs.items():
            start = 0
            previous_max_offset = 0
            for index, subtask in enumerate(subtasks):
                signal = subtask.subtask_term_signal
                context = f"Invalid Mimic annotations in {name}, end effector {eef}, subtask {index + 1}"
                if index == len(subtasks) - 1:
                    # Isaac Lab uses the episode length for the final subtask, not a signal.
                    end = action_count
                else:
                    if not signal:
                        raise ValueError(f"{context}: no termination signal configured for a nonfinal subtask.")
                    try:
                        values = np.asarray(episode[f"obs/datagen_info/subtask_term_signals/{signal}"]).reshape(-1)
                    except KeyError as exc:
                        raise ValueError(f"{context}: missing termination signal {signal!r}.") from exc
                    if not values.size or values.size != action_count or values[0] or not np.isin(values, (0, 1)).all():
                        raise ValueError(f"{context}: {signal!r} must be binary, initially false, and action-aligned.")
                    first_true = np.flatnonzero(values)
                    if not len(first_true):
                        raise ValueError(f"{context}: {signal!r} never becomes true.")
                    # Mimic's exclusive end index includes the first true action.
                    end = int(first_true[0]) + 1
                    context += f" ({signal})"
                if end <= start:
                    raise ValueError(f"{context}: end {end} must be greater than start {start}.")
                min_offset, max_offset = subtask.subtask_term_offset_range
                if index and end + min_offset <= start + previous_max_offset:
                    raise ValueError(f"{context}: termination offsets can leave an empty or reversed segment.")
                start = end
                previous_max_offset = max_offset
    return len(episodes)
