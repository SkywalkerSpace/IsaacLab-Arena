# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import h5py
import pytest

from isaaclab_arena.environments.mimic_dataset import validate_mimic_annotations


def _subtask(signal, offsets=(0, 0)):
    return SimpleNamespace(subtask_term_signal=signal, subtask_term_offset_range=offsets)


def test_mimic_boundaries_follow_each_end_effectors_config(tmp_path):
    place = SimpleNamespace(
        subtask_configs={"left": [_subtask("left_pick"), _subtask(None)], "right": [_subtask("right_pick"), _subtask(None)]}
    )
    lift = SimpleNamespace(
        subtask_configs={"tool": [_subtask("right_pick"), _subtask("placed"), _subtask(None)]}
    )
    with h5py.File(tmp_path / "annotated.hdf5", "w") as dataset:
        demos = dataset.create_group("data")
        episode = demos.create_group("demo_0")
        episode.create_dataset("actions", dtype="f4", shape=(6, 1))
        signals = episode.create_group("obs/datagen_info/subtask_term_signals")
        signals["left_pick"] = [0, 1, 0, 0, 0, 0]
        signals["right_pick"] = [0, 0, 1, 0, 0, 0]
        signals["placed"] = [0, 0, 0, 1, 0, 0]
        assert validate_mimic_annotations(demos, place) == 1
        assert validate_mimic_annotations(demos, lift) == 1

        signals["placed"][:] = signals["right_pick"][:]
        assert validate_mimic_annotations(demos, place) == 1  # An unconfigured signal is ignored.
        with pytest.raises(ValueError, match=r"demo_0, end effector tool, subtask 2 \(placed\): end 3 .* start 3"):
            validate_mimic_annotations(demos, lift)

        del signals["placed"]
        with pytest.raises(ValueError, match=r"end effector tool, subtask 2: missing termination signal 'placed'"):
            validate_mimic_annotations(demos, lift)
        signals["right_pick"][:] = [0, 0, 0, 0, 0, 1]
        with pytest.raises(ValueError, match=r"end effector right, subtask 2: end 6 .* start 6"):
            validate_mimic_annotations(demos, place)


def test_mimic_boundaries_account_for_configured_offsets(tmp_path):
    cfg = SimpleNamespace(subtask_configs={"tool": [_subtask("picked", (0, 1)), _subtask(None)]})
    with h5py.File(tmp_path / "annotated.hdf5", "w") as dataset:
        demos = dataset.create_group("data")
        episode = demos.create_group("demo_0")
        episode.create_dataset("actions", dtype="f4", shape=(4, 1))
        episode["obs/datagen_info/subtask_term_signals/picked"] = [0, 0, 1, 0]
        with pytest.raises(ValueError, match="termination offsets can leave an empty or reversed segment"):
            validate_mimic_annotations(demos, cfg)
