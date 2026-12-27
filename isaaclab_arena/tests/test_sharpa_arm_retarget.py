# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import json

import h5py
import numpy as np
import pytest
import torch

from isaaclab_arena.environments.sharpa_arm_retarget import _restore_task_state, read_commands, validate_source


def test_retarget_preserves_target_arm_and_restores_task_articulation(tmp_path):
    with h5py.File(tmp_path / "panda.hdf5", "x") as file:
        source = file.create_group("initial_state")
        source["articulation/right_arm/joint_position"] = np.zeros(29)
        source["articulation/drawer/joint_position"] = np.array([0.2])
        source["rigid_object/can/root_pose"] = np.array([[0.25, 0.35, 1.0, 0.0, 0.0, 0.0, 1.0]])
        target_arm = torch.ones(1, 28)
        target = {
            "articulation": {
                "right_arm": {"joint_position": target_arm},
                "drawer": {"joint_position": torch.zeros(1, 1)},
            },
            "rigid_object": {"can": {"root_pose": torch.zeros(1, 7)}},
        }
        restored = _restore_task_state(target, source)
        assert restored["articulation"]["right_arm"]["joint_position"] is target_arm
        torch.testing.assert_close(restored["articulation"]["drawer"]["joint_position"], torch.tensor([[0.2]]))
        torch.testing.assert_close(restored["rigid_object"]["can"]["root_pose"][0, :3], torch.tensor([0.25, 0.35, 1.0]))
        del source["articulation/drawer/joint_position"]
        with pytest.raises(ValueError, match="articulation/drawer/joint_position"):
            _restore_task_state(target, source)


def test_retarget_rejects_wrong_task_time_and_raw_xr(tmp_path):
    with h5py.File(tmp_path / "panda.hdf5", "x") as file:
        file.attrs["format_version"] = 1
        data = file.create_group("data")
        data.attrs["env_args"] = json.dumps(
            {"env_name": "panda_one_arm_can_sort_random", "sim_args": {"dt": 0.005, "decimation": 4}}
        )
        validate_source(file, "sharpa_one_arm_can_sort_random", 0.02)
        with pytest.raises(ValueError, match="same task"):
            validate_source(file, "sharpa_one_arm_pouring", 0.02)
        with pytest.raises(ValueError, match="timestep"):
            validate_source(file, "sharpa_one_arm_can_sort_random", 0.04)

        commands = np.zeros((2, 31), dtype=np.float32)
        commands[:, 6:8] = (1, 2)  # Identity XYZW quaternion, absolute command mode.
        commands[:, -1] = (0, 3)
        np.testing.assert_array_equal(read_commands(commands), commands)
        commands[1, 7] = 1  # Raw tracked XR packet.
        with pytest.raises(ValueError, match="mode 2"):
            read_commands(commands)
