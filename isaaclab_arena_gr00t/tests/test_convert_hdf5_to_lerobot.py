# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from isaaclab_arena_gr00t.lerobot.config.dataset_config import Gr00tDatasetConfig
from isaaclab_arena_gr00t.lerobot.convert_hdf5_to_lerobot import (
    convert_hdf5_to_lerobot,
    convert_trajectory_to_df,
    generate_modality,
    get_feature_info,
)
from isaaclab_arena_gr00t.lerobot.sharpa_dataset import extract_sharpa_features
from isaaclab_arena_gr00t.tests.utils.constants import TestConstants
from isaaclab_arena_gr00t.utils.io_utils import create_config_from_yaml

pytestmark = pytest.mark.gr00t_policy


def test_g1_convert_hdf5_to_lerobot():
    # Load expected data for comparison
    expected_g1_parquet = pd.read_parquet(
        TestConstants.test_data_dir + "/test_g1_locomanip_lerobot/data/chunk-000/episode_000000.parquet"
    )
    g1_ds_config = create_config_from_yaml(
        TestConstants.test_data_dir + "/test_g1_locomanip_lerobot/test_g1_locomanip_config.yaml", Gr00tDatasetConfig
    )

    # Clean up any existing output directory
    if g1_ds_config.lerobot_data_dir.exists():

        shutil.rmtree(g1_ds_config.lerobot_data_dir)

    # Run conversion
    convert_hdf5_to_lerobot(g1_ds_config)

    # assert it has episodes.jsonl file
    assert (g1_ds_config.lerobot_data_dir / "meta" / "episodes.jsonl").exists()

    # assert it has tasks.jsonl file
    assert (g1_ds_config.lerobot_data_dir / "meta" / "tasks.jsonl").exists()

    # assert it has info.json file
    assert (g1_ds_config.lerobot_data_dir / "meta" / "info.json").exists()

    # assert it has modality.json file
    assert (g1_ds_config.lerobot_data_dir / "meta" / "modality.json").exists()

    # assert it has data/ folder has parquet files
    parquet_files = list((g1_ds_config.lerobot_data_dir / "data").glob("**/*.parquet"))
    assert len(parquet_files) == 1

    # assert it has videos/ folder has mp4 files
    mp4_files = list((g1_ds_config.lerobot_data_dir / "videos").glob("**/*.mp4"))
    assert len(mp4_files) == 1
    # check parquet file contains expected columns
    actual_df = pd.read_parquet(parquet_files[0])
    expected_columns = set(expected_g1_parquet.columns)
    actual_columns = set(actual_df.columns)
    assert expected_columns.issubset(actual_columns), f"Missing columns: {expected_columns - actual_columns}"
    # check parquet file data is the same as expected
    assert actual_df.equals(expected_g1_parquet)

    # remove lerobot_data_dir
    shutil.rmtree(g1_ds_config.lerobot_data_dir.parent)


@pytest.mark.parametrize("right_arm_only", [False, True])
def test_sharpa_joint_rows_and_modality(tmp_path, right_arm_only):
    template_dir = Path(__file__).resolve().parents[1] / "embodiments" / "sharpa_panda"
    (tmp_path / "replay.hdf5").touch()
    config = Gr00tDatasetConfig(
        data_root=tmp_path,
        hdf5_name="replay.hdf5",
        feature_layout="sharpa_right_arm_joint" if right_arm_only else "sharpa_joint",
        robot_type="sharpa_panda_right_arm" if right_arm_only else "sharpa_panda",
        info_template_path=template_dir / "info.json",
        modality_template_path=template_dir / (
            "modality_right_arm_joint.json" if right_arm_only else "modality_joint.json"
        ),
    )
    sides = ("right",) if right_arm_only else ("left", "right")
    width = 29 if right_arm_only else 58
    state = np.arange(2 * width, dtype=np.float32).reshape(2, width)
    action = state + 100
    obs = {}
    for side_idx, side in enumerate(sides):
        start = 29 * side_idx
        obs[f"{side}_arm_joints"] = state[:, start : start + 7]
        obs[f"{side}_hand_joints"] = state[:, start + 7 : start + 29]
    replay = {"obs": obs, "processed_actions": action}
    rows = convert_trajectory_to_df(replay, 0, 0, config)["data"]
    np.testing.assert_array_equal(np.stack(rows["observation.state"]), state)
    np.testing.assert_array_equal(np.stack(rows["action"]), action)

    modality = generate_modality(config)
    features = get_feature_info(rows, {}, config)
    for group, key in [("state", "observation.state"), ("action", "action")]:
        names = features[key]["names"]
        assert features[key]["shape"] == (width,)
        for side_idx, side in enumerate(sides):
            hand = modality[group][f"{side}_hand_joints"]
            assert (hand["start"], hand["end"]) == (29 * side_idx + 7, 29 * (side_idx + 1))
            hand_names = names[hand["start"] : hand["end"]]
            assert hand_names[0] == f"{side}_1_thumb_CMC_FE"
            assert hand_names[1] == f"{side}_thumb_CMC_AA"
            assert hand_names[17] == f"{side}_5_pinky_CMC"
            assert hand_names[-1] == f"{side}_pinky_DIP"

    legacy_width = 23 if right_arm_only else 46
    replay["processed_actions"] = action[:, :legacy_width]
    with pytest.raises(ValueError, match="22-axis hands"):
        convert_trajectory_to_df(replay, 0, 0, config)


@pytest.mark.parametrize("right_arm_only", [False, True])
def test_sharpa_pose_packets_strip_flags_and_keep_all_22_hand_targets(right_arm_only):
    sides = ("right",) if right_arm_only else ("left", "right")
    packets = np.zeros((1, len(sides), 31), dtype=np.float32)
    obs = {}
    for side_idx, side in enumerate(sides):
        packets[:, side_idx, 6] = 1  # Identity XYZW quaternion.
        packets[:, side_idx, 7] = 2  # Robot command mode.
        packets[:, side_idx, 8:30] = np.arange(22) + 100 * side_idx
        packets[:, side_idx, 30] = 3  # Arm and finger command mask.
        obs[f"{side}_palm_pose"] = packets[:, side_idx, :7]
        hand_obs = f"{side}_hand_joints" if right_arm_only else f"{side}_hand"
        obs[hand_obs] = packets[:, side_idx, 8:30]
    trajectory = {"obs": obs, "actions": packets.reshape(1, -1)}
    state, action = extract_sharpa_features(trajectory, "actions", right_arm_only=right_arm_only)
    expected = np.concatenate((packets[..., :7], packets[..., 8:30]), axis=-1).reshape(1, -1)
    np.testing.assert_array_equal(action, expected)
    np.testing.assert_array_equal(state, expected)

    trajectory["actions"] = packets[..., :25].reshape(1, -1)
    with pytest.raises(ValueError, match="22-axis hands"):
        extract_sharpa_features(trajectory, "actions", right_arm_only=right_arm_only)


if __name__ == "__main__":
    test_g1_convert_hdf5_to_lerobot()
