# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import json
import shutil
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import yaml

from isaaclab_arena.utils.sharpa_schema import (
    CAMERA_VIDEO_KEYS,
    FEATURE_GROUPS,
    FINGERS_VALID,
    HAND_ACTION_DIM,
    JOINT_FEATURE_GROUPS,
    RIGHT_ARM_CAMERA_VIDEO_KEYS,
    RIGHT_ARM_JOINT_FEATURE_GROUPS,
    WRIST_VALID,
)
from isaaclab_arena_gr00t.lerobot.config.dataset_config import Gr00tDatasetConfig
from isaaclab_arena_gr00t.lerobot.convert_hdf5_to_lerobot import (
    _resolve_video_pairs,
    convert_hdf5_to_lerobot,
    convert_trajectory_to_df,
    generate_modality,
    get_feature_info,
)
from isaaclab_arena_gr00t.lerobot.sharpa_dataset import validate_sharpa_annotations
from isaaclab_arena_gr00t.tests.utils.constants import TestConstants
from isaaclab_arena_gr00t.utils.io_utils import create_config_from_yaml

pytestmark = pytest.mark.gr00t_policy


@pytest.mark.parametrize("num_episodes_with_front_cam", [0, 1, 2])
def test_optional_front_camera(tmp_path, num_episodes_with_front_cam):
    hdf5_path = tmp_path / "demos.hdf5"
    with h5py.File(hdf5_path, "w") as hdf5_file:
        hdf5_data = hdf5_file.create_group("data")
        for index in range(2):
            cameras = hdf5_data.create_group(f"demo_{index}/camera_obs")
            cameras.create_dataset("robot_pov_cam_rgb", data=[0])
            cameras.create_dataset("left_wrist_cam_rgb", data=[0])
            cameras.create_dataset("right_wrist_cam_rgb", data=[0])
            if index < num_episodes_with_front_cam:
                cameras.create_dataset("front_cam_rgb", data=[0])

        gr1_dir = Path(TestConstants.repo_root) / "isaaclab_arena_gr00t" / "embodiments" / "gr1"
        config = Gr00tDatasetConfig(
            data_root=tmp_path,
            modality_template_path=gr1_dir / "modality_two_arm.json",
            info_template_path=gr1_dir / "info.json",
            policy_joints_config_path=gr1_dir / "gr00t_26dof_joint_space.yaml",
            action_joints_config_path=gr1_dir / "36dof_joint_space.yaml",
            state_joints_config_path=gr1_dir / "54dof_joint_space.yaml",
            hdf5_name=hdf5_path.name,
            pov_cam_name_sim=["robot_pov_cam_rgb", "left_wrist_cam_rgb", "right_wrist_cam_rgb"],
            video_name_lerobot=[
                "observation.images.ego_view",
                "observation.images.left_wrist",
                "observation.images.right_wrist",
            ],
            optional_video_cameras={"front_cam_rgb": "observation.images.front_view"},
        )
        video_pairs = _resolve_video_pairs(config, hdf5_data, list(hdf5_data))

    expected_pairs = list(zip(config.pov_cam_name_sim, config.video_name_lerobot))
    if num_episodes_with_front_cam == 2:
        expected_pairs.append(("front_cam_rgb", "observation.images.front_view"))
    assert video_pairs == expected_pairs
    assert generate_modality(config, video_pairs)["video"] == {
        video_key.rsplit(".", 1)[-1]: {"original_key": video_key} for _, video_key in expected_pairs
    }


def test_gr1_two_arm_requires_front_camera(tmp_path, monkeypatch):
    monkeypatch.chdir(TestConstants.repo_root)
    config_path = Path("isaaclab_arena_gr00t/lerobot/config/gr1_two_arm_config.yaml")
    config_values = yaml.safe_load(config_path.read_text())
    hdf5_path = tmp_path / "demos.hdf5"
    with h5py.File(hdf5_path, "w") as hdf5_file:
        camera_obs = hdf5_file.create_group("data/demo_0/camera_obs")
        for camera_name in ("robot_pov_cam_rgb", "left_wrist_cam_rgb", "right_wrist_cam_rgb"):
            camera_obs.create_dataset(camera_name, data=[0])

    config_values.update(data_root=tmp_path, hdf5_name=hdf5_path.name)
    config = Gr00tDatasetConfig(**config_values)
    with pytest.raises(KeyError, match="front_cam_rgb.*demo_0"):
        convert_hdf5_to_lerobot(config)
    assert not config.lerobot_data_dir.exists()

    with h5py.File(hdf5_path, "r+") as hdf5_file:
        hdf5_data = hdf5_file["data"]
        hdf5_data["demo_0/camera_obs"].create_dataset("front_cam_rgb", data=[0])
        video_pairs = _resolve_video_pairs(config, hdf5_data, ["demo_0"])

    assert video_pairs[-1] == ("front_cam_rgb", "observation.images.front_view")
    template = json.loads(Path(config.modality_template_path).read_text())
    assert generate_modality(config, video_pairs)["video"] == template["video"]


def test_sharpa_joint_dataset_requires_all_four_cameras(tmp_path, monkeypatch):
    monkeypatch.chdir(TestConstants.repo_root)
    config_path = Path("isaaclab_arena_gr00t/lerobot/config/sharpa_iiwa14_config.yaml")
    config_values = yaml.safe_load(config_path.read_text())
    hdf5_path = tmp_path / "sharpa_replay.hdf5"
    config = Gr00tDatasetConfig(**(config_values | {"data_root": tmp_path, "hdf5_name": hdf5_path.name}))
    expected_pairs = [(f"{name}_rgb", f"observation.images.{key}") for name, key in CAMERA_VIDEO_KEYS.items()]

    with h5py.File(hdf5_path, "w") as hdf5_file:
        cameras = hdf5_file.create_group("data/demo_0/camera_obs")
        for camera_name, _ in expected_pairs[:-1]:
            cameras.create_dataset(camera_name, data=[0])

    with pytest.raises(KeyError, match="front_cam_rgb.*demo_0"):
        convert_hdf5_to_lerobot(config)
    assert not config.lerobot_data_dir.exists()

    with h5py.File(hdf5_path, "r+") as hdf5_file:
        hdf5_file["data/demo_0/camera_obs"].create_dataset("front_cam_rgb", data=[0])
        video_pairs = _resolve_video_pairs(config, hdf5_file["data"], ["demo_0"])

    assert video_pairs == expected_pairs
    video = generate_modality(config, video_pairs)["video"]
    assert list(video) == list(CAMERA_VIDEO_KEYS.values())
    assert video == json.loads(Path(config.modality_template_path).read_text())["video"]


def test_sharpa_pose_conversion_and_validation(tmp_path, monkeypatch):
    monkeypatch.chdir(TestConstants.repo_root)
    config_path = Path("isaaclab_arena_gr00t/lerobot/config/sharpa_iiwa14_config.yaml")
    config_values = yaml.safe_load(config_path.read_text())
    config_values.update(
        feature_layout="sharpa_pose_v1",
        action_name_sim="actions",
        modality_template_path=Path(config_values["modality_template_path"]).with_name("modality.json"),
    )
    hdf5_path = tmp_path / "sharpa.hdf5"
    count = 8
    with h5py.File(hdf5_path, "w") as hdf5_file:
        demos = hdf5_file.create_group("data")
        episode = demos.create_group("demo_0")
        commands = np.zeros((count, 50), dtype=np.float32)
        commands[:, [6, 31]] = [-1, 1]  # Equivalent quaternion signs, canonicalized for training.
        commands[:, [7, 32]] = 2
        commands[:, [24, 49]] = [0, 3]  # Hold left while updating right.
        commands[:, 8:24] = 0.125
        commands[:, 33:49] = 0.25
        commands[:, [23, 48]] = [-0.1, 0.1]  # Distinct CMC_AA values must survive conversion.
        episode["actions"] = commands
        for name, width in FEATURE_GROUPS.items():
            state = np.zeros((count, width), dtype=np.float32)
            if name.endswith("palm_pose"):
                state[:, 6] = 1
            episode[f"obs/{name}"] = state

        config = Gr00tDatasetConfig(**(config_values | {"data_root": tmp_path, "hdf5_name": hdf5_path.name}))
        assert validate_sharpa_annotations(demos) == 1
        result = convert_trajectory_to_df(episode, 0, 0, config)
        assert result["length"] == count
        targets = np.stack(result["data"]["action"].to_numpy())
        assert targets.shape == (count, 46)
        np.testing.assert_array_equal(targets[:, [6, 29]], np.ones((count, 2)))
        np.testing.assert_array_equal(targets[:, 7:22], np.full((count, 15), 0.125))
        np.testing.assert_array_equal(targets[:, 30:45], np.full((count, 15), 0.25))
        np.testing.assert_allclose(targets[:, 22], -0.1)
        np.testing.assert_allclose(targets[:, 45], 0.1)
        episode["actions"][0, 7] = 1
        with pytest.raises(ValueError, match="legacy raw XR"):
            convert_trajectory_to_df(episode, 0, 0, config)
        with pytest.raises(ValueError, match=r"demo_0: .*legacy raw XR"):
            validate_sharpa_annotations(demos)


@pytest.mark.parametrize(
    "robot_type,joint_prefix", [("sharpa_iiwa14", "iiwa14_joint_"), ("sharpa_panda", "panda_joint")]
)
def test_sharpa_joint_conversion_uses_processed_targets_and_preserves_order(
    tmp_path, monkeypatch, robot_type, joint_prefix
):
    monkeypatch.chdir(TestConstants.repo_root)
    config_path = Path(f"isaaclab_arena_gr00t/lerobot/config/{robot_type}_config.yaml")
    config_values = yaml.safe_load(config_path.read_text())
    hdf5_path = tmp_path / "sharpa_replay.hdf5"
    count = 3
    width = sum(JOINT_FEATURE_GROUPS.values())
    targets = np.arange(count * width, dtype=np.float32).reshape(count, width)
    measured = targets + 0.5
    with h5py.File(hdf5_path, "w") as hdf5_file:
        episode = hdf5_file.create_group("data/demo_0")
        episode["actions"] = np.zeros((count, 50), dtype=np.float32)
        episode["processed_actions"] = targets
        config = Gr00tDatasetConfig(**(config_values | {"data_root": tmp_path, "hdf5_name": hdf5_path.name}))
        assert config.lerobot_data_dir.name == "lerobot"
        modality = generate_modality(config)
        offset = 0
        for name, size in JOINT_FEATURE_GROUPS.items():
            for group in ("state", "action"):
                assert (modality[group][name]["start"], modality[group][name]["end"]) == (offset, offset + size)
            episode[f"obs/{name}"] = measured[:, offset : offset + size]
            offset += size

        result = convert_trajectory_to_df(episode, 0, 0, config)
        assert result["length"] == count
        np.testing.assert_array_equal(np.stack(result["data"]["action"]), targets)
        np.testing.assert_array_equal(np.stack(result["data"]["observation.state"]), measured)
        features = get_feature_info(result["data"], {}, config)
        for feature in ("action", "observation.state"):
            names = features[feature]["names"]
            assert names[:7] == [f"left_{joint_prefix}{i}" for i in range(1, 8)]
            assert names[23:30] == [f"right_{joint_prefix}{i}" for i in range(1, 8)]

        del episode["obs/right_hand_joints"]
        with pytest.raises(ValueError, match="replay the source demos"):
            convert_trajectory_to_df(episode, 0, 0, config)


def test_sharpa_right_arm_conversion_and_annotation_validation(tmp_path, monkeypatch):
    monkeypatch.chdir(TestConstants.repo_root)
    config_path = Path("isaaclab_arena_gr00t/lerobot/config/sharpa_panda_right_arm_config.yaml")
    config_values = yaml.safe_load(config_path.read_text())
    hdf5_path = tmp_path / "right_arm_replay.hdf5"
    count = 3
    targets = np.arange(count * 23, dtype=np.float32).reshape(count, 23)
    measured = targets + 0.5
    with h5py.File(hdf5_path, "w") as hdf5_file:
        demos = hdf5_file.create_group("data")
        demo = demos.create_group("demo_0")
        packets = np.zeros((count, HAND_ACTION_DIM), dtype=np.float32)
        packets[:, 6] = 1
        packets[:, WRIST_VALID] = 2
        packets[:, FINGERS_VALID] = 3
        demo["actions"] = packets
        demo["obs/right_palm_pose"] = packets[:, :7]
        demo["obs/right_arm_joints"] = measured[:, :7]
        demo["obs/right_hand_joints"] = measured[:, 7:]
        demo["processed_actions"] = targets
        for camera in RIGHT_ARM_CAMERA_VIDEO_KEYS:
            demo[f"camera_obs/{camera}_rgb"] = np.zeros((count, 512, 512, 3), dtype=np.uint8)

        assert validate_sharpa_annotations(demos, right_arm_only=True) == 1
        with pytest.raises(ValueError, match=r"\(T, 50\)"):
            validate_sharpa_annotations(demos)

        config = Gr00tDatasetConfig(**(config_values | {"data_root": tmp_path, "hdf5_name": hdf5_path.name}))
        assert config.lerobot_data_dir == tmp_path / hdf5_path.stem / "lerobot"
        video_pairs = _resolve_video_pairs(config, demos, list(demos))
        modality = generate_modality(config, video_pairs)
        assert list(modality["video"]) == list(RIGHT_ARM_CAMERA_VIDEO_KEYS.values())
        for signal in ("state", "action"):
            assert list(modality[signal]) == list(RIGHT_ARM_JOINT_FEATURE_GROUPS)
            assert [(part["start"], part["end"]) for part in modality[signal].values()] == [(0, 7), (7, 23)]
        result = convert_trajectory_to_df(demo, 0, 0, config)
        np.testing.assert_array_equal(np.stack(result["data"]["action"]), targets)
        np.testing.assert_array_equal(np.stack(result["data"]["observation.state"]), measured)
        features = get_feature_info(result["data"], {}, config)
        for feature in ("action", "observation.state"):
            assert features[feature]["shape"] == (23,)
            assert features[feature]["names"][:7] == [f"right_panda_joint{i}" for i in range(1, 8)]
            assert all(name.startswith("right_") for name in features[feature]["names"])

        demo["camera_obs/left_wrist_cam_rgb"] = demo["camera_obs/right_wrist_cam_rgb"]
        with pytest.raises(ValueError, match="unexpected left_wrist_cam_rgb"):
            _resolve_video_pairs(config, demos, list(demos))
        del demo["camera_obs/left_wrist_cam_rgb"]
        del demo["camera_obs/front_cam_rgb"]
        with pytest.raises(KeyError, match="front_cam_rgb.*demo_0"):
            _resolve_video_pairs(config, demos, list(demos))

        demo["obs/left_arm_joints"] = measured[:, :7]
        with pytest.raises(ValueError, match="left-arm observations"):
            convert_trajectory_to_df(demo, 0, 0, config)
        del demo["obs/left_arm_joints"]
        del demo["processed_actions"]
        demo["processed_actions"] = np.zeros((count, 46), dtype=np.float32)
        with pytest.raises(ValueError, match=r"\(T, 23\)"):
            convert_trajectory_to_df(demo, 0, 0, config)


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


if __name__ == "__main__":
    test_g1_convert_hdf5_to_lerobot()
