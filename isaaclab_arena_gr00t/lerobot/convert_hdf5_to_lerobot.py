# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import h5py
import json
import multiprocessing as mp
import numpy as np
import shutil
import subprocess
import time
import traceback
from dataclasses import fields
from pathlib import Path
from queue import Empty
from tqdm import tqdm
from typing import Any

import imageio.v2 as imageio
import pandas as pd

from isaaclab_arena.utils.sharpa_schema import (
    JOINT_FEATURE_GROUPS,
    RIGHT_ARM_JOINT_NAMES_BY_EMBODIMENT,
    RIGHT_ARM_SIDES,
    SHARPA_LAYOUT,
    feature_names,
    joint_feature_names,
    right_arm_joint_feature_groups,
)
from isaaclab_arena_gr00t.lerobot.config.dataset_config import Gr00tDatasetConfig
from isaaclab_arena_gr00t.lerobot.sharpa_dataset import extract_sharpa_features, extract_sharpa_joint_features
from isaaclab_arena_gr00t.utils.image_conversion import resize_frames_with_padding
from isaaclab_arena_gr00t.utils.io_utils import (
    create_config_from_yaml,
    dump_json,
    dump_jsonl,
    load_json,
    load_robot_joints_config_from_yaml,
)
from isaaclab_arena_gr00t.utils.joints_conversion import remap_sim_joints_to_policy_joints
from isaaclab_arena_gr00t.utils.robot_eef_pose import EefPose
from isaaclab_arena_gr00t.utils.robot_joints import JointsAbsPosition

_SHARPA_JOINT_LAYOUTS = ("sharpa_joint", "sharpa_right_arm_joint")


def _get_video_pairs(config: Gr00tDatasetConfig) -> list[tuple[str, str]]:
    """Return (simulation camera key, LeRobot video key) pairs for one or more cameras."""
    camera_names = config.pov_cam_name_sim
    video_names = config.video_name_lerobot
    camera_names = list(camera_names) if isinstance(camera_names, (list, tuple)) else [camera_names]
    video_names = list(video_names) if isinstance(video_names, (list, tuple)) else [video_names]

    if len(camera_names) != len(video_names):
        raise ValueError(
            "pov_cam_name_sim and video_name_lerobot must contain the same number of entries "
            f"(got {len(camera_names)} and {len(video_names)})."
        )
    if not camera_names or any(not name for name in camera_names + video_names):
        raise ValueError("Camera and video key lists must be non-empty and contain no empty values.")
    if len(set(camera_names)) != len(camera_names):
        raise ValueError("pov_cam_name_sim contains duplicate camera keys.")
    if len(set(video_names)) != len(video_names):
        raise ValueError("video_name_lerobot contains duplicate video keys.")

    return list(zip(camera_names, video_names))


def _resolve_video_pairs(
    config: Gr00tDatasetConfig, hdf5_data: h5py.Group, trajectory_ids: list[str]
) -> list[tuple[str, str]]:
    """Validate required cameras and include optional cameras present in every selected episode."""
    video_pairs = _get_video_pairs(config)
    for trajectory_id in trajectory_ids:
        camera_obs = hdf5_data[trajectory_id].get("camera_obs", {})
        if config.feature_layout == "sharpa_right_arm_joint" and "left_wrist_cam_rgb" in camera_obs:
            raise ValueError(f"Right-arm replay {trajectory_id!r} contains an unexpected left_wrist_cam_rgb camera.")
        for camera_name, video_name in video_pairs:
            if camera_name not in camera_obs:
                raise KeyError(
                    f"Camera '{camera_name}' configured for video '{video_name}' "
                    f"is missing from trajectory '{trajectory_id}'. Available cameras: {list(camera_obs)}"
                )

    camera_names, video_names = map(set, zip(*video_pairs))
    for camera_name, video_name in config.optional_video_cameras.items():
        if not camera_name or not video_name or camera_name in camera_names or video_name in video_names:
            raise ValueError(f"Empty or duplicate optional camera/video key: {camera_name!r} -> {video_name!r}")
        camera_names.add(camera_name)
        video_names.add(video_name)
        present = sum(f"{trajectory_id}/camera_obs/{camera_name}" in hdf5_data for trajectory_id in trajectory_ids)
        if not present:
            continue
        if present == len(trajectory_ids):
            video_pairs.append((camera_name, video_name))
        else:
            print(f"Skipping optional camera '{camera_name}': found in {present}/{len(trajectory_ids)} episodes.")
    return video_pairs


def generate_modality(config: Gr00tDatasetConfig, video_pairs: list[tuple[str, str]] | None = None) -> dict[str, Any]:
    """Load the modality template with video entries matching the videos being converted."""
    if video_pairs is None:
        video_pairs = _get_video_pairs(config)
    modality = load_json(config.modality_template_path)
    if config.feature_layout in _SHARPA_JOINT_LAYOUTS:
        feature_groups = (
            right_arm_joint_feature_groups(config.robot_type)
            if config.feature_layout == "sharpa_right_arm_joint"
            else JOINT_FEATURE_GROUPS
        )
        expected_slices = {}
        index = 0
        for name, width in feature_groups.items():
            expected_slices[name] = (index, index + width)
            index += width
        for group in ("state", "action"):
            actual_slices = {name: (spec["start"], spec["end"]) for name, spec in modality[group].items()}
            if actual_slices != expected_slices:
                raise ValueError(
                    f"Modality template {config.modality_template_path} has incorrect {group} slices for "
                    f"{config.feature_layout!r}: expected {expected_slices}, got {actual_slices}."
                )
    modality["video"] = {}
    for _, video_key in video_pairs:
        modality_name = video_key.rsplit(".", 1)[-1]
        assert modality_name not in modality["video"], f"Duplicate video modality name: {modality_name}"
        modality["video"][modality_name] = {"original_key": video_key}
    return modality


def wait_for_video_completion(video_path: str, max_wait_time: int = 60, check_interval: float = 0.5) -> bool:
    """
    Wait for a video file to be completely written and accessible.

    Args:
        video_path: Path to the video file.
        max_wait_time: Maximum time to wait in seconds.
        check_interval: How often to check the file status in seconds.

    Returns:
        True if video is complete and accessible, False if timeout.
    """
    video_path = Path(video_path)
    start_time = time.time()

    while time.time() - start_time < max_wait_time:
        # Check if file exists
        if not video_path.exists():
            time.sleep(check_interval)
            continue

        # Check if file is still being written by checking if size is stable
        try:
            size1 = video_path.stat().st_size
            time.sleep(check_interval)
            size2 = video_path.stat().st_size

            # If size is stable and > 0, file is likely complete
            if size1 == size2 and size1 > 0:
                # Try to open file to ensure it's not locked
                try:
                    with open(video_path, "rb") as f:
                        # Try to read first few bytes to ensure file is accessible
                        f.read(1024)
                    return True
                except OSError:
                    # File still locked, continue waiting
                    pass
        except OSError:
            # File might be in process of being created
            pass

        time.sleep(check_interval)

    return False


def get_video_metadata(video_path: str) -> dict[str, Any] | None:
    """
    Get video metadata in the specified format with robust file completion checking.

    Args:
        video_path: Path to the video file.

    Returns:
        Video metadata including shape, names, and video_info, or None if an error occurs.
    """
    # Wait for video file to be completely written
    if not wait_for_video_completion(video_path, max_wait_time=60):
        print(f"Timeout waiting for video completion: {video_path}")
        return None

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=height,width,codec_name,pix_fmt,r_frame_rate",
        "-of",
        "json",
        video_path,
    ]

    try:
        output = subprocess.check_output(cmd).decode("utf-8")
        probe_data = json.loads(output)
        stream = probe_data["streams"][0]

        # Parse frame rate (comes as fraction like "15/1")
        num, den = map(int, stream["r_frame_rate"].split("/"))
        fps = num / den

        # Check for audio streams
        audio_cmd = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "json",
            video_path,
        ]
        audio_output = subprocess.check_output(audio_cmd).decode("utf-8")
        audio_data = json.loads(audio_output)
        has_audio = len(audio_data.get("streams", [])) > 0

        metadata = {
            "dtype": "video",
            "shape": [stream["height"], stream["width"], 3],  # Assuming 3 channels
            "names": ["height", "width", "channel"],
            "video_info": {
                "video.width": stream["width"],
                "video.height": stream["height"],
                "video.fps": fps,
                "video.codec": stream["codec_name"],
                "video.pix_fmt": stream["pix_fmt"],
                "video.channels": 3,
                "video.is_depth_map": False,
                "has_audio": has_audio,
            },
        }

        print(f"Successfully extracted metadata for {video_path}")
        return metadata

    except subprocess.CalledProcessError as e:
        print(f"Error running ffprobe: {e}")
        return None
    except json.JSONDecodeError as e:
        print(f"Error parsing ffprobe output: {e}")
        return None


def get_feature_info(
    step_data: pd.DataFrame, video_paths: dict[str, str], config: Gr00tDatasetConfig
) -> dict[str, Any]:
    """
    Get feature info from each frame of the video.

    Args:
        step_data: DataFrame containing data of an episode.
        video_paths: Dictionary mapping video keys to their file paths.
        config: Configuration object containing dataset and path information.
    Returns:
        Dictionary containing feature information for each column and video.
    """
    if config.feature_layout == "sharpa_pose":
        feature_labels = feature_names()
    elif config.feature_layout == "sharpa_right_arm_joint":
        arm_joint_names = RIGHT_ARM_JOINT_NAMES_BY_EMBODIMENT[config.robot_type]
        feature_labels = joint_feature_names(arm_joint_names, sides=RIGHT_ARM_SIDES)
    elif config.feature_layout == "sharpa_joint":
        feature_labels = SHARPA_LAYOUT.joint_feature_names()
    else:
        policy_joints_config = load_robot_joints_config_from_yaml(config.policy_joints_config_path)
        feature_labels = [name for group in policy_joints_config.values() for name in group]
    features = {}
    for video_key, video_path in video_paths.items():
        video_metadata = get_video_metadata(video_path)
        features[video_key] = video_metadata
    assert isinstance(step_data, pd.DataFrame)
    for column in step_data.columns:
        column_data = np.stack(step_data[column], axis=0)
        shape = column_data.shape
        if len(shape) == 1:
            shape = (1,)
        else:
            shape = shape[1:]
        features[column] = {
            "dtype": column_data.dtype.name,
            "shape": shape,
        }
        # State & action
        if column in [config.lerobot_keys["state"], config.lerobot_keys["action"]]:
            dof = column_data.shape[1]
            assert dof == len(feature_labels)
            features[column]["names"] = feature_labels

    return features


def _extract_aligned_sharpa_features(trajectory, config: Gr00tDatasetConfig) -> tuple[np.ndarray, np.ndarray]:
    if config.feature_layout in _SHARPA_JOINT_LAYOUTS:
        return extract_sharpa_joint_features(
            trajectory,
            config.action_name_sim,
            right_arm_only=config.feature_layout == "sharpa_right_arm_joint",
            right_arm_embodiment=config.robot_type,
        )
    return extract_sharpa_features(trajectory, config.action_name_sim)


def extract_teleop_command(trajectory: h5py.Dataset, teleop_key: str, config: Gr00tDatasetConfig) -> dict[str, Any]:
    """
    Extract the teleop command from the trajectory.
    """
    assert "action" in trajectory.keys()
    assert teleop_key in config.hdf5_keys
    teleop_command = trajectory["action"][config.hdf5_keys[teleop_key]][:-1]
    return [row for row in teleop_command]


def generate_info(
    total_episodes: int,
    total_frames: int,
    total_tasks: int,
    total_videos: int,
    total_chunks: int,
    config: Gr00tDatasetConfig,
    step_data: pd.DataFrame,
    video_paths: dict[str, str],
) -> dict[str, Any]:
    """
    Generate the info.json data field.

    Args:
        total_episodes: Total number of episodes in the dataset.
        total_frames: Total number of frames across all episodes.
        total_tasks: Total number of tasks in the dataset.
        total_videos: Total number of videos in the dataset.
        total_chunks: Total number of data chunks.
        config: Configuration object containing dataset and path information.
        step_data: DataFrame containing step data for an example episode.
        video_paths: Dictionary mapping video keys to their file paths.

    Returns:
        Dictionary containing the info.json data field.
    """

    info_template = load_json(config.info_template_path)

    info_template["robot_type"] = config.robot_type
    info_template["total_episodes"] = total_episodes
    info_template["splits"] = {"train": f"0:{total_episodes}"}
    info_template["total_frames"] = total_frames
    info_template["total_tasks"] = total_tasks
    info_template["total_videos"] = total_videos
    info_template["total_chunks"] = total_chunks
    info_template["chunks_size"] = config.chunks_size
    info_template["fps"] = config.fps

    info_template["data_path"] = config.data_path
    info_template["video_path"] = config.video_path

    features = get_feature_info(step_data, video_paths, config)

    info_template["features"] = features
    return info_template


def write_video_job(queue: mp.Queue, error_queue: mp.Queue, config: Gr00tDatasetConfig) -> None:
    """
    Write frames to videos in mp4 format.

    Args:
        queue: Multiprocessing queue containing video frame data to be written.
        error_queue: Multiprocessing queue for reporting errors from worker processes.
        config: Configuration object containing dataset and path information.

    Returns:
        None
    """
    while True:
        job = queue.get()
        if job is None:
            break
        try:
            video_path, frames, fps, video_type = job
            if video_type == "image":
                # Create parent directory if it doesn't exist
                video_path.parent.mkdir(parents=True, exist_ok=True)
                assert (
                    frames.shape[1:] == config.original_image_size
                ), f"frames.shape[1:] {frames.shape[1:]} != config.original_image_size {config.original_image_size}"
                if config.target_image_size != config.original_image_size:
                    frames = resize_frames_with_padding(
                        frames, target_image_size=config.target_image_size, bgr_conversion=False, pad_img=True
                    )
                # h264 codec encoding
                imageio.mimwrite(video_path, frames, fps=fps, codec="libx264")

        except Exception as e:
            # Get the traceback and put in error queue
            error_msg = f"Error creating video {video_path}: {e}\n{traceback.format_exc()}"
            print(error_msg)
            error_queue.put(error_msg)


def convert_trajectory_to_df(
    trajectory: h5py.Dataset,
    episode_index: int,
    index_start: int,
    config: Gr00tDatasetConfig,
) -> dict[str, Any]:
    """
    Convert a single trajectory from HDF5 to a pandas DataFrame.

    Args:
        trajectory: HDF5 dataset containing trajectory data.
        episode_index: Index of the current episode.
        index_start: Starting index for the episode.
        config: Configuration object containing dataset and path information.

    Returns:
        Dictionary containing the DataFrame, annotation set, and episode length.
    """

    return_dict = {}
    data = {}

    if config.feature_layout != "joints":
        state, action = _extract_aligned_sharpa_features(trajectory, config)
        data[config.lerobot_keys["state"]] = list(state)
        data[config.lerobot_keys["action"]] = list(action)
        joint_keys = ()
    else:
        policy_modality_config = load_json(config.modality_template_path)
        policy_joints_config = load_robot_joints_config_from_yaml(config.policy_joints_config_path)
        action_joints_config = load_robot_joints_config_from_yaml(config.action_joints_config_path)
        state_joints_config = load_robot_joints_config_from_yaml(config.state_joints_config_path)
        joint_keys = config.hdf5_keys.items()

    for key, hdf5_key_name in joint_keys:
        if key not in ["state", "action"]:
            continue
        lerobot_key_name = config.lerobot_keys[key]
        # state
        if key == "state":
            assert hdf5_key_name in trajectory["obs"].keys()
            joints = trajectory["obs"][hdf5_key_name]
        # action target
        else:
            assert hdf5_key_name in trajectory.keys()
            joints = trajectory[hdf5_key_name]
        # state
        if key == "state":
            # NOTE(xinjieyao, 2025-09-25): remove the last obs due to Lab reports observations
            joints = joints[:-1]
            input_joints_config = state_joints_config
        # action target
        elif key == "action":
            # NOTE(xinjieyao, 2025-09-25): remove the last idle action due to Lab reports actions
            joints = joints[:-1]
            input_joints_config = action_joints_config
        else:
            raise ValueError(f"Unknown key: {key}")
        assert joints.ndim == 2
        assert joints.shape[1] == len(input_joints_config)

        # 1.1. Remap the joints from Lab order to the LeRobot-GR00T order
        joints = JointsAbsPosition.from_array(joints, input_joints_config, device="cpu")
        remapped_joints = remap_sim_joints_to_policy_joints(joints, policy_joints_config)

        # 1.2. Fill in the missing joints with zeros
        ordered_joints = []
        for joint_group in policy_modality_config[key].keys():
            # NOTE(xinjieyao, 2025-09-25): Those are not joint position commands, which do not need remapping orders
            if (
                joint_group == "left_wrist_pose"
                or joint_group == "right_wrist_pose"
                or joint_group == "base_height_command"
                or joint_group == "navigate_command"
                or joint_group == "torso_orientation_rpy_command"
            ):
                continue
            num_joints = (
                policy_modality_config[key][joint_group]["end"] - policy_modality_config[key][joint_group]["start"]
            )

            if joint_group not in remapped_joints.keys():
                remapped_joints[joint_group] = np.zeros(
                    (joints.get_joints_pos().shape[0], num_joints), dtype=np.float64
                )
            else:
                assert remapped_joints[joint_group].shape[1] == num_joints
            ordered_joints.append(remapped_joints[joint_group])

        # 1.3. Concatenate the arrays for parquets
        concatenated = np.concatenate(ordered_joints, axis=1)
        data[lerobot_key_name] = [row for row in concatenated]

    assert len(data[config.lerobot_keys["action"]]) == len(data[config.lerobot_keys["state"]])
    length = len(data[config.lerobot_keys["action"]])
    data["timestamp"] = np.arange(length).astype(np.float64) * (1.0 / config.fps)

    """Get eef pose for state/action from HDF5 file(optional)"""

    for key in ["obs", "action"]:
        # break for loop if key not in trajectory.keys()
        if key not in trajectory.keys():
            continue
        eef_pose = {}
        for side in ["left", "right"]:
            if f"{side}_eef_pos" in config.hdf5_keys and f"{side}_eef_quat" in config.hdf5_keys:
                side_eef_pos = trajectory[key][config.hdf5_keys[f"{side}_eef_pos"]]
                side_eef_quat = trajectory[key][config.hdf5_keys[f"{side}_eef_quat"]]
                side_eef_pose = EefPose.from_array(side_eef_pos[:-1], side_eef_quat[:-1], device="cpu")
                eef_pose[side] = side_eef_pose.get_eef_pose()
        if "left" in eef_pose and "right" in eef_pose:
            eef_pose = np.concatenate([eef_pose["left"].numpy(), eef_pose["right"].numpy()], axis=1).astype(np.float64)

            assert eef_pose.shape == (length, 14), f"{eef_pose.shape} != ({length}, 14)"
            assert f"{key}_eef_pose" in config.lerobot_keys, f"{key}_eef_pose not in config.lerobot_keys"
            lerobot_key_name = config.lerobot_keys[f"{key}_eef_pose"]
            data[lerobot_key_name] = [row for row in eef_pose]

    """Get teleop command for action from HDF5 file(optional)"""

    teleop_command_keys = [
        "teleop_base_height_command",
        "teleop_navigate_command",
        "teleop_torso_orientation_rpy_command",
    ]
    for teleop_key in teleop_command_keys:
        if teleop_key in config.hdf5_keys:
            assert teleop_key in config.lerobot_keys
            data[config.lerobot_keys[teleop_key]] = extract_teleop_command(trajectory, teleop_key, config)

    # 2. Get the annotation
    assert "annotation" in config.lerobot_keys
    annotation_keys = config.lerobot_keys["annotation"]
    # task selection
    data[annotation_keys[0]] = np.ones(length, dtype=int) * config.task_index

    # 3. Other data
    data["episode_index"] = np.ones(length, dtype=int) * episode_index
    data["task_index"] = np.ones(length, dtype=int) * config.task_index
    data["index"] = np.arange(length, dtype=int) + index_start
    data["frame_index"] = np.arange(length, dtype=int)
    # last frame is successful
    reward = np.zeros(length, dtype=np.float64)
    reward[-1] = 1
    done = np.zeros(length, dtype=bool)
    done[-1] = True
    data["next.reward"] = reward
    data["next.done"] = done
    data["observation.img_state_delta"] = np.zeros(length, dtype=np.float64)

    dataframe = pd.DataFrame(data)

    return_dict["data"] = dataframe
    return_dict["length"] = length
    return_dict["annotation"] = set(data[annotation_keys[0]])
    return return_dict


def convert_hdf5_to_lerobot(config: Gr00tDatasetConfig, *, skip_failed_episodes: bool = False):
    """
    Convert the MimcGen HDF5 dataset to Gr00t-LeRobot format.

    Args:
        config: Configuration object containing dataset and path information.
        skip_failed_episodes: Skip episodes with a false HDF5 success attribute. Keep unlabeled episodes.
    """
    assert Path(config.hdf5_file_path).exists()
    hdf5_handler = h5py.File(config.hdf5_file_path, "r")
    hdf5_data = hdf5_handler["data"]
    trajectory_ids = []
    for trajectory_id in hdf5_data:
        if skip_failed_episodes and not hdf5_data[trajectory_id].attrs.get("success", True):
            print(f"Skipping trajectory {trajectory_id}: success=False")
            continue
        trajectory_ids.append(trajectory_id)
    if not trajectory_ids:
        print("No trajectories to convert.")
        hdf5_handler.close()
        return

    try:
        if config.feature_layout == "sharpa_right_arm_joint":
            replay_embodiment = json.loads(hdf5_data.attrs.get("metadata", "{}")).get("embodiment")
            if replay_embodiment is None and config.robot_type == "sharpa_panda_right_arm":
                # Existing Panda camera replays predate the embodiment metadata.
                replay_embodiment = config.robot_type
            if replay_embodiment != config.robot_type:
                raise ValueError(
                    f"Expected a replay recorded on {config.robot_type!r}, but HDF5 embodiment is "
                    f"{replay_embodiment!r}. Replay on the target arm before converting."
                )
        video_pairs = _resolve_video_pairs(config, hdf5_data, trajectory_ids)
        modality = generate_modality(config, video_pairs)
        if config.feature_layout != "joints":
            for trajectory_id in trajectory_ids:
                trajectory = hdf5_data[trajectory_id]
                try:
                    _, action = _extract_aligned_sharpa_features(trajectory, config)
                    for camera, _ in video_pairs:
                        frames = trajectory["camera_obs"][camera]
                        expected_shape = (len(action), *config.original_image_size)
                        if frames.shape != expected_shape or frames.dtype != np.uint8:
                            raise ValueError(f"Expected uint8 {camera} shape {expected_shape}, got {frames.shape}.")
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"Invalid Sharpa replay episode {trajectory_id}: {exc}") from exc
    except Exception:
        hdf5_handler.close()
        raise

    # Create a queue to communicate with the worker processes
    max_queue_size = 10
    num_workers = 4
    queue = mp.Queue(maxsize=max_queue_size)
    error_queue = mp.Queue()  # for error handling
    # Start the worker processes
    workers = []
    for _ in range(num_workers):
        worker = mp.Process(target=write_video_job, args=(queue, error_queue, config))
        worker.start()
        workers.append(worker)

    # 1. Generate meta/ folder
    config.lerobot_data_dir.mkdir(parents=True, exist_ok=True)
    lerobot_meta_dir = config.lerobot_data_dir / "meta"
    lerobot_meta_dir.mkdir(parents=True, exist_ok=True)

    tasks = {}
    tasks.update({config.task_index: f"{config.language_instruction}"})

    # 2. Generate data/
    total_length = 0
    example_data = None
    video_paths = {}

    episodes_info = []
    for trajectory_id in tqdm(trajectory_ids):
        episode_index = len(episodes_info)
        try:
            trajectory = hdf5_data[trajectory_id]

            df_ret_dict = convert_trajectory_to_df(
                trajectory=trajectory, episode_index=episode_index, index_start=total_length, config=config
            )
        except Exception as e:
            print(f"Error loading trajectory {trajectory_id}: {e}")
            continue

        # 2.1. Save the episode data
        dataframe = df_ret_dict["data"]
        episode_chunk = episode_index // config.chunks_size
        save_relpath = config.data_path.format(episode_chunk=episode_chunk, episode_index=episode_index)
        save_path = config.lerobot_data_dir / save_relpath
        save_path.parent.mkdir(parents=True, exist_ok=True)
        dataframe.to_parquet(save_path)

        # 2.2. Update total length, episodes_info
        length = df_ret_dict["length"]
        total_length += length
        episodes_info.append({
            "episode_index": episode_index,
            "tasks": [tasks[task_index] for task_index in df_ret_dict["annotation"]],
            "length": length,
        })
        # 2.3. Generate videos/
        camera_obs = trajectory["camera_obs"]
        for camera_name, video_name in video_pairs:
            new_video_relpath = config.video_path.format(
                episode_chunk=episode_chunk, video_key=video_name, episode_index=episode_index
            )
            new_video_path = config.lerobot_data_dir / new_video_relpath
            video_paths.setdefault(video_name, new_video_path)

            frames = np.array(camera_obs[camera_name])
            # Legacy joint datasets omit the final frame; Sharpa replay emits one frame per action.
            if config.feature_layout == "joints":
                frames = frames[:-1]
            assert len(frames) == length, (
                f"Camera '{camera_name}' has {len(frames)} frames, expected {length} "
                f"for trajectory '{trajectory_id}'."
            )
            queue.put((new_video_path, frames, config.fps, "image"))

        if example_data is None:
            example_data = df_ret_dict

    # 3. Generate the rest of meta/
    # 3.1. Generate tasks.json
    tasks_path = lerobot_meta_dir / config.tasks_fname
    task_jsonlines = [{"task_index": task_index, "task": task} for task_index, task in tasks.items()]
    dump_jsonl(task_jsonlines, tasks_path)

    # 3.2. Generate episodes.jsonl
    episodes_path = lerobot_meta_dir / config.episodes_fname
    dump_jsonl(episodes_info, episodes_path)

    # 3.3. Generate modality.json
    modality_path = lerobot_meta_dir / config.modality_fname
    dump_json(modality, modality_path, indent=4)

    try:
        # Stop the workers and check errors after the final encode has finished.
        for _ in range(num_workers):
            queue.put(None)
        for worker in workers:
            worker.join()
        while True:
            try:
                error_message = error_queue.get_nowait()
            except Empty:
                break
            if config.feature_layout != "joints":
                raise RuntimeError(error_message)
            print(f"Error in worker process for video creation: {error_message}")
        if config.feature_layout != "joints" and any(worker.exitcode != 0 for worker in workers):
            raise RuntimeError("A Sharpa video worker exited before completing conversion.")

        # 3.4. Generate info.json (AFTER all videos are created)
        info_json = generate_info(
            total_episodes=len(episodes_info),
            total_frames=total_length,
            total_tasks=len(tasks),
            total_videos=len(episodes_info) * len(video_pairs),
            total_chunks=(len(episodes_info) + config.chunks_size - 1) // config.chunks_size,
            step_data=example_data["data"],
            video_paths=video_paths,
            config=config,
        )
        dump_json(info_json, lerobot_meta_dir / "info.json", indent=4)
        print("Successfully generated info.json with video metadata!")

        # Close the HDF5 file handler
        hdf5_handler.close()

    except Exception as e:
        print(f"Error in main process: {e}")
        # Make sure to clean up even if there's an error
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join()
        hdf5_handler.close()
        raise  # Re-raise the exception after cleanup


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Convert Dataset from HDF5 to GR00T LeRobot Format")
    parser.add_argument("--yaml_file", help="Path to YAML configuration file", required=True)
    parser.add_argument("--hdf5_name", help="Input HDF5 filename (overrides YAML)")
    parser.add_argument("--language_instruction", help="Task instruction (overrides YAML)")
    parser.add_argument(
        "--skip_failed_episodes",
        action="store_true",
        help="Skip episodes with HDF5 success=False; keep episodes without a success attribute.",
    )
    args = parser.parse_args()

    config = create_config_from_yaml(args.yaml_file, Gr00tDatasetConfig, args.hdf5_name, args.language_instruction)
    # Print the config
    print("\n" + "=" * 50)
    print("GR00T LEROBOT DATASET CONFIGURATION:")
    print("=" * 50)
    for field in fields(Gr00tDatasetConfig):
        if field.init:  # Only show init fields
            value = getattr(config, field.name)
            print(f"  {field.name}: {value}")
    print("=" * 50 + "\n")
    convert_hdf5_to_lerobot(config, skip_failed_episodes=args.skip_failed_episodes)
