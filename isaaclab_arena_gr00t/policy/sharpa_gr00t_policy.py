# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import numpy as np
import torch

from isaaclab_arena.assets.register import register_policy
from isaaclab_arena.policy.policy_base import PolicyBase, PolicyCfg
from isaaclab_arena.utils.sharpa_schema import (
    CAMERA_VIDEO_KEYS,
    JOINT_ACTION_TERMS,
    JOINT_FEATURE_GROUPS,
    LANGUAGE_KEY,
    RIGHT_ARM_CAMERA_VIDEO_KEYS,
    RIGHT_ARM_JOINT_FEATURE_GROUPS,
    SIDES,
    right_arm_joint_feature_groups,
)

_JOINT_TERM_WIDTHS = {
    term: JOINT_FEATURE_GROUPS[f"{side}_arm_joints"] + JOINT_FEATURE_GROUPS[f"{side}_hand_joints"]
    for side, term in zip(SIDES, JOINT_ACTION_TERMS, strict=True)
}


@dataclass
class SharpaGr00tPolicyCfg(PolicyCfg):
    remote_host: str = "127.0.0.1"
    remote_port: int = 5555
    remote_timeout_ms: int = 30000
    action_chunk_length: int = 16
    language_instruction: str | None = None


@dataclass
class SharpaRightArmGr00tPolicyCfg(SharpaGr00tPolicyCfg):
    """Configure a right-arm Panda–Sharpa checkpoint."""


@dataclass
class SharpaAuboI5RightArmGr00tPolicyCfg(SharpaGr00tPolicyCfg):
    """Configure a right-arm Aubo I5–Sharpa checkpoint."""


class _SharpaJointRollout:
    """Single-environment closed-loop GR00T inference with absolute Sharpa joint targets."""

    _joint_feature_groups: dict[str, int]
    _joint_term_widths: dict[str, int]
    _camera_video_keys: dict[str, str]
    _legacy_video_keys: list[str] | None = None

    def __init__(self, config: SharpaGr00tPolicyCfg):
        import zmq
        from gr00t.policy.server_client import PolicyClient

        super().__init__(config)
        if config.action_chunk_length <= 0 or config.remote_timeout_ms <= 0:
            raise ValueError("action_chunk_length and remote_timeout_ms must be positive.")
        self._client = PolicyClient(host=config.remote_host, port=config.remote_port, strict=False)
        # The pinned PolicyClient stores timeout_ms but does not apply it to its socket.
        self._client.socket.setsockopt(zmq.LINGER, 0)
        self._client.socket.setsockopt(zmq.RCVTIMEO, config.remote_timeout_ms)
        self._client.socket.setsockopt(zmq.SNDTIMEO, config.remote_timeout_ms)
        self.task_description = config.language_instruction
        self._chunk = None
        self._index = 0
        expected = {
            "state": list(self._joint_feature_groups),
            "action": list(self._joint_feature_groups),
            "language": [LANGUAGE_KEY],
        }
        try:
            actual = self._client.get_modality_config()
            video_keys = list(actual["video"].modality_keys) if "video" in actual else []
            camera_by_video_key = {key: name for name, key in self._camera_video_keys.items()}
            expected_video_keys = list(camera_by_video_key)
            # Preserve the checkpoint's video order, but only accept known Sharpa layouts.
            if sorted(video_keys) != sorted(expected_video_keys) and video_keys != self._legacy_video_keys:
                expected_layout = str(expected_video_keys)
                if self._legacy_video_keys is not None:
                    expected_layout += f" or legacy {self._legacy_video_keys}"
                raise ValueError(
                    f"Wrong checkpoint modality for 'video'; server returned {video_keys}, "
                    f"expected {expected_layout}. Check the checkpoint served on "
                    f"{config.remote_host}:{config.remote_port}."
                )
            self._video_cameras = {key: camera_by_video_key[key] for key in video_keys}
            for group, keys in expected.items():
                actual_keys = list(actual[group].modality_keys) if group in actual else []
                if actual_keys != keys:
                    raise ValueError(
                        f"Wrong checkpoint modality for {group!r}; server returned {actual_keys}, expected {keys}."
                    )
        except BaseException:
            self.close()
            raise

    @property
    def is_remote(self) -> bool:
        return True

    def set_task_description(self, task_description: str | None) -> str:
        text = self.config.language_instruction or task_description
        if not text:
            raise ValueError("Sharpa evaluation requires a language instruction.")
        self.task_description = text
        return text

    def reset(self, env_ids=None) -> None:
        self._chunk = None
        self._index = 0

    def close(self) -> None:
        self._client = None
        self.reset()

    def get_action(self, env, observation) -> torch.Tensor:
        base = env.unwrapped
        manager = base.action_manager
        action_terms = {name: manager.get_term(name).action_dim for name in manager.active_terms}
        term_widths = self._joint_term_widths
        expected_dim = sum(term_widths.values())
        if base.num_envs != 1 or action_terms != term_widths or manager.total_action_dim != expected_dim:
            raise ValueError(
                "Sharpa rollout requires --num_envs 1 and --control_mode joint without OpenXR; "
                f"got num_envs={base.num_envs}, action_terms={action_terms}, "
                f"total_action_dim={manager.total_action_dim}; "
                f"expected action_terms={term_widths}, total_action_dim={expected_dim}."
            )
        if self._chunk is None or self._index >= self._chunk.shape[1]:
            self._chunk = self._predict(observation, base.device)
            self._index = 0
        action = self._chunk[:, self._index]
        self._index += 1
        if tuple(action_terms) == tuple(term_widths):
            return action
        # The model emits canonical blocks; Isaac Lab consumes manager order.
        blocks = action.split(tuple(term_widths.values()), dim=-1)
        by_term = dict(zip(term_widths, blocks, strict=True))
        return torch.cat([by_term[name] for name in action_terms], dim=-1)

    def _predict(self, observation, device) -> torch.Tensor:
        if self._client is None or self.task_description is None:
            raise RuntimeError("The Sharpa policy must be connected and have a task instruction before inference.")
        video = {}
        camera_obs = observation.get("camera_obs", {})
        for video_key, camera_name in self._video_cameras.items():
            obs_key = f"{camera_name}_rgb"
            if obs_key not in camera_obs:
                raise ValueError(f"Missing camera observation {obs_key!r} for checkpoint video key {video_key!r}.")
            rgb = camera_obs[obs_key][..., :3].detach().cpu().numpy()
            if rgb.shape != (1, 512, 512, 3) or rgb.dtype != np.uint8:
                raise ValueError(f"Expected a uint8 (1, 512, 512, 3) {obs_key}, got {rgb.shape}/{rgb.dtype}.")
            video[video_key] = rgb[:, None]
        state = {}
        for key, width in self._joint_feature_groups.items():
            values = observation["policy"][key].detach().cpu().numpy().astype(np.float32, copy=False)
            if values.shape != (1, width) or not np.isfinite(values).all():
                raise ValueError(f"Invalid state group {key!r}: expected (1, {width}) finite values.")
            state[key] = values[:, None]
        action, _ = self._client.get_action({
            "video": video,
            "state": state,
            "language": {LANGUAGE_KEY: [[self.task_description]]},
        })
        horizon = None
        joint_targets = []
        for key, width in self._joint_feature_groups.items():
            values = np.asarray(action[key], dtype=np.float32)
            if values.ndim != 3 or values.shape[0] != 1 or values.shape[-1] != width or not values.shape[1]:
                raise ValueError(
                    f"Invalid predicted action group {key!r}: expected (1, T, {width}) with T > 0, got {values.shape}. "
                    "Use a checkpoint trained for the same arm and 22-axis Sharpa hand layout."
                )
            if not np.isfinite(values).all() or horizon not in (None, values.shape[1]):
                raise ValueError(f"Non-finite or misaligned predicted action group {key!r}.")
            horizon = values.shape[1]
            joint_targets.append(values[:, : self.config.action_chunk_length])
        return torch.as_tensor(np.concatenate(joint_targets, axis=-1), device=device)


@register_policy
class SharpaGr00tPolicy(_SharpaJointRollout, PolicyBase[SharpaGr00tPolicyCfg]):
    """Run a bimanual Sharpa checkpoint with 58 joint targets."""

    name = "sharpa_gr00t"
    _joint_feature_groups = JOINT_FEATURE_GROUPS
    _joint_term_widths = _JOINT_TERM_WIDTHS
    _camera_video_keys = CAMERA_VIDEO_KEYS
    _legacy_video_keys = [CAMERA_VIDEO_KEYS["front_cam"]]


@register_policy
class SharpaRightArmGr00tPolicy(_SharpaJointRollout, PolicyBase[SharpaRightArmGr00tPolicyCfg]):
    """Run a right-arm Panda–Sharpa checkpoint with three cameras and 29 joint targets."""

    name = "sharpa_right_arm_gr00t"
    _joint_feature_groups = RIGHT_ARM_JOINT_FEATURE_GROUPS
    _joint_term_widths = {"right_joint_pos": sum(_joint_feature_groups.values())}
    _camera_video_keys = RIGHT_ARM_CAMERA_VIDEO_KEYS


@register_policy
class SharpaAuboI5RightArmGr00tPolicy(_SharpaJointRollout, PolicyBase[SharpaAuboI5RightArmGr00tPolicyCfg]):
    """Run a right-arm Aubo I5–Sharpa checkpoint with three cameras and 28 joint targets."""

    name = "sharpa_aubo_i5_right_arm_gr00t"
    _joint_feature_groups = right_arm_joint_feature_groups("sharpa_aubo_i5_right_arm")
    _joint_term_widths = {"right_joint_pos": sum(_joint_feature_groups.values())}
    _camera_video_keys = RIGHT_ARM_CAMERA_VIDEO_KEYS
