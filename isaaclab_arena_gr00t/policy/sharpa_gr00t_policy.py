# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import numpy as np
import torch

from isaaclab_arena.assets.register import register_policy
from isaaclab_arena.policy.policy_base import PolicyBase, PolicyCfg
from isaaclab_arena.utils.sharpa_iiwa14_schema import (
    CAMERA_VIDEO_KEYS,
    JOINT_ACTION_TERMS,
    JOINT_FEATURE_GROUPS,
    LANGUAGE_KEY,
    SIDES,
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


@register_policy
class SharpaGr00tPolicy(PolicyBase[SharpaGr00tPolicyCfg]):
    """Single-environment closed-loop GR00T inference with absolute Sharpa joint targets."""

    name = "sharpa_gr00t"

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
            "state": list(JOINT_FEATURE_GROUPS),
            "action": list(JOINT_FEATURE_GROUPS),
            "language": [LANGUAGE_KEY],
        }
        try:
            actual = self._client.get_modality_config()
            video_keys = list(actual["video"].modality_keys) if "video" in actual else []
            camera_by_video_key = {key: name for name, key in CAMERA_VIDEO_KEYS.items()}
            four_view_keys = list(camera_by_video_key)
            legacy_keys = [CAMERA_VIDEO_KEYS["front_cam"]]
            # Preserve the checkpoint's video order, but only accept known Sharpa layouts.
            if sorted(video_keys) != sorted(four_view_keys) and video_keys != legacy_keys:
                raise ValueError(
                    f"Wrong checkpoint modality for 'video'; server returned {video_keys}, "
                    f"expected {four_view_keys} or legacy {legacy_keys}. Check the checkpoint served on "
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
        expected_dim = sum(_JOINT_TERM_WIDTHS.values())
        if base.num_envs != 1 or action_terms != _JOINT_TERM_WIDTHS or manager.total_action_dim != expected_dim:
            raise ValueError(
                "Sharpa rollout requires --num_envs 1 and --control_mode joint without OpenXR; "
                f"got num_envs={base.num_envs}, action_terms={action_terms}, "
                f"total_action_dim={manager.total_action_dim}; "
                f"expected action_terms={_JOINT_TERM_WIDTHS}, total_action_dim={expected_dim}."
            )
        if self.action_chunk_transform is not None:
            raise ValueError("Use --no-action_smoothing; Sharpa does not apply action chunk transforms.")
        if self._chunk is None or self._index >= self._chunk.shape[1]:
            self._chunk = self._predict(observation, base.device)
            self._index = 0
        action = self._chunk[:, self._index]
        self._index += 1
        if tuple(action_terms) == JOINT_ACTION_TERMS:
            return action
        # The model emits canonical left/right blocks; Isaac Lab consumes manager order.
        blocks = action.split(tuple(_JOINT_TERM_WIDTHS.values()), dim=-1)
        by_term = dict(zip(JOINT_ACTION_TERMS, blocks, strict=True))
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
        for key, width in JOINT_FEATURE_GROUPS.items():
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
        for key, width in JOINT_FEATURE_GROUPS.items():
            values = np.asarray(action[key], dtype=np.float32)
            if values.ndim != 3 or values.shape[0] != 1 or values.shape[-1] != width or not values.shape[1]:
                raise ValueError(f"Invalid predicted action group {key!r}: {values.shape}.")
            if not np.isfinite(values).all() or horizon not in (None, values.shape[1]):
                raise ValueError(f"Non-finite or misaligned predicted action group {key!r}.")
            horizon = values.shape[1]
            joint_targets.append(values[:, : self.config.action_chunk_length])
        return torch.as_tensor(np.concatenate(joint_targets, axis=-1), device=device)
