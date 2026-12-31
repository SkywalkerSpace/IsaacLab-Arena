# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Out-of-tree RLPT entry and Gymnasium client for the Sharpa Can Sort server."""

from __future__ import annotations

from typing import TYPE_CHECKING

import gymnasium as gym
import numpy as np

from isaac_rl_posttraining.data import ActionSpec, ObservationSpec
from isaac_rl_posttraining.envs.simulator_entry import EnvironmentSpec, Phase, SimulatorEntry, WorkerLayout
from isaac_rl_posttraining.envs.transport import (
    PROTOCOL_VERSION,
    TransportError,
    check_spec_handshake,
    transport_from_uri,
)

from .contract import CAMERA_KEYS, IMAGE_SIZE, JOINT_WIDTH, REMOVE_OBSERVATION_KEYS, TASK, action_spec, observation_spec

if TYPE_CHECKING:
    from isaac_rl_posttraining.runtimes import RolloutWorkerContext


class SharpaCanSortClient(gym.Env):
    """Expose terminal observations from the remote SAME_STEP simulator as explicit-reset Gym steps."""

    steering_key_mapping = {"state": "state", "language": None, "image": list(CAMERA_KEYS)}
    steering_remove_obs_keys = REMOVE_OBSERVATION_KEYS

    def __init__(self, server_url: str, max_episode_steps: int) -> None:
        self._transport = transport_from_uri(server_url)
        self._transport.connect()
        try:
            endpoint = self._transport.spec()
            if endpoint.get("protocol") != PROTOCOL_VERSION or endpoint.get("task") != TASK:
                raise TransportError(f"expected the {TASK} environment speaking protocol {PROTOCOL_VERSION}")
            check_spec_handshake(endpoint, reads=observation_spec(), emits=action_spec()).raise_on_mismatch(server_url)
            if "specs" not in endpoint:
                raise TransportError("Sharpa server must declare observation and action specs")
            if endpoint["max_episode_steps"] != max_episode_steps:
                raise ValueError(
                    f"env.max_episode_steps={max_episode_steps} differs from the Sharpa server's "
                    f"--max-episode-steps={endpoint['max_episode_steps']}"
                )
            self.language_instruction = endpoint["prompt"]
        except Exception:
            self._transport.close()
            raise

        fields = {
            name: gym.spaces.Box(0, 255, (IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8) for name in CAMERA_KEYS
        }
        for name in ("state", "joint_target_low", "joint_target_high"):
            fields[name] = gym.spaces.Box(-np.inf, np.inf, (JOINT_WIDTH,), dtype=np.float32)
        prompt = self.language_instruction
        fields["prompt"] = gym.spaces.Text(max_length=len(prompt), charset=frozenset(prompt))
        self.observation_space = gym.spaces.Dict(fields)
        self.action_space = gym.spaces.Box(-1, 1, (JOINT_WIDTH,), dtype=np.float32)
        self._observation_keys = (*observation_spec().arrays, "prompt")

    def _observation(self, payload: dict) -> dict[str, np.ndarray | str]:
        if "error" in payload:
            raise TransportError(payload["error"])
        return {name: payload[name] for name in self._observation_keys}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        payload = self._transport.reset(seed=seed)
        return self._observation(payload), payload["info"]

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (JOINT_WIDTH,):
            raise ValueError(f"expected one {JOINT_WIDTH}-joint action, got {action.shape}")
        obs, rewards, terminated, truncated, info = self.step_chunk(action[None])
        return obs, rewards[0], terminated, truncated, info

    def step_chunk(self, actions):
        """Step one chunk, returning only the rewards for rows executed before an episode boundary."""
        actions = np.asarray(actions, dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != JOINT_WIDTH or actions.shape[0] == 0:
            raise ValueError(f"expected a nonempty [chunk, {JOINT_WIDTH}] action array, got {actions.shape}")
        payload = self._transport.step(actions.tolist())
        return self._observation(payload), payload["rewards"], payload["done"], payload["truncated"], payload["info"]

    def close(self) -> None:
        self._transport.close()


class SharpaCanSort(SimulatorEntry):
    """Serve one Panda–Sharpa Can Sort scene over RLPT's native TCP transport."""

    name = "sharpa_can_sort"
    server_url_variables = ("SHARPA_CAN_SORT_SERVER_URL", "SHARPA_CAN_SORT_EVAL_SERVER_URL")
    sized_from_declaration = True
    supports_chunked_step = True

    def worker_layout(self, num_envs: int, num_servers: int = 1, *, workers: int | None = None) -> WorkerLayout:
        if num_envs != 1 or num_servers != 1 or workers not in (None, 1):
            raise ValueError("Sharpa Can Sort requires one environment, one rollout worker and one server per phase")
        return WorkerLayout(workers=1)

    def make_environment(
        self, spec: EnvironmentSpec, phase: Phase, context: RolloutWorkerContext
    ) -> SharpaCanSortClient:
        if spec.server_url is None:
            variable = self.server_url_variables[0 if phase == "train" else 1]
            raise ValueError(f"Sharpa Can Sort needs {variable} for {phase}")
        addresses = spec.server_addresses()
        self.worker_layout(spec.num_envs, len(addresses), workers=context.num_rollout_workers)
        if len(context.environment_indices) != 1:
            raise ValueError("a Sharpa Can Sort worker must own exactly one environment")
        return SharpaCanSortClient(addresses[0], spec.max_episode_steps)

    def observation_spec(self, spec: EnvironmentSpec) -> ObservationSpec:
        if spec.env_name != f"{self.name}/{TASK}":
            raise ValueError(f"Sharpa Can Sort requires env.env_name={self.name}/{TASK}")
        return observation_spec()

    def action_spec(self, spec: EnvironmentSpec) -> ActionSpec:
        return action_spec()

    def steering_key_mapping(self, spec: EnvironmentSpec) -> dict[str, str | list[str] | None]:
        return dict(SharpaCanSortClient.steering_key_mapping)
