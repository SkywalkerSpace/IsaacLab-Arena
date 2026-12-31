# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Serve one Arena Panda–Sharpa Can Sort scene to an RLPT learner."""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from isaac_rl_posttraining.envs.transport import (
    MSG_CLOSE,
    MSG_RESET,
    MSG_SPEC,
    MSG_STEP,
    PROTOCOL_VERSION,
    NativeTcpServer,
    spec_payload,
)

from sac.contract import (
    ARM_WIDTH,
    DEFAULT_MAX_EPISODE_STEPS,
    HAND_WIDTH,
    IMAGE_SIZE,
    JOINT_WIDTH,
    TASK,
    action_spec,
    joint_targets_rad,
    observation_spec,
)

if TYPE_CHECKING:
    import gymnasium as gym
    import torch

    from isaaclab_arena.environments.isaaclab_arena_manager_based_env import IsaacLabArenaManagerBasedRLEnv

_CAMERA_TERMS = {
    "ego_view": "robot_pov_cam_rgb",
    "right_wrist": "right_wrist_cam_rgb",
    "front_view": "front_cam_rgb",
}


def _success_reward(env: IsaacLabArenaManagerBasedRLEnv) -> torch.Tensor:
    """Read the success termination before SAME_STEP resets task progress."""
    return env.termination_manager.get_term("success").float()


def _build_environment(args: argparse.Namespace) -> gym.Env:
    from isaaclab.managers import RewardTermCfg
    from isaaclab.utils import configclass

    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.utils.physics_backend import PhysicsBackend
    from isaaclab_arena_environments.sharpa_one_arm_can_sort_random_environment import (
        SharpaOneArmCanSortRandomEnvironment,
        SharpaOneArmCanSortRandomEnvironmentCfg,
    )

    scene = SharpaOneArmCanSortRandomEnvironment().build(
        SharpaOneArmCanSortRandomEnvironmentCfg(
            sharpa_arm="panda",
            control_mode="joint",
            enable_cameras=True,
            randomize_object_poses=args.randomize,
            randomization_seed=args.seed,
        )
    )
    builder = ArenaEnvBuilder(
        scene,
        ArenaEnvBuilderCfg(
            num_envs=1,
            seed=args.seed,
            solve_relations=False,
            device=args.device,
            presets=PhysicsBackend.PHYSX,
            language_instruction=args.instruction,
        ),
    )
    cfg, kwargs = builder.build_env_cfg()
    step_dt = cfg.sim.dt * cfg.decimation

    @configclass
    class RewardsCfg:
        # RewardManager integrates each term over one control timestep.
        success = RewardTermCfg(func=_success_reward, weight=1.0 / step_dt)

    cfg.rewards = RewardsCfg()
    # Lab rounds episode length up to whole steps. Avoid an extra step from roundoff.
    cfg.episode_length_s = math.nextafter(args.max_episode_steps * step_dt, 0.0)
    cfg.compute_final_obs = True
    cfg.num_rerenders_on_reset = max(1, cfg.num_rerenders_on_reset)
    return builder.make_registered(env_cfg=cfg, env_kwargs=kwargs)


def _joint_target_bounds(env: IsaacLabArenaManagerBasedRLEnv) -> tuple[np.ndarray, np.ndarray]:
    """Read the exact position limits used by the configured arm and hand action term."""
    assert env.action_manager.active_terms == ["right_joint_pos"], "expected one right_joint_pos action term"
    term = env.action_manager.get_term("right_joint_pos")
    cfg = term.cfg
    assert term.action_dim == JOINT_WIDTH and cfg.arm_joint_count == ARM_WIDTH, "expected the 7+22 Panda layout"
    assert cfg.preserve_order and cfg.scale == 1.0 and cfg.offset == 0.0, "expected absolute joint targets"
    assert not cfg.use_default_offset and cfg.clip is None, "unexpected upstream joint target transform"
    robot = env.scene[cfg.asset_name]
    joint_ids, joint_names = robot.find_joints(cfg.joint_names, preserve_order=True)
    policy = env.cfg.observations.policy
    arm = policy.right_arm_joints.params["asset_cfg"]
    hand = policy.right_hand_joints.params["asset_cfg"]
    assert arm.name == hand.name == cfg.asset_name and arm.preserve_order and hand.preserve_order
    _, arm_names = robot.find_joints(arm.joint_names, preserve_order=True)
    _, hand_names = robot.find_joints(hand.joint_names, preserve_order=True)
    assert len(arm_names) == ARM_WIDTH and len(hand_names) == HAND_WIDTH
    assert joint_names == [*arm_names, *hand_names], "action columns do not match the state observation order"

    # Match SharpaJointPositionAction's clamp: soft Panda limits, hard Sharpa limits.
    arm_limits = robot.data.soft_joint_pos_limits.torch[0, joint_ids[:ARM_WIDTH]].cpu().numpy()
    hand_limits = robot.data.joint_pos_limits.torch[0, joint_ids[ARM_WIDTH:]].cpu().numpy()
    limits = np.concatenate((arm_limits, hand_limits)).astype(np.float32, copy=False)
    low, high = (np.ascontiguousarray(limits[:, i]) for i in (0, 1))
    assert np.isfinite(limits).all() and np.all(low < high), "expected finite nondegenerate joint target limits"
    return low, high


class SharpaCanSortEndpoint:
    """Serve RLPT observations and normalized actions, consuming Arena autoresets once."""

    def __init__(
        self,
        env: gym.Env,
        max_episode_steps: int,
        reseed_layout: Callable[[int], None] | None,
    ) -> None:
        self._env = env
        base = env.unwrapped
        assert base.num_envs == 1 and base.max_episode_length == max_episode_steps
        self._device = base.device
        self._max_episode_steps = max_episode_steps
        self._prompt = base.get_language_instruction()
        assert self._prompt and self._prompt.strip(), "Sharpa Can Sort requires a nonempty task instruction"
        self._low, self._high = _joint_target_bounds(base)
        self._reseed_layout = reseed_layout
        self.end_session()

    def end_session(self) -> None:
        """Require an initial reset for the next learner connection."""
        self._episode_active = False
        self._pending_reset_observation = None

    def _observation(self, raw: dict[str, dict[str, torch.Tensor]]) -> dict[str, np.ndarray | str]:
        obs = {}
        for name, term in _CAMERA_TERMS.items():
            image = raw["camera_obs"][term][0, ..., :3].detach().cpu().numpy()
            assert image.shape == (IMAGE_SIZE, IMAGE_SIZE, 3) and image.dtype == np.uint8, f"invalid {name} image"
            obs[name] = np.ascontiguousarray(image)
        arm = raw["policy"]["right_arm_joints"][0].detach().cpu().numpy()
        hand = raw["policy"]["right_hand_joints"][0].detach().cpu().numpy()
        assert arm.shape == (ARM_WIDTH,) and hand.shape == (HAND_WIDTH,), "invalid joint observation widths"
        obs["state"] = np.concatenate((arm, hand)).astype(np.float32, copy=False)
        obs["prompt"] = self._prompt
        obs["joint_target_low"] = self._low
        obs["joint_target_high"] = self._high
        return obs

    def reset(self, seed: int | None) -> dict:
        """Reuse the observation Arena already initialized unless an explicit seed was requested."""
        if seed is None and self._pending_reset_observation is not None:
            obs = self._pending_reset_observation
        else:
            if seed is not None and self._reseed_layout is not None:
                self._reseed_layout(seed)
            raw, _ = self._env.reset(seed=seed)
            obs = self._observation(raw)
        self._pending_reset_observation = None
        self._episode_active = True
        return {**obs, "info": {"success": False, "is_success": False}}

    def step(self, actions: np.ndarray, need_obs: bool) -> dict:
        """Consume one chunk or stop at its first success, failure or timeout."""
        import torch

        if not self._episode_active:
            return {"error": "RESET is required before STEP"}
        try:
            targets = joint_targets_rad(actions, self._low, self._high)
        except ValueError as exc:
            return {"error": str(exc)}
        rewards = []
        for action in torch.from_numpy(targets).to(self._device):
            raw, reward, terminated, timed_out, extras = self._env.step(action.unsqueeze(0))
            success = bool(reward.item() > 0.0)
            ended = bool(terminated.item() or timed_out.item())
            rewards.append(float(success))
            if ended:
                self._episode_active = False
                self._pending_reset_observation = self._observation(raw)
                raw = extras["final_obs"]
                break
        info = {"success": success, "is_success": success}
        if ended:
            info["terminal_reason"] = "success" if success else "timeout" if timed_out.item() else "task_failure"
        response = {
            "reward": sum(rewards),
            "rewards": rewards,
            "num_steps": len(rewards),
            "done": success,
            "truncated": ended and not success,
            "success": success,
            "info": info,
        }
        if need_obs:
            response.update(self._observation(raw))
        return response

    def handle(self, request: dict) -> dict | None:
        """Dispatch the RLPT transport's single-scene requests."""
        if request.get("v") != PROTOCOL_VERSION:
            return {"error": f"expected RLPT wire protocol v{PROTOCOL_VERSION}"}
        message = request.get("type")
        if message == MSG_CLOSE:
            return None
        if message == MSG_SPEC:
            obs = observation_spec()
            return {
                "protocol": PROTOCOL_VERSION,
                "task": TASK,
                "device": str(self._device),
                "max_episode_steps": self._max_episode_steps,
                "prompt": self._prompt,
                "spaces": {
                    "observation": {
                        key: {"shape": spec.shape, "dtype": spec.dtype} for key, spec in obs.arrays.items()
                    },
                    "action": {"shape": (JOINT_WIDTH,), "dtype": "float32", "low": -1.0, "high": 1.0},
                },
                "specs": spec_payload(obs, action_spec()),
            }
        if message == MSG_RESET:
            if "env_ids" in request:
                return {"error": "Sharpa Can Sort is a single-scene server"}
            seed = request["seed"]
            if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
                return {"error": "seed must be in [0, 2**32)"}
            return self.reset(seed)
        if message == MSG_STEP:
            try:
                actions = np.asarray(request["action"], dtype=np.float32)
            except (KeyError, TypeError, ValueError) as exc:
                return {"error": f"invalid joint action: {exc}"}
            if actions.ndim == 1:
                actions = actions[None]
            return self.step(actions, request["need_obs"])
        return {"error": f"unknown message type: {message!r}"}


def main() -> None:
    """Run the headless Arena server with its embodiment's cameras enabled."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--host", default="127.0.0.1", help="Bind on a trusted interface only (native TCP uses pickle)")
    parser.add_argument("--port", type=int, default=7300)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--instruction", help="Override the Arena task's language instruction")
    parser.add_argument("--randomize", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-episode-steps", type=int, default=DEFAULT_MAX_EPISODE_STEPS)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be in [0, 2**32)")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be in [1, 65535]")
    if args.max_episode_steps < 1:
        parser.error("--max-episode-steps must be positive")
    if args.instruction is not None and not args.instruction.strip():
        parser.error("--instruction cannot be empty")

    from isaaclab_arena.utils.isaaclab_utils.simulation_app import SimulationAppContext

    launch = argparse.Namespace(headless=True, enable_cameras=True, device=args.device)
    with SimulationAppContext(launch):
        import torch

        from isaaclab_arena.environments.shared_tasks.object_layout import get_layout_rng

        env = _build_environment(args)
        try:
            reseed_layout = get_layout_rng(env.unwrapped, args.seed).manual_seed if args.randomize else None
            endpoint = SharpaCanSortEndpoint(env, args.max_episode_steps, reseed_layout)
            server = NativeTcpServer(args.host, args.port)
            print(f"Sharpa Can Sort ready at tcp://{args.host}:{args.port} (cap={args.max_episode_steps})", flush=True)
            with torch.inference_mode():
                try:
                    server.serve_forever(endpoint.handle, on_disconnect=lambda *_: endpoint.end_session())
                except KeyboardInterrupt:
                    pass
        finally:
            env.close()


if __name__ == "__main__":
    main()
