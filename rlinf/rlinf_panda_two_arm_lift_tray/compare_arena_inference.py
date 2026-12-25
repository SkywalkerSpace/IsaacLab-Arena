# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0


"""
export CUDA_VISIBLE_DEVICES=3
SFT=models/panda_two_arm_lift_tray_100/checkpoint-50000

python assets/rlinf_panda_two_arm_lift_tray/compare_arena_inference.py "$SFT" --rlinf-root /home/mayuhang/RLinf --episodes 2
python assets/rlinf_panda_two_arm_lift_tray/compare_arena_inference.py "$SFT" --rlinf-root /home/mayuhang/RLinf --episodes 100
"""

"""Compare native and RLinf GR00T BF16 inference through the same Arena policy runner."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNNER = ROOT / "isaaclab_arena/evaluation/policy_runner.py"
CONFIG = HERE / "isaaclab_ppo_gr00t_n1d6_panda_two_arm_lift_tray.yaml"
INSTRUCTION = "put the two objects in the tray and then lift the tray"
BACKENDS = ("native", "rlinf")


class RLinfServerPolicy:
    """Adapt the GR00T RPC format without changing RLinf's preprocessing or sampler."""

    def __init__(self, checkpoint):
        import rlinf
        import torch
        from omegaconf import OmegaConf
        from rlinf.models.embodiment.gr00t.gr00t_n1d6 import get_model
        from rlinf.models.embodiment.gr00t.simulation_io import ACTION_CONVERSION_N1D6, OBS_CONVERSION

        from panda_two_arm_lift_tray_rlinf import (
            ACTION_HORIZON,
            CAMERAS,
            CONVERTER,
            JOINTS,
            LANGUAGE_KEY,
            convert_actions,
            convert_observations,
            pack_observations,
        )

        print(f"RLinf: {rlinf.__file__}", flush=True)
        OBS_CONVERSION[CONVERTER] = convert_observations
        ACTION_CONVERSION_N1D6[CONVERTER] = convert_actions
        cfg = OmegaConf.load(CONFIG).rollout.model
        cfg.model_path = cfg.processor_path = str(checkpoint)
        cfg.precision = "bf16"
        self.model = get_model(cfg, torch.bfloat16).to("cuda:0")
        self.model.eval()
        self.modality_config = self.model._modality_config[cfg.embodiment_tag]
        self.cameras = CAMERAS
        self.joints = JOINTS
        self.language_key = LANGUAGE_KEY
        self.action_horizon = ACTION_HORIZON
        self.pack_observations = pack_observations

    def reset(self, options=None):
        return {}

    def get_modality_config(self):
        return self.modality_config

    def get_action(self, observation, options=None):
        import numpy as np
        import torch

        video = observation["video"]
        state = observation["state"]
        obs = {"camera_obs": {}, "policy": {}}
        for camera, key in self.cameras:
            obs["camera_obs"][camera] = torch.from_numpy(video[key][:, 0])
        for key, _ in self.joints:
            obs["policy"][key] = torch.from_numpy(state[key][:, 0])
        text = observation["language"][self.language_key][0][0]
        with torch.no_grad():
            actions, _ = self.model.predict_action_batch(self.pack_observations(obs, text), mode="eval")
        expected = (1, self.action_horizon, sum(width for _, width in self.joints))
        if actions.shape != expected:
            raise ValueError(f"Expected RLinf actions with shape {expected}, got {actions.shape}")
        blocks = np.split(actions, np.cumsum([width for _, width in self.joints])[:-1], axis=-1)
        return dict(zip((key for key, _ in self.joints), blocks, strict=True)), {}


def _serve(backend, checkpoint, port_file, inference_seed):
    import gr00t
    import torch
    import zmq
    from gr00t.policy.server_client import PolicyServer

    from preflight import check_checkpoint

    print(f"GR00T: {gr00t.__file__}; torch: {torch.__version__}; checkpoint: {checkpoint}", flush=True)
    check_checkpoint(checkpoint, checkpoint)
    if backend == "native":
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.policy.gr00t_policy import Gr00tPolicy

        policy = Gr00tPolicy(EmbodimentTag.NEW_EMBODIMENT, str(checkpoint), device="cuda:0")
    else:
        policy = RLinfServerPolicy(checkpoint)
    # Seed after model construction. The two samplers still consume different RNG streams.
    torch.manual_seed(inference_seed)
    server = PolicyServer(policy, host="127.0.0.1", port="*")
    port = server.socket.getsockopt_string(zmq.LAST_ENDPOINT).rsplit(":", 1)[1]
    pending = port_file.with_suffix(".tmp")
    pending.write_text(port, encoding="utf-8")
    pending.replace(port_file)
    server.run()


def _wait_for_server(process, port_file, log_path, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Inference server exited with status {process.returncode}; see {log_path}")
        if port_file.is_file():
            return port_file.read_text(encoding="utf-8").strip()
        time.sleep(0.25)
    raise RuntimeError(f"Inference server did not start within {timeout} s; see {log_path}")


def _run_backend(backend, args, output, env):
    destination = output / backend
    destination.mkdir()
    port_file = destination / "server.port"
    log_path = destination / "server.log"
    server_cmd = [
        args.policy_python,
        "-u",
        str(Path(__file__).resolve()),
        "_serve",
        backend,
        str(args.checkpoint),
        str(port_file),
        str(args.inference_seed),
    ]
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(server_cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            print(f"[{backend}] Starting BF16 inference server; log: {log_path}", flush=True)
            port = _wait_for_server(process, port_file, log_path, args.startup_timeout)
            command = [
                sys.executable,
                "-u",
                str(RUNNER),
                "--enable_cameras",
                "--no-action_smoothing",
                "--device=cuda:0",
                "--viz=none",
                "--policy_type=isaaclab_arena_gr00t.policy.sharpa_gr00t_policy.SharpaGr00tPolicy",
                "--remote_host=127.0.0.1",
                f"--remote_port={port}",
                "--action_chunk_length=16",
                f"--language_instruction={args.instruction}",
                "--num_envs=1",
                f"--num_episodes={args.episodes}",
                f"--seed={args.seed}",
                f"--output_base_dir={destination}",
            ]
            if args.video:
                command.append("--record_camera_video")
            command += [
                "panda_two_arm_lift_tray",
                "--embodiment=sharpa_panda",
                "--control_mode=joint",
                "--episode_length_s=10",
                f"--randomization_seed={args.seed}",
            ]
            subprocess.run(command, cwd=ROOT, env=env, check=True)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    paths = list(destination.glob("*/episode_results_rank0.jsonl"))
    if len(paths) != 1:
        raise RuntimeError(f"Expected one Arena result file under {destination}, found {paths}")
    return paths[0]


def _read_results(path, count):
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    indexed = {}
    for row in rows:
        episode = row["episode_in_env"]
        if row["env_id"] != 0 or not isinstance(row["success"], bool) or episode in indexed:
            raise ValueError(f"Unexpected Arena episode record in {path}: {row}")
        indexed[episode] = row["success"]
    if set(indexed) != set(range(count)):
        raise ValueError(f"Expected exactly {count} Arena episodes indexed from zero in {path}")
    return indexed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Local four-camera Panda SFT checkpoint directory.")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7, help="Shared Arena simulator and layout seed.")
    parser.add_argument("--inference-seed", type=int, default=7)
    parser.add_argument("--instruction", default=INSTRUCTION)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "panda_inference_comparison")
    parser.add_argument(
        "--policy-python",
        default=sys.executable,
        help="Python with GR00T and RLinf; defaults to the Arena Python running this script.",
    )
    parser.add_argument(
        "--gr00t-root", type=Path, default=os.environ.get("GROOT_ROOT") or ROOT / "submodules/Isaac-GR00T"
    )
    parser.add_argument(
        "--rlinf-root",
        type=Path,
        default=os.environ.get("RLINF_ROOT") or None,
        help="Optional RLinf checkout; otherwise import the installed package.",
    )
    parser.add_argument("--startup-timeout", type=int, default=300)
    parser.add_argument("--video", action="store_true", help="Record the camera observations in both runs.")
    args = parser.parse_args()
    args.checkpoint = args.checkpoint.resolve()
    if args.episodes <= 0 or args.startup_timeout <= 0:
        parser.error("--episodes and --startup-timeout must be positive")
    if not (args.checkpoint / "processor_config.json").is_file():
        parser.error(f"Missing processor_config.json in {args.checkpoint}")
    if not (args.gr00t_root / "gr00t").is_dir() or (args.rlinf_root and not (args.rlinf_root / "rlinf").is_dir()):
        parser.error("--gr00t-root and --rlinf-root must point to their respective source roots")
    if os.sep in args.policy_python:
        args.policy_python = os.path.abspath(args.policy_python)
    env = os.environ.copy()
    sources = [str(ROOT), str(args.gr00t_root.resolve())]
    if args.rlinf_root:
        sources.append(str(args.rlinf_root.resolve()))
    if env.get("PYTHONPATH"):
        sources.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(sources)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="compare-", dir=args.output_dir.resolve()))
    paths = {backend: _run_backend(backend, args, output, env) for backend in BACKENDS}
    results = {backend: _read_results(path, args.episodes) for backend, path in paths.items()}
    summary = {
        "checkpoint": str(args.checkpoint),
        "seed": args.seed,
        "inference_seed": args.inference_seed,
        "instruction": args.instruction,
        "episodes": args.episodes,
        "results": {},
    }
    for backend in BACKENDS:
        successes = sum(results[backend].values())
        summary["results"][backend] = {
            "successes": successes,
            "success_rate": successes / args.episodes,
            "episode_results": str(paths[backend].relative_to(output)),
        }
        print(f"{backend}: {successes / args.episodes:.1%} ({successes}/{args.episodes})")
    native, rlinf = (results[backend] for backend in BACKENDS)
    summary["native_only_success"] = [idx for idx in range(args.episodes) if native[idx] and not rlinf[idx]]
    summary["rlinf_only_success"] = [idx for idx in range(args.episodes) if rlinf[idx] and not native[idx]]
    delta = 100 * (sum(rlinf.values()) - sum(native.values())) / args.episodes
    summary["rlinf_minus_native_percentage_points"] = delta
    summary_file = output / "comparison.json"
    summary_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"RLinf - native: {delta:+.1f} percentage points; summary: {summary_file}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["_serve"]:
        _, _, name, model_dir, ready_path, seed = sys.argv
        _serve(name, Path(model_dir), Path(ready_path), int(seed))
    else:
        main()
