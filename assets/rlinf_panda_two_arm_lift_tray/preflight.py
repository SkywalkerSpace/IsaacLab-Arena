# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Check the dual-arm Panda SFT processor, Hydra config and RLinf imports before launching Ray."""

import json
import os
import sys
from importlib.metadata import PackageNotFoundError, version
from inspect import signature
from pathlib import Path

from panda_two_arm_lift_tray_rlinf import (
    ACTION_DIM,
    ACTION_HORIZON,
    CAMERAS,
    CONVERTER,
    JOINTS,
    LANGUAGE_KEY,
    TASK_ID,
    register,
)

CONFIG_NAME = "isaaclab_ppo_gr00t_n1d6_panda_two_arm_lift_tray"
EMBODIMENT_TAG = "new_embodiment"


def check_checkpoint(model: Path, processor: Path) -> None:
    config = json.loads((model / "config.json").read_text())
    if config.get("model_type") != "Gr00tN1d6":
        raise ValueError("Expected a GR00T N1.6 checkpoint")
    for key in ("max_state_dim", "max_action_dim"):
        if config.get(key, 0) < ACTION_DIM:
            raise ValueError(f"Dual-arm model {key} must be at least {ACTION_DIM}")
    if not (any(model.glob("*.safetensors")) or any(model.glob("pytorch_model*.bin"))):
        raise ValueError(f"No Hugging Face model weights found in {model}")
    processor_config = json.loads((processor / "processor_config.json").read_text())["processor_kwargs"]
    for key in ("max_state_dim", "max_action_dim"):
        if processor_config.get(key) != config[key]:
            raise ValueError(f"Dual-arm processor {key} must match the model ({config[key]})")
    modalities = processor_config["modality_configs"][EMBODIMENT_TAG]
    joints = [key for key, _ in JOINTS]
    expected_keys = {
        "video": [key for _, key in CAMERAS],
        "state": joints,
        "action": joints,
        "language": [LANGUAGE_KEY],
    }
    for modality, keys in expected_keys.items():
        if modalities[modality]["modality_keys"] != keys:
            raise ValueError(f"Panda checkpoint {modality} keys must be {keys}")
        if modality != "action" and modalities[modality].get("delta_indices") != [0]:
            raise ValueError(f"Panda checkpoint {modality} must use only the current observation (delta_indices=[0])")
    expected_indices = list(range(ACTION_HORIZON))
    action_horizon = config.get("action_horizon", "<missing>")
    delta_indices = modalities["action"].get("delta_indices", "<missing>")
    # RLinf samples the native model horizon; GR00T decodes only the processor's prefix.
    if not isinstance(action_horizon, int) or action_horizon < len(expected_indices) or delta_indices != expected_indices:
        raise ValueError(
            "Panda RLinf requires a model horizon that covers the processor's 16-step action window.\n"
            f"  {model / 'config.json'}: action_horizon={action_horizon!r} "
            f"(expected an integer >= {ACTION_HORIZON})\n"
            f"  {processor / 'processor_config.json'}: {EMBODIMENT_TAG}.action.delta_indices="
            f"{delta_indices!r} (expected {expected_indices})"
        )
    action_configs = modalities["action"].get("action_configs")
    if not isinstance(action_configs, list) or len(action_configs) != len(joints):
        raise ValueError(f"{processor / 'processor_config.json'}: expected one action config per joint group: {joints}")
    # GR00T N1.6 saves enum names, not their lowercase values, and loads them by name.
    for joint, action_config in zip(joints, action_configs, strict=True):
        expected = {"rep": "RELATIVE", "type": "NON_EEF", "format": "DEFAULT"}
        if (
            not isinstance(action_config, dict)
            or any(action_config.get(key) != value for key, value in expected.items())
            or action_config.get("state_key") not in (None, joint)
        ):
            raise ValueError(
                f"{processor / 'processor_config.json'}: {joint} must be a relative joint action "
                f"({expected}) referenced to its own measured state; got {action_config!r}"
            )
    if processor_config.get("use_relative_action") is not True:
        raise ValueError(f"{processor / 'processor_config.json'}: processor_kwargs.use_relative_action must be true")
    for name in ("statistics.json", "embodiment_id.json"):
        content = json.loads((processor / name).read_text())
        if EMBODIMENT_TAG not in content:
            raise ValueError(f"Missing {EMBODIMENT_TAG} in {processor / name}")


def check_eagle_config() -> None:
    """Check that Transformers can serialize the bundled GR00T Eagle config."""
    from gr00t.model.modules import eagle_backbone
    from transformers import AutoConfig

    eagle_path = Path(eagle_backbone.__file__).resolve().parent / "nvidia" / "Eagle-Block2A-2B-v2"
    try:
        config = AutoConfig.from_pretrained(eagle_path, trust_remote_code=True, local_files_only=True)
        config.to_dict()
    except AttributeError as exc:
        if exc.name != "_attn_implementation_autoset":
            raise
        sys.exit(
            f"The bundled GR00T Eagle config is incompatible with Transformers {version('transformers')} "
            f"in {sys.executable}. See the adjacent README for the GR00T-compatible dependencies."
        )


def main() -> None:
    if sys.platform != "linux" or sys.version_info[:2] != (3, 12):
        raise RuntimeError("Use the IsaacLab Python 3.12 environment on Linux with an NVIDIA GPU")
    try:
        rlinf_version = version("rlinf")
    except PackageNotFoundError:
        sys.exit(
            f"RLinf 0.3.0 is not installed for {sys.executable}. "
            "Activate the Isaac Lab environment with RLinf installed or set PYTHON_BIN to its Python executable."
        )
    if rlinf_version != "0.3.0":
        raise RuntimeError("This adapter targets the RLinf 0.3.0 release (not IsaacLab's 0.2.0dev2 pin)")

    import torch
    from hydra import compose, initialize_config_dir

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The config requires a CUDA GPU with BF16 support")
    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parent), version_base="1.1"):
        cfg = compose(config_name=CONFIG_NAME)
    steps = cfg.env.train.max_steps_per_rollout_epoch
    chunk = cfg.actor.model.num_action_chunks
    envs = cfg.env.train.total_num_envs
    gpu_count = cfg.actor.num_gpus
    if torch.cuda.device_count() < gpu_count:
        raise ValueError(f"Expected {gpu_count} visible CUDA GPUs, found {torch.cuda.device_count()}")
    if envs % gpu_count:
        raise ValueError(f"ARENA_RLINF_TRAIN_ENVS must be divisible by the GPU count ({gpu_count})")
    if cfg.actor.micro_batch_size <= 0 or cfg.actor.global_batch_size % (cfg.actor.micro_batch_size * gpu_count):
        raise ValueError("PPO global batch size must be divisible by micro batch size times the GPU count")
    if steps <= 0 or steps % chunk or envs <= 0 or (steps // chunk * envs) % cfg.actor.global_batch_size:
        raise ValueError("Train window must be a positive multiple of 16 and chunks/round must divide into PPO batches")
    if not 0.0 <= cfg.env.train.placement_bonus < 1.0:
        raise ValueError("ARENA_RLINF_PLACEMENT_BONUS must be in [0, 1)")
    if not 0.0 <= cfg.env.train.pickup_bonus < 1.0:
        raise ValueError("ARENA_RLINF_PICKUP_BONUS must be in [0, 1)")
    if cfg.actor.optim.critic_warmup_steps < 0 or cfg.algorithm.proximal_kl_beta < 0:
        raise ValueError("Critic warmup steps and proximal KL coefficient must be nonnegative")
    val_interval = cfg.runner.val_check_interval
    if 0 < val_interval and 0 < cfg.runner.save_interval and cfg.runner.save_interval % val_interval:
        raise ValueError("RLinf requires runner.save_interval to be a multiple of ARENA_RLINF_VAL_CHECK_INTERVAL")
    if cfg.env.eval.rollout_epoch <= 0 or cfg.env.eval.seed < 0:
        raise ValueError("Evaluation requires a positive window count and a nonnegative seed")
    head = cfg.actor.model.rl_head_config
    if head.noise_anneal:
        start, end, duration = head.noise_params
        if not 0.0 < end <= start or duration <= 0:
            raise ValueError("Flow-SDE annealing requires 0 < end <= start and a positive duration")
    elif head.noise_level <= 0:
        raise ValueError("Fixed Flow-SDE noise must be positive for PPO log probabilities")
    check_checkpoint(Path(cfg.actor.model.model_path), Path(cfg.actor.model.processor_path))

    for variable in ("ARENA_RLINF_EVAL_WEIGHTS", "ARENA_RLINF_RESUME_DIR"):
        value = os.environ.get(variable)
        if value is not None:
            path = Path(value)
            if variable.endswith("WEIGHTS") and not path.is_file():
                raise ValueError(f"{variable} must point to an RLinf full_weights.pt file")
            if variable.endswith("DIR") and not (path / "actor").is_dir():
                raise ValueError(f"{variable} must point to an RLinf global_step_N directory with actor/ inside")

    import rlinf
    from rlinf.config import SupportedModel
    from rlinf.envs.isaaclab import REGISTER_ISAACLAB_ENVS
    from rlinf.models.embodiment.gr00t.gr00t_n1d6.gr00t_action_model import GR00T_N1_6_ForRLActionPrediction
    from rlinf.models.embodiment.gr00t.simulation_io import ACTION_CONVERSION_N1D6, OBS_CONVERSION

    if cfg.algorithm.pre_update_logprob_diagnostics:
        from rlinf.workers.actor.fsdp_actor_worker import EmbodiedFSDPActor

        if "pre_update_samples" not in signature(EmbodiedFSDPActor.train_micro_batch).parameters:
            raise RuntimeError(
                "Pre-update log-prob diagnostics require patched RLinf. "
                "Set RLINF_ROOT or ARENA_RLINF_LOGPROB_DIAGNOSTICS=false."
            )
    if head.noise_anneal and not callable(getattr(GR00T_N1_6_ForRLActionPrediction, "set_global_step", None)):
        raise RuntimeError("Flow-SDE annealing requires patched RLinf. Set RLINF_ROOT or ARENA_RLINF_NOISE_ANNEAL=false.")
    if cfg.algorithm.proximal_kl_beta > 0:
        from rlinf.algorithms.losses import compute_ppo_actor_loss

        if "proximal_kl_beta" not in signature(compute_ppo_actor_loss).parameters:
            raise RuntimeError("Proximal KL requires patched RLinf. Set RLINF_ROOT or ARENA_RLINF_PROXIMAL_KL_BETA=0.")

    SupportedModel(cfg.actor.model.model_type)
    register()
    if (
        TASK_ID not in REGISTER_ISAACLAB_ENVS
        or CONVERTER not in OBS_CONVERSION
        or CONVERTER not in ACTION_CONVERSION_N1D6
    ):
        raise RuntimeError("Panda RLinf extension failed to register")
    check_eagle_config()
    print(f"Preflight passed: {GR00T_N1_6_ForRLActionPrediction.__name__}, {TASK_ID}, {CONVERTER}", flush=True)
    print(f"RLinf source: {rlinf.__file__}", flush=True)


if __name__ == "__main__":
    main()
