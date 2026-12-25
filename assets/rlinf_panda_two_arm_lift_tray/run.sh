#!/usr/bin/env bash
# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

usage() {
    printf '%s\n' \
        'Usage: bash run.sh {check|play|train} /path/to/panda-two-arm-lift-tray-sft-checkpoint [IsaacLab flags]' \
        'Optional: LAB_ROOT, GROOT_ROOT, RLINF_ROOT, PYTHON_BIN, ARENA_RLINF_PROCESSOR_PATH.' \
        'GPU selection: set CUDA_VISIBLE_DEVICES to one index (shared) or two distinct indices (actor, env/rollout) for train/check; default 2,3.' \
        'Play requires one GPU index (default 3). Single-GPU training defaults to ARENA_RLINF_ACTOR_OFFLOAD=true.' \
        'Python selection: PYTHON_BIN, then the active virtualenv, then IsaacLab/.venv/bin/python.' \
        'For checkpoints: ARENA_RLINF_EVAL_WEIGHTS (play) or ARENA_RLINF_RESUME_DIR (train).' \
        'Precision: ARENA_RLINF_PRECISION=bf16 or fp32 (default: fp32); sets actor FSDP and rollout precision.' \
        'For play: --num_envs N sets parallel environments (default: 1); ARENA_RLINF_EVAL_ROLLOUTS defaults to 120 windows.' \
        'For play: ARENA_RLINF_EVAL_SEED defaults to 43; use the same seed for SFT and PPO.' \
        'For play: ARENA_RLINF_SIM_DEVICE=cpu switches physics to CPU; default cuda:0. Policy inference still uses the GPU.' \
        'For play --video: ARENA_RLINF_VIDEO_DIR sets the output root (use an absolute path).' \
        'Train and play both execute 16-step action chunks, like Arena SFT.' \
        'Training defaults: 4 envs, 5 rollout windows, 512 steps/window, 256 px, global batch 160.' \
        'For train/check: actor microbatch always follows ARENA_RLINF_TRAIN_ENVS (one rollout worker and stage).' \
        'Training: at least 40 critic optimizer batches and rollout EV >= 0.7 before unfreezing the actor.' \
        'Training: fixed ARENA_RLINF_NOISE_LEVEL defaults to 0.20; annealing and proximal KL are off by default.' \
        'For train on RAM-limited nodes: ARENA_RLINF_LOW_RAM=1 defaults to 2 envs, batch 80, and a smaller local Ray worker pool.' \
        'For train: ARENA_RLINF_LOG_DIR sets the root under which logs/rlinf is written (default: LAB_ROOT).' \
        'For all modes: preflight and console output are saved to logs/rlinf/console under the mode output root.' \
        'Set ARENA_RLINF_RUN_LOG_DIR to override the console log directory (relative to the calling directory).' \
        'For train: --max_iterations N sets the iteration limit; in-training evaluation defaults to off.' \
        'Checkpoints: no dedicated warmup save; keep the latest 3 periodic saves (every 50 global steps once warmup is complete).' \
        'For train: ARENA_RLINF_LOGPROB_DIAGNOSTICS defaults to true and logs first, last and whole-round distributions.' \
        'Training: ARENA_RLINF_GRAD_CHECKPOINTING (true/false, default: true).' \
        'Task options: ARENA_RLINF_INSTRUCTION (match SFT), ARENA_RLINF_RANDOMIZE (true/false).'
}

if [[ $# -eq 0 || ${1:-} == -h || ${1:-} == --help ]]; then
    usage
    exit 0
fi
if [[ $# -lt 2 ]]; then
    usage >&2
    exit 2
fi
mode=$1
model=$2
shift 2
case "$mode" in
    check|play|train) ;;
    *) usage >&2; exit 2 ;;
esac
case "${ARENA_RLINF_PRECISION-fp32}" in
    bf16|fp32) ;;
    *) printf '%s\n' 'ARENA_RLINF_PRECISION must be bf16 or fp32.' >&2; exit 2 ;;
esac
export ARENA_RLINF_EPISODE_VIDEO=false
lab_args=()
for arg in "$@"; do
    case "$arg" in
        --video)
            if [[ "$mode" == play ]]; then
                # Record in the task bridge instead of RLinf's rollout-window wrapper.
                ARENA_RLINF_EPISODE_VIDEO=true
                continue
            fi
            printf '%s\n' 'Training video is disabled; record during a separate play run.' >&2
            exit 2
            ;;
        --num_envs|--num_envs=*)
            if [[ "$mode" != play ]]; then
                printf '%s\n' 'For train/check, set ARENA_RLINF_TRAIN_ENVS so preflight validates the actual batch budget.' >&2
                exit 2
            fi
            ;;
        --checkpoint|--checkpoint=*|--num_episodes|--num_episodes=*|--task|--task=*|--model_path|--model_path=*|--config_*|--rl_library*)
            printf 'Unsupported override for this bridge: %s\n' "$arg" >&2
            exit 2
            ;;
    esac
    lab_args+=("$arg")
done
set -- ${lab_args[@]+"${lab_args[@]}"}
if [[ "$mode" == train && -n ${ARENA_RLINF_EVAL_WEIGHTS:-} ]] || \
   [[ "$mode" == play && -n ${ARENA_RLINF_RESUME_DIR:-} ]]; then
    printf 'Use ARENA_RLINF_EVAL_WEIGHTS for play and ARENA_RLINF_RESUME_DIR for train.\n' >&2
    exit 2
fi

if [[ "$mode" == play ]]; then
    export ARENA_RLINF_SIM_DEVICE=${ARENA_RLINF_SIM_DEVICE:-cuda:0}
    case "$ARENA_RLINF_SIM_DEVICE" in
        cpu|cuda:0) ;;
        *) printf '%s\n' 'ARENA_RLINF_SIM_DEVICE must be cpu or cuda:0.' >&2; exit 2 ;;
    esac
else
    unset ARENA_RLINF_SIM_DEVICE
fi

if [[ "$mode" == play ]]; then
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-3}"
else
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-2,3}"
fi
# RLinf placement uses node GPU IDs, not CUDA ordinals inside a masked worker.
if [[ "$CUDA_VISIBLE_DEVICES" =~ ^(0|[1-9][0-9]*)$ ]]; then
    export ARENA_RLINF_ACTOR_DEVICE="$CUDA_VISIBLE_DEVICES"
    export ARENA_RLINF_ROLLOUT_DEVICE="$CUDA_VISIBLE_DEVICES"
    if [[ "$mode" != play ]]; then
        export ARENA_RLINF_ACTOR_OFFLOAD=${ARENA_RLINF_ACTOR_OFFLOAD:-true}
    fi
elif [[ "$mode" != play && "$CUDA_VISIBLE_DEVICES" =~ ^(0|[1-9][0-9]*),(0|[1-9][0-9]*)$ ]] &&
    [[ ${BASH_REMATCH[1]} != "${BASH_REMATCH[2]}" ]]; then
    export ARENA_RLINF_ACTOR_DEVICE="${BASH_REMATCH[1]}"
    export ARENA_RLINF_ROLLOUT_DEVICE="${BASH_REMATCH[2]}"
else
    printf '%s\n' 'Set CUDA_VISIBLE_DEVICES to one GPU index for play, or one index or two distinct indices for train/check.' >&2
    exit 2
fi

if [[ -z "$model" ]]; then
    printf '%s\n' 'Empty SFT checkpoint path. Set SFT to the checkpoint directory and pass it as the second argument.' >&2
    exit 2
fi
if [[ ! -f "$model/config.json" ]]; then
    printf 'SFT checkpoint config not found: %s\n' "$model/config.json" >&2
    exit 2
fi
model=$(CDPATH= cd -- "$model" && pwd)

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
arena=$(cd -- "$here/../.." && pwd)
lab=$(cd -- "${LAB_ROOT:-$arena/../IsaacLab}" && pwd)
python=${PYTHON_BIN:-${VIRTUAL_ENV:-$lab/.venv}/bin/python}
export ARENA_RLINF_MODEL_PATH="$model"
export ARENA_RLINF_PROCESSOR_PATH
ARENA_RLINF_PROCESSOR_PATH=$(cd -- "${ARENA_RLINF_PROCESSOR_PATH:-$model}" && pwd)
export RLINF_EXT_MODULE=panda_two_arm_lift_tray_rlinf
if [[ -n ${RLINF_ROOT:-} ]]; then
    RLINF_ROOT=$(CDPATH= cd -- "$RLINF_ROOT" && pwd)
fi
export PYTHONPATH="$here:$arena${RLINF_ROOT:+:$RLINF_ROOT}${GROOT_ROOT:+:$GROOT_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export OMNI_KIT_ACCEPT_EULA=${OMNI_KIT_ACCEPT_EULA:-yes}

if [[ -n ${ARENA_RLINF_RESUME_DIR:-} ]]; then
    # Both checkpoint types contain the full actor+critic optimizer; do not repeat warmup.
    export ARENA_RLINF_CRITIC_WARMUP_STEPS=0
fi

if [[ "$mode" != play ]]; then
    export ARENA_RLINF_LOGPROB_DIAGNOSTICS=${ARENA_RLINF_LOGPROB_DIAGNOSTICS:-false}
    # These options only affect Ray daemons started with this environment, not existing clusters.
    export RAY_enable_worker_prestart=${RAY_enable_worker_prestart:-0}
    export RAY_prestart_worker_first_driver=${RAY_prestart_worker_first_driver:-0}
    if [[ ${ARENA_RLINF_LOW_RAM:-0} == 1 ]]; then
        export ARENA_RLINF_TRAIN_ENVS=${ARENA_RLINF_TRAIN_ENVS:-2}
        export ARENA_RLINF_GLOBAL_BATCH_SIZE=${ARENA_RLINF_GLOBAL_BATCH_SIZE:-80}
        export RAY_num_workers_soft_limit=${RAY_num_workers_soft_limit:-16}
        printf '[Panda RLinf] Low RAM: %s training envs, batch %s; Ray worker soft limit %s (new local Ray only).\n' \
            "$ARENA_RLINF_TRAIN_ENVS" "$ARENA_RLINF_GLOBAL_BATCH_SIZE" "$RAY_num_workers_soft_limit"
    fi
    export ARENA_RLINF_TRAIN_ENVS=${ARENA_RLINF_TRAIN_ENVS:-4}
    # The Panda recipe uses one rollout worker and one pipeline stage.
    if [[ -n ${ARENA_RLINF_MICRO_BATCH_SIZE:-} && "$ARENA_RLINF_MICRO_BATCH_SIZE" != "$ARENA_RLINF_TRAIN_ENVS" ]]; then
        printf '[Panda RLinf] Overriding ARENA_RLINF_MICRO_BATCH_SIZE=%s to match rollout batch %s.\n' \
            "$ARENA_RLINF_MICRO_BATCH_SIZE" "$ARENA_RLINF_TRAIN_ENVS" >&2
    fi
    export ARENA_RLINF_MICRO_BATCH_SIZE="$ARENA_RLINF_TRAIN_ENVS"
fi

if [[ "$mode" == play && -n ${ARENA_RLINF_EVAL_WEIGHTS:-} && "$ARENA_RLINF_EVAL_WEIGHTS" != /* ]]; then
    # Keep the same checkpoint path for preflight and the worker after changing directories.
    export ARENA_RLINF_EVAL_WEIGHTS="$PWD/$ARENA_RLINF_EVAL_WEIGHTS"
fi

log_root=$lab
if [[ "$mode" == train ]]; then
    log_root=${ARENA_RLINF_LOG_DIR:-$lab}
fi
log_dir=${ARENA_RLINF_RUN_LOG_DIR:-$log_root/logs/rlinf/console}
mkdir -p -- "$log_dir"
log_dir=$(CDPATH= cd -- "$log_dir" && pwd)
log_file=$(mktemp "$log_dir/$mode-$(date +%Y%m%d-%H%M%S)-XXXXXXXX")

# Keep console output live and preserve failures from either side of the pipeline.
(
    printf '[Panda RLinf] Console log: %s\n' "$log_file"
    "$python" -u "$here/preflight.py"
    if [[ "$mode" == check ]]; then
        exit 0
    fi

    if [[ "$mode" == train && -n ${ARENA_RLINF_LOG_DIR:-} ]]; then
        # IsaacLab builds logs/rlinf relative to the training process's working directory.
        # Resolve a relative resume path before changing directories, as in preflight.
        if [[ -n ${ARENA_RLINF_RESUME_DIR:-} ]]; then
            export ARENA_RLINF_RESUME_DIR
            ARENA_RLINF_RESUME_DIR=$(CDPATH= cd -- "$ARENA_RLINF_RESUME_DIR" && pwd)
        fi
        if [[ "$python" == */* && "$python" != /* ]]; then
            python="$PWD/$python"
        fi
        mkdir -p -- "$ARENA_RLINF_LOG_DIR"
        CDPATH= cd -- "$ARENA_RLINF_LOG_DIR"
        export PYTHONSAFEPATH=1  # Do not implicitly import Python modules from the output directory.
        printf '[Panda RLinf] Training output root: %s/logs/rlinf\n' "${PWD%/}"
    else
        cd -- "$lab"
    fi
    config_name=isaaclab_ppo_gr00t_n1d6_panda_two_arm_lift_tray
    if [[ "$mode" == play ]]; then
        # The banner hook imports RLinf before the CLI configures its environment.
        export RLINF_CONFIG_FILE="$here/$config_name.yaml"
    fi
    # Use the console entry point with the same Python as preflight; not all versions have isaaclab.__main__.
    exec "$python" -u -c '
import sys

from isaaclab.cli import cli

if sys.argv[1] == "train":
    from checkpoint_retention import install_checkpoint_retention

    install_checkpoint_retention()
elif sys.argv[1] == "play":
    from rlinf.runners.embodied_eval_runner import EmbodiedEvalRunner

    init_workers = EmbodiedEvalRunner.init_workers

    def init_workers_with_policy_banner(runner):
        init_workers(runner)  # Wait for the rollout worker to load its policy.
        sft_path = runner.cfg.rollout.model.model_path
        ppo_path = runner.cfg.runner.get("ckpt_path")
        if ppo_path:
            message = f"PPO POLICY LOADED\n  PPO weights: {ppo_path}\n  SFT base:    {sft_path}"
        else:
            message = f"SFT POLICY LOADED (NO PPO WEIGHTS)\n  SFT model:   {sft_path}"
        divider = "=" * 72
        print(f"\n{divider}\n[Panda RLinf] {message}\n{divider}\n", flush=True)

    EmbodiedEvalRunner.init_workers = init_workers_with_policy_banner

cli()
' "$mode" --rl_library rlinf \
        --config_path "$here" --config_name "$config_name" "$@"
) 2>&1 | tee -- "$log_file"
