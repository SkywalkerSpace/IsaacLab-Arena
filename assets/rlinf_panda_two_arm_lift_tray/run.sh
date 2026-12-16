#!/usr/bin/env bash
# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

usage() {
    printf '%s\n' \
        'Usage: bash run.sh {check|play|train} /path/to/panda-two-arm-lift-tray-sft-checkpoint [IsaacLab flags]' \
        'Optional: LAB_ROOT, GROOT_ROOT, PYTHON_BIN, ARENA_RLINF_PROCESSOR_PATH.' \
        'GPU selection: one numeric CUDA_VISIBLE_DEVICES index (default: 0; e.g. CUDA_VISIBLE_DEVICES=3 bash run.sh ...).' \
        'Python selection: PYTHON_BIN, then the active virtualenv, then IsaacLab/.venv/bin/python.' \
        'For checkpoints: ARENA_RLINF_EVAL_WEIGHTS (play) or ARENA_RLINF_RESUME_DIR (train).' \
        'For play: --num_envs N sets parallel environments (default: 1); ARENA_RLINF_EVAL_ROLLOUTS sets rollout windows.' \
        'For play --video: ARENA_RLINF_VIDEO_DIR sets the output root (use an absolute path).' \
        'For play: ARENA_RLINF_PLAY_ACTION_STEPS=1 restores single-step inference (default: 16, like Arena SFT).' \
        'Memory: ARENA_RLINF_CAMERA_SIZE (512 px), ARENA_RLINF_TRAIN_ENVS (1), ARENA_RLINF_TRAIN_STEPS (512 per env per iteration).' \
        'For train on RAM-limited nodes: ARENA_RLINF_LOW_RAM=1 defaults to 128 steps and a smaller local Ray worker pool.' \
        'For train: ARENA_RLINF_LOG_DIR sets the root under which logs/rlinf is written (default: LAB_ROOT).' \
        'For train: --max_iterations N sets the total iteration limit (default: 50); saves every 10 iterations and at the end.' \
        'For train: only the latest two checkpoints from the current run are retained.' \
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

# The same index is used as a single-resource placement in RLinf's config.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
if [[ ! "$CUDA_VISIBLE_DEVICES" =~ ^(0|[1-9][0-9]*)$ ]]; then
    printf '%s\n' 'CUDA_VISIBLE_DEVICES must be one GPU index (e.g. 0 or 3) for this single-GPU bridge.' >&2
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
export ARENA_RLINF_ACTION_STEPS=1
if [[ "$mode" != train ]]; then
    ARENA_RLINF_ACTION_STEPS=${ARENA_RLINF_PLAY_ACTION_STEPS:-16}
    if [[ "$ARENA_RLINF_ACTION_STEPS" != 1 && "$ARENA_RLINF_ACTION_STEPS" != 16 ]]; then
        printf '%s\n' 'ARENA_RLINF_PLAY_ACTION_STEPS must be 1 or 16.' >&2
        exit 2
    fi
fi
export RLINF_EXT_MODULE=panda_two_arm_lift_tray_rlinf
export PYTHONPATH="$here:$arena${GROOT_ROOT:+:$GROOT_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export OMNI_KIT_ACCEPT_EULA=${OMNI_KIT_ACCEPT_EULA:-yes}

if [[ "$mode" == train ]]; then
    # The single-GPU job does not need Ray to start a Python worker for every logical CPU.
    # These options only affect Ray daemons started with this environment, not existing clusters.
    export RAY_enable_worker_prestart=${RAY_enable_worker_prestart:-0}
    export RAY_prestart_worker_first_driver=${RAY_prestart_worker_first_driver:-0}
    if [[ ${ARENA_RLINF_LOW_RAM:-0} == 1 ]]; then
        export ARENA_RLINF_TRAIN_STEPS=${ARENA_RLINF_TRAIN_STEPS:-128}
        export RAY_num_workers_soft_limit=${RAY_num_workers_soft_limit:-16}
        printf '[Panda RLinf] Low RAM: %s steps/env/iteration; Ray worker soft limit %s (new local Ray only).\n' \
            "$ARENA_RLINF_TRAIN_STEPS" "$RAY_num_workers_soft_limit"
    fi
fi

"$python" "$here/preflight.py"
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
# Use the console entry point with the same Python as preflight; not all versions have isaaclab.__main__.
exec "$python" -c '
import sys

from isaaclab.cli import cli

if sys.argv[1] == "train":
    from checkpoint_retention import install_checkpoint_retention

    install_checkpoint_retention()

cli()
' "$mode" --rl_library rlinf \
    --config_path "$here" --config_name isaaclab_ppo_gr00t_n1d6_panda_two_arm_lift_tray "$@"
