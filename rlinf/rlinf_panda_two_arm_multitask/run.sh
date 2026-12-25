#!/usr/bin/env bash
# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

usage() {
    printf '%s\n' \
        'Usage: bash run.sh {check|play|train} /path/to/two-arm-sft-checkpoint [--max_iterations N for train]' \
        'Set train tasks and slot counts in isaaclab_ppo_gr00t_n1d6_panda_two_arm.yaml.' \
        'For play: ARENA_RLINF_EVAL_TASK selects one configured task; ARENA_RLINF_EVAL_ENVS defaults to 1.' \
        'For checkpoints: ARENA_RLINF_EVAL_WEIGHTS (play) or ARENA_RLINF_RESUME_DIR (train).'
}

if [[ $# -eq 0 || $1 == -h || $1 == --help ]]; then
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
if [[ $# -ne 0 ]]; then
    if [[ $mode != train || $# -ne 2 || $1 != --max_iterations || ! $2 =~ ^[1-9][0-9]*$ ]]; then
        usage >&2
        exit 2
    fi
fi
if [[ ( $mode == train && -n ${ARENA_RLINF_EVAL_WEIGHTS:-} ) || \
      ( $mode == play && -n ${ARENA_RLINF_RESUME_DIR:-} ) ]]; then
    printf '%s\n' 'Use ARENA_RLINF_EVAL_WEIGHTS for play and ARENA_RLINF_RESUME_DIR for train.' >&2
    exit 2
fi

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-0}
if [[ ! $CUDA_VISIBLE_DEVICES =~ ^(0|[1-9][0-9]*)$ ]]; then
    printf '%s\n' 'CUDA_VISIBLE_DEVICES must be one GPU index (e.g. 0 or 3).' >&2
    exit 2
fi
if [[ -z $model || ! -f "$model/config.json" ]]; then
    printf 'SFT checkpoint config not found: %s/config.json\n' "$model" >&2
    exit 2
fi

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
arena=$(cd -- "$here/../.." && pwd)
lab=$(cd -- "${LAB_ROOT:-$arena/../IsaacLab}" && pwd)
python=${PYTHON_BIN:-${VIRTUAL_ENV:-$lab/.venv}/bin/python}
if [[ $python == */* && $python != /* ]]; then
    python="$PWD/$python"
fi
export ARENA_RLINF_MODEL_PATH
ARENA_RLINF_MODEL_PATH=$(CDPATH= cd -- "$model" && pwd)
export ARENA_RLINF_PROCESSOR_PATH
ARENA_RLINF_PROCESSOR_PATH=$(CDPATH= cd -- "${ARENA_RLINF_PROCESSOR_PATH:-$model}" && pwd)
if [[ -n ${ARENA_RLINF_EVAL_WEIGHTS:-} && $ARENA_RLINF_EVAL_WEIGHTS != /* ]]; then
    export ARENA_RLINF_EVAL_WEIGHTS="$PWD/$ARENA_RLINF_EVAL_WEIGHTS"
fi
if [[ -n ${ARENA_RLINF_RESUME_DIR:-} && $ARENA_RLINF_RESUME_DIR != /* ]]; then
    export ARENA_RLINF_RESUME_DIR="$PWD/$ARENA_RLINF_RESUME_DIR"
fi
export ARENA_RLINF_BASE_CONFIG_DIR="$arena/assets/rlinf_panda_two_arm_lift_tray"
export RLINF_EXT_MODULE=panda_two_arm_multitask_rlinf
export PYTHONPATH="$here:$ARENA_RLINF_BASE_CONFIG_DIR:$arena${GROOT_ROOT:+:$GROOT_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export OMNI_KIT_ACCEPT_EULA=${OMNI_KIT_ACCEPT_EULA:-yes}
export PYTHONSAFEPATH=1
if [[ $mode == train ]]; then
    export RAY_enable_worker_prestart=${RAY_enable_worker_prestart:-0}
    export RAY_prestart_worker_first_driver=${RAY_prestart_worker_first_driver:-0}
fi

"$python" "$here/check_multitask.py"
if [[ $mode == check ]]; then
    exit 0
fi

workdir=${ARENA_RLINF_LOG_DIR:-$lab}
mkdir -p -- "$workdir"
cd -- "$workdir"
exec "$python" -c 'from isaaclab.cli import cli; cli()' "$mode" --rl_library rlinf \
    --config_path "$here" --config_name isaaclab_ppo_gr00t_n1d6_panda_two_arm "$@"
