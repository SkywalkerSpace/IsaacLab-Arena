#!/usr/bin/env bash
set -euo pipefail

arena_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
rlpt_root=$(cd -- "${RLPT_ROOT:-$arena_root/../isaac-rlpt}" && pwd)
export PYTHONPATH="$arena_root:$rlpt_root${PYTHONPATH:+:$PYTHONPATH}"
export SHARPA_CAN_SORT_SERVER_URL=${SHARPA_CAN_SORT_SERVER_URL:-tcp://127.0.0.1:7300}
export SHARPA_CAN_SORT_EVAL_SERVER_URL=${SHARPA_CAN_SORT_EVAL_SERVER_URL:-$SHARPA_CAN_SORT_SERVER_URL}

cd "$rlpt_root"
exec "${RLPT_PYTHON:-$rlpt_root/.venv/bin/python}" scripts/train.py \
    algorithm=sac_edit base_model=gr00t_n16_rpc runtime=native \
    '+simulator.entry=sac.runtime:SharpaCanSort' \
    env.env_name=sharpa_can_sort/sharpa_one_arm_can_sort_random \
    "env.max_episode_steps=${SHARPA_MAX_EPISODE_STEPS:-500}" \
    env.sparse_success_reward=false \
    "base_model.rpc_host=${GROOT_HOST:-127.0.0.1}" \
    "base_model.rpc_port=${GROOT_PORT:-5555}" \
    "base_model.reference_feature_dim=${GROOT_REFERENCE_FEATURE_DIM:-4096}" \
    direct_action.action_horizon=1 direct_action.action_bound=1.0 \
    direct_action.include_sim_state=true \
    model.dinov2_model=null \
    runtime.native.processes=single placement.policy.mode=local \
    training.num_envs=1 eval.eval_num_envs=1 eval.eval_num_episodes=10 \
    eval.eval_record_video=false logging.wandb_offline=true \
    "$@"
