#!/usr/bin/env bash

export TASK_NAME=panda_two_arm_lift_tray
export LANGUAGE_INSTRUCTION="put the two objects in the tray and then lift the tray"


# Sharpa lift-tray workflow. Run each stage separately in the appropriate Linux runtime.
# Defaults are deliberately small. Set dataset counts, DATA_SOURCE and MODEL_DIR consistently between shells.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

usage() {
  printf '%s\n' \
    'Usage: bash assets/command_panda.sh STAGE' \
    'Stages: record, replay-recorded, annotate, generate, replay-generated, convert,' \
    '        train, open-loop, serve, evaluate' \
    'Default: Panda + Sharpa. Set TASK_NAME=sharpa_iiwa14_two_arm_lift_tray to use IIWA14.' \
    'Start with 3 demos; keep DATA_SOURCE=recorded to train on the validated recording baseline.' \
    'Set DATA_SOURCE=generated for convert/train/evaluation of the Mimic-generated dataset.' \
    'Replay and convert again for four-camera training. Evaluation also supports legacy front-view joint checkpoints.' \
    'Arena: ARENA_PYTHON (default python), optional LAB_ROOT, CLOUDXR_ENV (default cloudxrjs).' \
    'GR00T: optional GROOT_ROOT, BASE_MODEL, MODEL_DIR, CHECKPOINT, CUDA_VISIBLE_DEVICES.' \
    'Run serve in a separate shell before evaluate. Set CHECKPOINT on serve and use the same PORT in both shells.'
}

fail() { printf 'Error: %s\n' "$*" >&2; exit 1; }
require_file() { [[ -f "$1" ]] || fail "Missing input: $1"; }
require_new() { [[ ! -e "$1" ]] || fail "Output already exists: $1"; }
run_arena() { "${ARENA_PYTHON:-python}" "$@"; }
run_gr00t() { (cd "$GROOT_ROOT" && uv run python "$@"); }

TASK=${TASK_NAME:-panda_two_arm_lift_tray}
case "$TASK" in
  panda_two_arm_lift_tray) EMBODIMENT=sharpa_panda ;;
  sharpa_iiwa14_two_arm_lift_tray) EMBODIMENT=sharpa_iiwa14 ;;
  *) fail "Unsupported TASK_NAME: $TASK" ;;
esac
INSTRUCTION=${LANGUAGE_INSTRUCTION:-'put the two objects in the tray and then lift the tray'}
LAB_ROOT=${LAB_ROOT:-"$ROOT/submodules/IsaacLab"}
GROOT_ROOT=${GROOT_ROOT:-"$ROOT/submodules/Isaac-GR00T"}
RECORDED_COUNT=${RECORDED_COUNT:-3}
GENERATED_COUNT=${GENERATED_COUNT:-3}
DATA_SOURCE=${DATA_SOURCE:-recorded}
PORT=${PORT:-5555}
SEED=${SEED:-42}
EVAL_SEED=${EVAL_SEED:-7}
EPISODE_LENGTH_S=${EPISODE_LENGTH_S:-30}
RECORDED="datasets/${TASK}_recorded_${RECORDED_COUNT}.hdf5"
ANNOTATED="datasets/${TASK}_annotated_${RECORDED_COUNT}.hdf5"
GENERATED="datasets/${TASK}_generated_${RECORDED_COUNT}_${GENERATED_COUNT}.hdf5"
# Keep previous replay outputs and checkpoints intact.
RECORDED_REPLAY="${RECORDED%.hdf5}_joint_v1_4cam_replay.hdf5"
GENERATED_REPLAY="${GENERATED%.hdf5}_joint_v1_4cam_replay.hdf5"
case "$DATA_SOURCE" in
  recorded) INPUT_REPLAY=$RECORDED_REPLAY ;;
  generated) INPUT_REPLAY=$GENERATED_REPLAY ;;
  *) fail 'DATA_SOURCE must be recorded or generated.' ;;
esac
DATASET="$ROOT/${INPUT_REPLAY%.hdf5}/lerobot_joint_v1"
MODEL_DIR=${MODEL_DIR:-"$ROOT/models/${TASK}_${DATA_SOURCE}_joint_v1_4cam_${RECORDED_COUNT}_${GENERATED_COUNT}"}
BASE_MODEL=${BASE_MODEL:-nvidia/GR00T-N1.6-3B}
CHECKPOINT=${CHECKPOINT:-"$MODEL_DIR/checkpoint-${MAX_STEPS:-100}"}
MODALITY="$ROOT/isaaclab_arena_gr00t/embodiments/$EMBODIMENT/${EMBODIMENT}_data_config.py"
CONVERTER=isaaclab_arena_gr00t/lerobot/convert_hdf5_to_lerobot.py
DATASET_CFG="isaaclab_arena_gr00t/lerobot/config/${EMBODIMENT}_config.yaml"
ENV_ARGS=(--embodiment "$EMBODIMENT" --episode_length_s "$EPISODE_LENGTH_S")
POSE_ENV_ARGS=("${ENV_ARGS[@]}" --control_mode pose)
REGISTER=(--external_callback isaaclab_arena.environments.isaaclab_interop.environment_registration_callback --task "$TASK")

replay() {
  require_file "$1"
  require_new "$2"
  run_arena assets/replay_record_demos.py --device cpu --viz none --enable_cameras \
    --camera_names robot_pov_cam left_wrist_cam right_wrist_cam front_cam \
    --dataset_file "$1" --output_file "$2" --validate_success_rate \
    "${REGISTER[@]}" "${POSE_ENV_ARGS[@]}" --randomization_seed "$SEED"
}

case "${1:-help}" in
  record)
    require_new "$RECORDED"
    run_arena "$LAB_ROOT/scripts/tools/record_demos.py" --device cpu --viz kit --xr \
      --cloudxr_env "${CLOUDXR_ENV:-cloudxrjs}" --arena_teleop_device openxr \
      --dataset_file "$RECORDED" --num_demos "$RECORDED_COUNT" --num_success_steps 10 \
      "${REGISTER[@]}" "${POSE_ENV_ARGS[@]}" --randomization_seed "$SEED"
    ;;
  replay-recorded) replay "$RECORDED" "$RECORDED_REPLAY" ;;
  annotate)
    require_file "$RECORDED"
    require_new "$ANNOTATED"
    run_arena "$LAB_ROOT/scripts/imitation_learning/isaaclab_mimic/annotate_demos.py" \
      --device cpu --viz none --mimic --auto --input_file "$RECORDED" --output_file "$ANNOTATED" \
      "${REGISTER[@]}" "${POSE_ENV_ARGS[@]}" --randomization_seed "$SEED"
    ;;
  generate)
    require_file "$ANNOTATED"
    require_new "$GENERATED"
    run_arena -m isaaclab_arena_gr00t.lerobot.sharpa_dataset "$ANNOTATED"
    run_arena "$LAB_ROOT/scripts/imitation_learning/isaaclab_mimic/generate_dataset.py" \
      --device cpu --viz none --mimic --num_envs "${MIMIC_NUM_ENVS:-1}" --generation_num_trials "$GENERATED_COUNT" \
      --input_file "$ANNOTATED" --output_file "$GENERATED" \
      --external_callback isaaclab_arena.environments.isaaclab_interop.mimic_generation_registration_callback \
      --task "$TASK" "${POSE_ENV_ARGS[@]}" --randomization_seed "$SEED"
    ;;
  replay-generated) replay "$GENERATED" "$GENERATED_REPLAY" ;;
  convert)
    require_file "$INPUT_REPLAY"
    require_new "$DATASET"
    run_arena "$CONVERTER" --yaml_file "$DATASET_CFG" --hdf5_name "${INPUT_REPLAY##*/}" \
      --language_instruction "$INSTRUCTION" --skip_failed_episodes
    require_file "$DATASET/meta/info.json"
    ;;
  train)
    require_file "$DATASET/meta/info.json"
    require_new "$MODEL_DIR"
    require_file "$GROOT_ROOT/gr00t/experiment/launch_finetune.py"
    run_gr00t gr00t/experiment/launch_finetune.py --dataset-path "$DATASET" --output-dir "$MODEL_DIR" \
      --modality-config-path "$MODALITY" --embodiment-tag NEW_EMBODIMENT --base-model-path "$BASE_MODEL" \
      --num-gpus 1 --global-batch-size "${GLOBAL_BATCH_SIZE:-4}" \
      --gradient-accumulation-steps "${GRAD_ACCUM:-1}" --max-steps "${MAX_STEPS:-100}" \
      --save-steps "${SAVE_STEPS:-100}" --save-total-limit 3 --dataloader-num-workers "${DATALOADER_WORKERS:-2}" \
      --no-tune-llm --no-tune-visual --tune-projector --tune-diffusion-model
    ;;
  open-loop)
    eval_dataset=${OPEN_LOOP_DATASET:-$DATASET}
    require_file "$eval_dataset/meta/info.json"
    require_file "$CHECKPOINT/processor_config.json"
    run_gr00t gr00t/eval/open_loop_eval.py --dataset-path "$eval_dataset" --model-path "$CHECKPOINT" \
      --embodiment-tag NEW_EMBODIMENT --traj-ids "${OPEN_LOOP_TRAJ_ID:-0}" \
      --steps "${OPEN_LOOP_STEPS:-300}" --action-horizon 16
    ;;
  serve)
    require_file "$CHECKPOINT/processor_config.json"
    run_gr00t gr00t/eval/run_gr00t_server.py --model-path "$CHECKPOINT" --embodiment-tag NEW_EMBODIMENT \
      --device cuda --host 127.0.0.1 --port "$PORT"
    ;;
  evaluate)
    run_arena isaaclab_arena/evaluation/policy_runner.py --device cpu --viz none --enable_cameras \
      --policy_type isaaclab_arena_gr00t.policy.sharpa_gr00t_policy.SharpaGr00tPolicy \
      --remote_host 127.0.0.1 --remote_port "$PORT" --action_chunk_length "${ACTION_CHUNK_LENGTH:-16}" \
      --language_instruction "$INSTRUCTION" --num_envs 1 --num_episodes "${EVAL_EPISODES:-3}" \
      --record_camera_video --record_actions --no-action_smoothing \
      "$TASK" "${ENV_ARGS[@]}" --control_mode joint --randomization_seed "$EVAL_SEED"
    ;;
  help|-h|--help) usage ;;
  *) usage; fail "Unknown stage: $1" ;;
esac
