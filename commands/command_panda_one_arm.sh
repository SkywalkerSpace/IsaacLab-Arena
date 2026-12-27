#!/usr/bin/env bash
# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

usage() {
  printf '%s\n' \
    'Usage: bash commands/command_panda_one_arm.sh STAGE' \
    'Stages: record, retarget, annotate, generate, replay-recorded, replay-generated,' \
    '        convert, train, open-loop, serve, evaluate' \
    'SOURCE_EMBODIMENT selects XR collection. EMBODIMENT selects the post-collection arm.' \
    'Both default to sharpa_panda_right_arm. For sharpa_aubo_i5_right_arm set AUBO_I5_SHARPA_USD.' \
    'Run retarget before annotate or replay-recorded when the two embodiments differ.' \
    'DATA_SOURCE=recorded (default) or generated selects the replay used for training.' \
    'Use 22-axis demos and matching checkpoints; old 16-axis data and checkpoints are incompatible.' \
    'For the default task, record demos by placing obj1 first and then obj0.' \
    'Set TASK_NAME=sharpa_one_arm_box_lid to record and train the handled lid task.' \
    'Set TASK_NAME and LANGUAGE_INSTRUCTION for other right-arm Panda tasks.' \
    'Arena: ARENA_PYTHON, LAB_ROOT, CLOUDXR_ENV. GR00T: GROOT_ROOT, MODEL_DIR, CHECKPOINT.' \
    'Run serve in a separate shell before evaluate; match PORT (default 5555).'
}

fail() { printf 'Error: %s\n' "$*" >&2; exit 1; }
require_file() { [[ -f "$1" ]] || fail "Missing input: $1"; }
require_new() { [[ ! -e "$1" ]] || fail "Output already exists: $1"; }
run_arena() { "${ARENA_PYTHON:-python}" "$@"; }
run_gr00t() { (cd "$GROOT_ROOT" && uv run python "$@"); }

case "${1:-help}" in
  help|-h|--help) usage; exit 0 ;;
esac

TASK=${TASK_NAME:-sharpa_one_arm_lift_tray}
PANDA=sharpa_panda_right_arm
AUBO=sharpa_aubo_i5_right_arm
SOURCE_EMBODIMENT=${SOURCE_EMBODIMENT:-$PANDA}
EMBODIMENT=${EMBODIMENT:-$PANDA}
for arm in "$SOURCE_EMBODIMENT" "$EMBODIMENT"; do
  case "$arm" in
    "$PANDA"|"$AUBO") ;;
    *) fail "Unsupported right Sharpa embodiment: $arm" ;;
  esac
done
DEFAULT_EPISODE_LENGTH_S=10
case "$TASK" in
  sharpa_one_arm_lift_tray)
    INSTRUCTION=${LANGUAGE_INSTRUCTION:-'Pick up both objects with the right hand and place them in the tray.'}
    ;;
  sharpa_one_arm_box_lid)
    INSTRUCTION=${LANGUAGE_INSTRUCTION:-'Pick up the lid by its handle with the right hand and place it on the box.'}
    DEFAULT_EPISODE_LENGTH_S=15
    ;;
  sharpa_one_arm_can_sort_random)
    INSTRUCTION=${LANGUAGE_INSTRUCTION:-'Pick the can and put it in the box of the same color.'}
    ;;
  *) INSTRUCTION=${LANGUAGE_INSTRUCTION:?Set LANGUAGE_INSTRUCTION for the selected TASK_NAME.} ;;
esac
LAB_ROOT=${LAB_ROOT:-"$ROOT/submodules/IsaacLab"}
GROOT_ROOT=${GROOT_ROOT:-"$ROOT/submodules/Isaac-GR00T"}
RECORDED_COUNT=${RECORDED_COUNT:-300}
GENERATED_COUNT=${GENERATED_COUNT:-1000}
DATA_SOURCE=${DATA_SOURCE:-recorded}
PORT=${PORT:-5555}
SEED=${SEED:-42}
EVAL_SEED=${EVAL_SEED:-7}
EPISODE_LENGTH_S=${EPISODE_LENGTH_S:-$DEFAULT_EPISODE_LENGTH_S}
source_stem=$TASK
if [[ "$SOURCE_EMBODIMENT" != "$PANDA" ]]; then source_stem+="_${SOURCE_EMBODIMENT}"; fi
RECORDED="datasets/${source_stem}_recorded_${RECORDED_COUNT}.hdf5"
TARGET_RECORDED=$RECORDED
work_stem=$source_stem
if [[ "$EMBODIMENT" != "$SOURCE_EMBODIMENT" ]]; then
  work_stem+="_to_${EMBODIMENT}"
  TARGET_RECORDED="datasets/${work_stem}_retargeted_${RECORDED_COUNT}.hdf5"
fi
ANNOTATED="datasets/${work_stem}_annotated_${RECORDED_COUNT}.hdf5"
GENERATED="datasets/${work_stem}_generated_${RECORDED_COUNT}_${GENERATED_COUNT}.hdf5"
RECORDED_REPLAY="${TARGET_RECORDED%.hdf5}_joint_3cam_replay.hdf5"
GENERATED_REPLAY="${GENERATED%.hdf5}_joint_3cam_replay.hdf5"
case "$DATA_SOURCE" in
  recorded) INPUT_REPLAY=$RECORDED_REPLAY ;;
  generated) INPUT_REPLAY=$GENERATED_REPLAY ;;
  *) fail 'DATA_SOURCE must be recorded or generated.' ;;
esac
DATASET="$ROOT/${INPUT_REPLAY%.hdf5}/lerobot"
REPLAY_FILENAME=${INPUT_REPLAY##*/}
MODEL_DIR=${MODEL_DIR:-"$ROOT/models/${REPLAY_FILENAME%.hdf5}"}
BASE_MODEL=${BASE_MODEL:-nvidia/GR00T-N1.6-3B}
MAX_STEPS=${MAX_STEPS:-50000}
CHECKPOINT=${CHECKPOINT:-"$MODEL_DIR/checkpoint-$MAX_STEPS"}
MODALITY="$ROOT/isaaclab_arena_gr00t/embodiments/sharpa_panda/sharpa_panda_right_arm_data_config.py"
DATASET_CFG="isaaclab_arena_gr00t/lerobot/config/${EMBODIMENT}_config.yaml"
POLICY_CLASS=SharpaRightArmGr00tPolicy
if [[ "$EMBODIMENT" == "$AUBO" ]]; then POLICY_CLASS=SharpaAuboI5RightArmGr00tPolicy; fi
ENV_ARGS=(--embodiment "$EMBODIMENT" --episode_length_s "$EPISODE_LENGTH_S")
POSE_ENV_ARGS=("${ENV_ARGS[@]}" --control_mode pose --randomization_seed "$SEED")
REGISTER=(--external_callback isaaclab_arena.environments.isaaclab_interop.environment_registration_callback --task "$TASK")

replay() {
  require_file "$1"
  require_new "$2"
  run_arena commands/replay_record_demos.py --device cpu --viz none --enable_cameras \
    --camera_names robot_pov_cam right_wrist_cam front_cam \
    --dataset_file "$1" --output_file "$2" --validate_success_rate \
    "${REGISTER[@]}" "${POSE_ENV_ARGS[@]}"
}

case "$1" in
  record)
    require_new "$RECORDED"
    # Isaac Lab intersects leftover tokens by value. Keep recorder counts attached so
    # they cannot match an Arena option's value and leak into Hydra (e.g. episode length 10).
    run_arena "$LAB_ROOT/scripts/tools/record_demos.py" --device cpu --viz kit --xr \
      --cloudxr_env "${CLOUDXR_ENV:-cloudxrjs}" --arena_teleop_device openxr \
      --dataset_file "$RECORDED" --num_demos="$RECORDED_COUNT" --num_success_steps=10 \
      "${REGISTER[@]}" --embodiment "$SOURCE_EMBODIMENT" --episode_length_s "$EPISODE_LENGTH_S" \
      --control_mode pose --randomization_seed "$SEED"
    ;;
  retarget)
    [[ "$SOURCE_EMBODIMENT" != "$EMBODIMENT" ]] || fail 'Select different SOURCE_EMBODIMENT and EMBODIMENT.'
    require_file "$RECORDED"
    require_new "$TARGET_RECORDED"
    run_arena commands/replay_record_demos.py --device cpu --viz none --retarget_sharpa_arm --retarget_pose_only \
      --retarget_warmup_steps "${RETARGET_WARMUP_STEPS:-100}" \
      --dataset_file "$RECORDED" --output_file "$TARGET_RECORDED" "${REGISTER[@]}" "${POSE_ENV_ARGS[@]}"
    ;;
  annotate)
    require_file "$TARGET_RECORDED"
    require_new "$ANNOTATED"
    annotate_status=0
    run_arena "$LAB_ROOT/scripts/imitation_learning/isaaclab_mimic/annotate_demos.py" \
      --device cpu --viz none --mimic --auto --input_file "$TARGET_RECORDED" --output_file "$ANNOTATED" \
      "${REGISTER[@]}" "${POSE_ENV_ARGS[@]}" || annotate_status=$?
    require_file "$ANNOTATED"
    # Some Isaac Lab versions exit with the number of successful annotations, not zero.
    run_arena -c '
import sys
import h5py
with h5py.File(sys.argv[1], "r") as output:
    count = len(output["data"])
status = int(sys.argv[2])
if count == 0 or status not in (0, count % 256):
    sys.exit(f"Annotation failed: exit status {status}, {count} annotated episodes")
' "$ANNOTATED" "$annotate_status"
    ;;
  generate)
    require_file "$ANNOTATED"
    require_new "$GENERATED"
    run_arena -m isaaclab_arena_gr00t.lerobot.sharpa_dataset "$ANNOTATED" --right-arm-only
    run_arena "$LAB_ROOT/scripts/imitation_learning/isaaclab_mimic/generate_dataset.py" \
      --device cpu --viz none --mimic --num_envs "${MIMIC_NUM_ENVS:-1}" --generation_num_trials "$GENERATED_COUNT" \
      --input_file "$ANNOTATED" --output_file "$GENERATED" \
      --external_callback isaaclab_arena.environments.isaaclab_interop.mimic_generation_registration_callback \
      --task "$TASK" "${POSE_ENV_ARGS[@]}"
    ;;
  replay-recorded) replay "$TARGET_RECORDED" "$RECORDED_REPLAY" ;;
  replay-generated) replay "$GENERATED" "$GENERATED_REPLAY" ;;
  convert)
    require_file "$INPUT_REPLAY"
    require_new "$DATASET"
    run_arena isaaclab_arena_gr00t/lerobot/convert_hdf5_to_lerobot.py \
      --yaml_file "$DATASET_CFG" --hdf5_name "$REPLAY_FILENAME" \
      --language_instruction "$INSTRUCTION" --skip_failed_episodes
    require_file "$DATASET/meta/info.json"
    ;;
  train)
    require_file "$DATASET/meta/info.json"
    require_new "$MODEL_DIR"
    require_file "$GROOT_ROOT/gr00t/experiment/launch_finetune.py"
    run_gr00t gr00t/experiment/launch_finetune.py --dataset-path "$DATASET" --output-dir "$MODEL_DIR" \
      --modality-config-path "$MODALITY" --embodiment-tag NEW_EMBODIMENT --base-model-path "$BASE_MODEL" \
      --num-gpus 1 --global-batch-size "${GLOBAL_BATCH_SIZE:-16}" \
      --gradient-accumulation-steps "${GRAD_ACCUM:-1}" --max-steps "$MAX_STEPS" \
      --save-steps "${SAVE_STEPS:-10000}" --save-total-limit 2 --dataloader-num-workers "${DATALOADER_WORKERS:-4}" \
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
      --policy_type "isaaclab_arena_gr00t.policy.sharpa_gr00t_policy.${POLICY_CLASS}" \
      --remote_host 127.0.0.1 --remote_port "$PORT" --action_chunk_length "${ACTION_CHUNK_LENGTH:-16}" \
      --language_instruction "$INSTRUCTION" --num_envs 1 --num_episodes "${EVAL_EPISODES:-3}" \
      --record_camera_video --record_actions --no-action_smoothing \
      "$TASK" "${ENV_ARGS[@]}" --control_mode joint --randomization_seed "$EVAL_SEED"
    ;;
  *) usage; fail "Unknown stage: $1" ;;
esac
