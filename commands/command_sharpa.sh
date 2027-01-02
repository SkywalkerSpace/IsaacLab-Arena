#!/usr/bin/env bash
# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# export TASK_NAME=sharpa_one_arm_***
# export LANGUAGE_INSTRUCTION=

# bash commands/command_sharpa.sh record --sharpa_arm aubo_i5
# bash commands/command_sharpa.sh replay-recorded --task $TASK_NAME --sharpa_arm aubo_i5 
# bash commands/command_sharpa.sh convert --task $TASK_NAME --sharpa_arm aubo_i5

# CUDA_VISIBLE_DEVICES=3 GROOT_ROOT=/home/mayuhang/IsaacLab-Arena/submodules/Isaac-GR00T BASE_MODEL=/home/mayuhang/models/GR00T-N1.6-3B bash commands/command_sharpa.sh train-multitask --sharpa_arm aubo_i5 --task sharpa_one_arm_lift_tray --task sharpa_one_arm_can_sort_random 

# CUDA_VISIBLE_DEVICES=3 CHECKPOINT=/home/mayuhang/IsaacLab-Arena/models/sharpa_one_arm_lift_tray_can_sort_random_aubo_i5_recorded_200_multitask/checkpoint-100000/ bash commands/command_sharpa.sh serve --sharpa_arm aubo_i5
# CUDA_VISIBLE_DEVICES=3 bash commands/command_sharpa.sh evaluate --task "$TASK_NAME" --sharpa_arm aubo_i5


set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

usage() {
  printf '%s\n' \
    'Usage: bash commands/command_sharpa.sh STAGE [--task TASK] [--sharpa_arm panda|aubo_i5]' \
    'Stages: record, retarget, annotate, generate, replay-recorded, replay-generated,' \
    '        convert, train, train-multitask, open-loop, serve, evaluate' \
    'Multi-task: train-multitask --task TASK --task TASK [--task TASK ...]' \
    '            [--dataset-weights WEIGHT ...] [--dry-run]' \
    'Multi-task max steps default to 50000 per task; MAX_STEPS overrides the total.' \
    'Convert each task separately with the same arm and data source. Weights default to equal.' \
    'Set MODEL_DIR when serving or evaluating the multi-task checkpoint (one task per evaluation).' \
    'Tasks (prefix sharpa_one_arm_): lift_tray (default), box_lid, can_sort_random,' \
    '        coffee, drawer_cleanup, pouring. TASK_NAME and LANGUAGE_INSTRUCTION can override defaults.' \
    'Panda is the default. Aubo i5 uses the repository right Sharpa USD unless AUBO_I5_SHARPA_USD is set.' \
    'Aubo i5 record uses a faster live XR target rate; pose replay keeps its original rate.' \
    'Use the same task and arm for all single-task stages. For cross-arm demos, also pass' \
    '  --source_sharpa_arm panda|aubo_i5 to each stage, and run retarget after record.' \
    'For lift_tray, record demos by placing obj1 first and then obj0.' \
    'DATA_SOURCE=recorded (default) uses replay-recorded; generated uses replay-generated after annotate and generate.' \
    'Keep RECORDED_COUNT (default 200) and GENERATED_COUNT (default 1000) the same across stages.' \
    'Arena: ARENA_PYTHON (default .venv/bin/python), LAB_ROOT, CLOUDXR_ENV.' \
    'GR00T: GROOT_ROOT, CUDA_VISIBLE_DEVICES, MODEL_DIR, CHECKPOINT. Run serve before evaluate; match PORT.' \
    'Train requires the GR00T checkpoint patch (see commands/patch.md).' \
    'The last 4 LLM layers are trainable by default; set TUNE_TOP_LLM_LAYERS=0 to freeze the LLM.' \
    'Checkpoints save trainable weights by default; set SAVE_TRAINABLE_ONLY=0 for full weights.'
}

fail() { printf 'Error: %s\n' "$*" >&2; exit 1; }
require_file() { [[ -f "$1" ]] || fail "Missing input: $1"; }
require_new() { [[ ! -e "$1" ]] || fail "Output already exists: $1"; }
run_arena() {
  local python=${ARENA_PYTHON:-"$ROOT/.venv/bin/python"}
  command -v "$python" >/dev/null || fail 'Select the Arena runtime via ARENA_PYTHON or .venv/bin/python.'
  "$python" "$@"
}
run_gr00t() { (cd "$GROOT_ROOT" && PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" uv run python "$@"); }

arm_name() {
  case "$1" in
    panda) printf '%s\n' panda ;;
    aubo_i5|aubo) printf '%s\n' aubo_i5 ;;
    *) fail "Unsupported Sharpa arm: $1 (expected panda or aubo_i5)" ;;
  esac
}

STAGE=${1:-help}
case "$STAGE" in
  help|-h|--help) usage; exit 0 ;;
  record|retarget|annotate|generate|replay-recorded|replay-generated|convert|train|train-multitask|open-loop|serve|evaluate) ;;
  *) usage; fail "Unknown stage: $STAGE" ;;
esac
shift
TASK=${TASK_NAME:-sharpa_one_arm_lift_tray}
ARM=panda
SOURCE_ARM=
TASKS=()
DATASET_WEIGHTS=()
DRY_RUN=0
while (($#)); do
  case "$1" in
    --task|--sharpa_arm|--source_sharpa_arm)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || fail "$1 requires a value."
      case "$1" in
        --task)
          if [[ "$STAGE" == train-multitask ]]; then TASKS+=("$2"); else TASK=$2; fi
          ;;
        --sharpa_arm) ARM=$2 ;;
        --source_sharpa_arm) SOURCE_ARM=$2 ;;
      esac
      shift 2
      ;;
    --dataset-weights)
      [[ "$STAGE" == train-multitask ]] || fail "$1 is only supported by train-multitask."
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || fail "$1 requires weights."
      shift
      while [[ $# -gt 0 && "$1" != --* && "$1" != -h ]]; do
        DATASET_WEIGHTS+=("$1")
        shift
      done
      ;;
    --dry-run)
      [[ "$STAGE" == train-multitask ]] || fail "$1 is only supported by train-multitask."
      DRY_RUN=1
      shift
      ;;
    -h|--help) usage; exit 0 ;;
    *) fail "Unknown argument: $1" ;;
  esac
done
ARM=$(arm_name "$ARM")
SOURCE_ARM=$(arm_name "${SOURCE_ARM:-$ARM}")

task_instruction() {
  case "$1" in
    sharpa_one_arm_lift_tray) printf '%s\n' 'Pick up both objects with the right hand and place them in the tray.' ;;
    sharpa_one_arm_box_lid) printf '%s\n' 'Pick up the lid by its handle and place it on the box.' ;;
    sharpa_one_arm_can_sort_random) printf '%s\n' 'Pick the can and put it in the box of the same color.' ;;
    sharpa_one_arm_coffee) printf '%s\n' 'Insert the coffee pod into the coffee machine and close the lid.' ;;
    sharpa_one_arm_drawer_cleanup) printf '%s\n' 'Pick up the cup and open the drawer, then put the cup in the drawer and close it.' ;;
    sharpa_one_arm_pouring) printf '%s\n' 'Pick up the cup, pour the ball into the bowl, then pick up the bowl and place it on the tray.' ;;
    *) fail "Unsupported single-arm task: $1" ;;
  esac
}
LAB_ROOT=${LAB_ROOT:-"$ROOT/submodules/IsaacLab"}
GROOT_ROOT=${GROOT_ROOT:-"$ROOT/submodules/Isaac-GR00T"}
RECORDED_COUNT=${RECORDED_COUNT:-200}
GENERATED_COUNT=${GENERATED_COUNT:-1000}
DATA_SOURCE=${DATA_SOURCE:-recorded}
PORT=${PORT:-5555}
SEED=${SEED:-42}
EVAL_SEED=${EVAL_SEED:-7}
set_dataset_paths() {
  local source_stem="${1}_${SOURCE_ARM}" work_stem
  work_stem=$source_stem
  RECORDED="datasets/${source_stem}_recorded_${RECORDED_COUNT}.hdf5"
  TARGET_RECORDED=$RECORDED
  if [[ "$ARM" != "$SOURCE_ARM" ]]; then
    work_stem="${source_stem}_to_${ARM}"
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
}
BASE_MODEL=${BASE_MODEL:-nvidia/GR00T-N1.6-3B}
if [[ "$STAGE" != train-multitask ]]; then
  MAX_STEPS=${MAX_STEPS:-50000}
  DEFAULT_INSTRUCTION=$(task_instruction "$TASK")
  INSTRUCTION=${LANGUAGE_INSTRUCTION:-$DEFAULT_INSTRUCTION}
  set_dataset_paths "$TASK"
  MODEL_DIR=${MODEL_DIR:-"$ROOT/models/${REPLAY_FILENAME%.hdf5}"}
  CHECKPOINT=${CHECKPOINT:-"$MODEL_DIR/checkpoint-$MAX_STEPS"}
fi
# The modality keys are shared; the conversion YAML and rollout policy carry arm-specific joint dimensions.
MODALITY="$ROOT/isaaclab_arena_gr00t/embodiments/sharpa_panda/sharpa_panda_right_arm_data_config.py"
DATASET_CFG="isaaclab_arena_gr00t/lerobot/config/sharpa_${ARM}_right_arm_config.yaml"
POLICY_CLASS=SharpaRightArmGr00tPolicy
if [[ "$ARM" == aubo_i5 ]]; then POLICY_CLASS=SharpaAuboI5RightArmGr00tPolicy; fi
TARGET_ENV_ARGS=(--sharpa_arm "$ARM")
SOURCE_ENV_ARGS=(--sharpa_arm "$SOURCE_ARM")
if [[ -n "${EPISODE_LENGTH_S:-}" ]]; then
  TARGET_ENV_ARGS+=(--episode_length_s "$EPISODE_LENGTH_S")
  SOURCE_ENV_ARGS+=(--episode_length_s "$EPISODE_LENGTH_S")
fi
POSE_ARGS=(--control_mode pose --randomization_seed "$SEED")
REGISTER=(--external_callback isaaclab_arena.environments.isaaclab_interop.environment_registration_callback --task "$TASK")

replay() {
  require_file "$1"
  require_new "$2"
  run_arena commands/replay_record_demos.py --device cpu --viz none --enable_cameras \
    --camera_names robot_pov_cam right_wrist_cam front_cam \
    --dataset_file "$1" --output_file "$2" --validate_success_rate \
    "${REGISTER[@]}" "${TARGET_ENV_ARGS[@]}" "${POSE_ARGS[@]}"
  [[ -f "$2" ]] || fail "Replay exited without creating output: $2"
}

set_finetune_args() {
  local top_llm_layers=${TUNE_TOP_LLM_LAYERS:-4}
  [[ "$top_llm_layers" =~ ^[0-9]+$ ]] || fail 'TUNE_TOP_LLM_LAYERS must be a non-negative integer.'
  [[ -f "$GROOT_ROOT/gr00t/utils/trainable_checkpoint.py" ]] ||
    fail 'Apply the current commands/gr00t_trainable_checkpoint.patch before training (see commands/patch.md).'
  finetune_args=(
    --output-dir "$MODEL_DIR" --modality-config-path "$MODALITY"
    --embodiment-tag NEW_EMBODIMENT --base-model-path "$BASE_MODEL"
    --num-gpus 1 --global-batch-size "${GLOBAL_BATCH_SIZE:-16}"
    --gradient-accumulation-steps "${GRAD_ACCUM:-1}" --max-steps "$MAX_STEPS"
    --save-steps "${SAVE_STEPS:-10000}" --save-total-limit 2 --dataloader-num-workers "${DATALOADER_WORKERS:-4}"
    --no-tune-llm --tune-top-llm-layers "$top_llm_layers"
    --no-tune-visual --tune-projector --tune-diffusion-model
    --color-jitter-params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08
  )
  case "${SAVE_TRAINABLE_ONLY:-1}" in
    1) finetune_args+=(--save-trainable-only) ;;
    0) ;;
    *) fail 'SAVE_TRAINABLE_ONLY must be 0 or 1.' ;;
  esac
}

case "$STAGE" in
  record)
    require_new "$RECORDED"
    mkdir -p datasets
    # Keep counts attached to their flags so Isaac Lab's leftover-token filtering does not leak them into Hydra.
    run_arena "$LAB_ROOT/scripts/tools/record_demos.py" --device cpu --viz kit --xr \
      --cloudxr_env "${CLOUDXR_ENV:-cloudxrjs}" --arena_teleop_device openxr \
      --dataset_file "$RECORDED" --num_demos="$RECORDED_COUNT" --num_success_steps=10 \
      "${REGISTER[@]}" "${SOURCE_ENV_ARGS[@]}" "${POSE_ARGS[@]}"
    ;;
  retarget)
    [[ "$SOURCE_ARM" != "$ARM" ]] || fail 'Retargeting requires different --source_sharpa_arm and --sharpa_arm values.'
    require_file "$RECORDED"
    require_new "$TARGET_RECORDED"
    run_arena commands/replay_record_demos.py --device cpu --viz none --retarget_sharpa_arm --retarget_pose_only \
      --retarget_warmup_steps "${RETARGET_WARMUP_STEPS:-100}" \
      --dataset_file "$RECORDED" --output_file "$TARGET_RECORDED" \
      "${REGISTER[@]}" "${TARGET_ENV_ARGS[@]}" "${POSE_ARGS[@]}"
    ;;
  annotate)
    require_file "$TARGET_RECORDED"
    require_new "$ANNOTATED"
    annotate_status=0
    run_arena "$LAB_ROOT/scripts/imitation_learning/isaaclab_mimic/annotate_demos.py" \
      --device cpu --viz none --mimic --auto --input_file "$TARGET_RECORDED" --output_file "$ANNOTATED" \
      "${REGISTER[@]}" "${TARGET_ENV_ARGS[@]}" "${POSE_ARGS[@]}" || annotate_status=$?
    require_file "$ANNOTATED"
    # Some Isaac Lab versions return the number of successful annotations as the exit status.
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
      --task "$TASK" "${TARGET_ENV_ARGS[@]}" "${POSE_ARGS[@]}"
    ;;
  replay-recorded) replay "$TARGET_RECORDED" "$RECORDED_REPLAY" ;;
  replay-generated) replay "$GENERATED" "$GENERATED_REPLAY" ;;
  convert)
    require_file "$INPUT_REPLAY"
    require_new "$DATASET"
    run_arena isaaclab_arena_gr00t/lerobot/convert_hdf5_to_lerobot.py \
      --yaml_file "$DATASET_CFG" --hdf5_name "$REPLAY_FILENAME" \
      --language_instruction "$INSTRUCTION"
      # --skip_failed_episodes
    require_file "$DATASET/meta/info.json"
    ;;
  train)
    require_file "$DATASET/meta/info.json"
    require_new "$MODEL_DIR"
    require_file "$GROOT_ROOT/gr00t/experiment/launch_finetune.py"
    set_finetune_args
    run_gr00t gr00t/experiment/launch_finetune.py --dataset-path "$DATASET" "${finetune_args[@]}"
    ;;
  train-multitask)
    [[ -n "${TASKS[1]:-}" ]] || fail 'train-multitask requires at least two --task arguments.'
    MAX_STEPS=${MAX_STEPS:-$((50000 * ${#TASKS[@]}))}
    dataset_paths=()
    model_stem=sharpa_one_arm
    for task in "${TASKS[@]}"; do
      task_instruction "$task" >/dev/null
      set_dataset_paths "$task"
      dataset_paths+=("$DATASET")
      model_stem+="_${task#sharpa_one_arm_}"
    done
    for dataset in "${dataset_paths[@]}"; do require_file "$dataset/meta/info.json"; done
    arm_stem=$SOURCE_ARM
    if [[ "$ARM" != "$SOURCE_ARM" ]]; then arm_stem+="_to_${ARM}"; fi
    data_stem="${DATA_SOURCE}_${RECORDED_COUNT}"
    if [[ "$DATA_SOURCE" == generated ]]; then data_stem+="_${GENERATED_COUNT}"; fi
    MODEL_DIR=${MODEL_DIR:-"models/${model_stem}_${arm_stem}_${data_stem}_multitask"}
    if [[ "$MODEL_DIR" != /* ]]; then MODEL_DIR="$ROOT/$MODEL_DIR"; fi
    if [[ "$DRY_RUN" == 0 ]]; then require_new "$MODEL_DIR"; fi
    require_file "$GROOT_ROOT/gr00t/experiment/launch_finetune.py"
    set_finetune_args
    if [[ -n "${DATASET_WEIGHTS[0]+set}" ]]; then finetune_args+=(--dataset-weights "${DATASET_WEIGHTS[@]}"); fi
    if [[ "$DRY_RUN" == 1 ]]; then finetune_args+=(--dry-run); fi
    run_gr00t "$ROOT/commands/launch_finetune_multitask.py" --dataset-paths "${dataset_paths[@]}" "${finetune_args[@]}"
    ;;
  open-loop)
    eval_dataset=${OPEN_LOOP_DATASET:-$DATASET}
    require_file "$eval_dataset/meta/info.json"
    require_file "$CHECKPOINT/processor_config.json"
    run_gr00t gr00t/eval/open_loop_eval.py --dataset-path "$eval_dataset" --model-path "$CHECKPOINT" \
      --embodiment-tag NEW_EMBODIMENT --traj-ids "${OPEN_LOOP_TRAJ_ID:-0}" \
      --steps "${OPEN_LOOP_STEPS:-100}" --action-horizon 16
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
      --language_instruction "$INSTRUCTION" --num_envs 1 --num_episodes "${EVAL_EPISODES:-50}" \
      --record_camera_video \
      "$TASK" "${TARGET_ENV_ARGS[@]}" --control_mode joint --randomization_seed "$EVAL_SEED"
    ;;
    # --record_actions --no-action_smoothing
esac
