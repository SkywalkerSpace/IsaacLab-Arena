#!/bin/bash

function run_training() {
  local task_status
  export NUM_RECORDED_DEMOS=300
  export NUM_GENERATED_DEMOS=1000
  export DATASET_DIR=datasets
  export TENSORBOARD_LOGGING_DIR=/home/mayuhang/IsaacLab-Arena/tensorboard

  if uv run python gr00t/experiment/launch_finetune.py \
    --dataset-path "../../datasets/${TSAK_NAME}_recorded_${NUM_RECORDED_DEMOS}_replay/lerobot" \
    --output-dir "../../models/${TSAK_NAME}_${NUM_RECORDED_DEMOS}/" \
    --modality-config-path ../../isaaclab_arena_gr00t/embodiments/gr1/gr1_two_arm_relative_data_config.py \
    --global-batch-size 16 \
    --gradient-accumulation-steps 1 \
    --max-steps 50000 \
    --num-gpus 1 \
    --save-steps 10000 \
    --base-model-path /home/mayuhang/models/GR00T-N1.6-3B \
    --no-tune-llm \
    --no-tune-visual \
    --tune-projector \
    --tune-diffusion-model \
    --dataloader-num-workers 4 \
    --embodiment-tag GR1 \
    --save-total-limit 2; then
    return 0
  else
    task_status=$?
    printf 'Training failed: task=%s GPU=%s (exit %s)\n' "$TSAK_NAME" "$CUDA_VISIBLE_DEVICES" "$task_status" >&2
    return "$task_status"
  fi
}

function cuda1() {
  local group_status=0

  export CUDA_VISIBLE_DEVICES=1

  export TSAK_NAME=gr1_two_arm_box_cleanup
  export LANGUAGE_INSTRUCTION="move the box lid onto the box"

  run_training || group_status=$?

  export TSAK_NAME=gr1_two_arm_drawer_cleanup
  export LANGUAGE_INSTRUCTION="pick the cup and open the drawer, then put the cup in the drawer and close the drawer"

  run_training || group_status=$?
  return "$group_status"
}

function cuda2() {
  local group_status=0
  export CUDA_VISIBLE_DEVICES=2

  export TSAK_NAME=gr1_two_arm_lift_tray
  export LANGUAGE_INSTRUCTION="put the two objects in the tray and then lift the tray"

  run_training || group_status=$?

  export TSAK_NAME=gr1_two_arm_can_sort_random
  export LANGUAGE_INSTRUCTION="pick the can and put it in the box of the same color"

  run_training || group_status=$?
  return "$group_status"
}

function cuda3() {
  local group_status=0

  export CUDA_VISIBLE_DEVICES=3

  export TSAK_NAME=gr1_two_arm_coffee
  export LANGUAGE_INSTRUCTION="insert the coffee pod into the coffee machine and close the lid"

  run_training || group_status=$?

  export TSAK_NAME=gr1_two_arm_pouring
  export LANGUAGE_INSTRUCTION="pick up the cup, pour the ball into the bowl, then pick up the bowl and place it on the tray"

  run_training || group_status=$?
  return "$group_status"
}

# Run GPU groups in parallel; training commands inside each group stay sequential.
cuda1 &
pid1=$!
cuda2 &
pid2=$!
cuda3 &
pid3=$!

status=0
for pid in "$pid1" "$pid2" "$pid3"; do
  wait "$pid" || status=$?
done
exit "$status"
