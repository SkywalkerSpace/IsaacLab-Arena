#!/bin/bash

CUDA_VISIBLE_DEVICES=3 uv run python "launch_finetune_multitask.py" \
  --dataset-paths \
    "../../datasets/gr1_two_arm_box_cleanup_recorded_300_replay/lerobot" \
    "../../datasets/gr1_two_arm_drawer_cleanup_recorded_300_replay/lerobot" \
    "../../datasets/gr1_two_arm_lift_tray_recorded_300_replay/lerobot" \
    "../../datasets/gr1_two_arm_can_sort_random_recorded_300_replay/lerobot" \
    "../../datasets/gr1_two_arm_coffee_recorded_300_replay/lerobot" \
    "../../datasets/gr1_two_arm_pouring_recorded_300_replay/lerobot" \
  --dataset-weights 1 1 1 1 1 1 \
  --output-dir "../../models/gr1_two_arm_multitask/" \
  --modality-config-path "../../isaaclab_arena_gr00t/embodiments/gr1/gr1_two_arm_relative_data_config.py" \
  --global-batch-size 16 \
  --gradient-accumulation-steps 8 \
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
  --save-total-limit 2
  #--color-jitter-params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08 \