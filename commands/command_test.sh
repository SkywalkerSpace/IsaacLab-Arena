#!/usr/bin/env bash

export NUM_RECORDED_DEMOS=300

export NUM_GENERATED_DEMOS=1000

export DATASET_DIR=datasets


function run_evaluation() {
  CUDA_VISIBLE_DEVICES=3 python isaaclab_arena/evaluation/policy_runner.py \
    --policy_type isaaclab_arena_gr00t.policy.gr00t_remote_closedloop_policy.Gr00tRemoteClosedloopPolicy \
    --language_instruction "${LANGUAGE_INSTRUCTION}" \
    --policy_config_yaml_path isaaclab_arena_gr00t/policy/config/gr1_two_arm_relative_config.yaml \
    --viz none \
    --remote_host 127.0.0.1 \
    --remote_port 5555 \
    --num_episodes 25 \
    --enable_cameras \
    --record_viewport_video \
    --record_camera_video \
    --record_actions \
    --no-finger_action_smoothing \
    "${TASK_NAME}" \
    --embodiment gr1_joint \
    --randomization_seed 7
}


export TASK_NAME=gr1_two_arm_box_cleanup
export LANGUAGE_INSTRUCTION="move the box lid onto the box"
run_evaluation;
sleep 1;

export TASK_NAME=gr1_two_arm_drawer_cleanup
export LANGUAGE_INSTRUCTION="pick the cup and open the drawer, then put the cup in the drawer and close the drawer"
run_evaluation;
sleep 1;

export TASK_NAME=gr1_two_arm_lift_tray
export LANGUAGE_INSTRUCTION="put the two objects in the tray and then lift the tray"
run_evaluation;
sleep 1;

export TASK_NAME=gr1_two_arm_can_sort_random
export LANGUAGE_INSTRUCTION="pick the can and put it in the box of the same color"
run_evaluation;
sleep 1;

export TASK_NAME=gr1_two_arm_coffee
export LANGUAGE_INSTRUCTION="insert the coffee pod into the coffee machine and close the lid"
run_evaluation;
sleep 1;

export TASK_NAME=gr1_two_arm_pouring
export LANGUAGE_INSTRUCTION="pick up the cup, pour the ball into the bowl, then pick up the bowl and place it on the tray"
run_evaluation;
