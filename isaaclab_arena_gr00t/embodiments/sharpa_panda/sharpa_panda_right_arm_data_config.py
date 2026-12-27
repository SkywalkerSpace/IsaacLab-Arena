# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Register single-arm Sharpa modalities with GR00T N1.6 using relative joint actions.

Panda and Aubo I5 use the same modality names. Their LeRobot datasets provide the separate
joint widths and statistics, so train one checkpoint per arm.
"""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

# This file is loaded by GR00T in a separate runtime without Arena or Isaac Sim.
_KEYS = ["right_arm_joints", "right_hand_joints"]

sharpa_panda_right_arm_config = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["ego_view", "right_wrist", "front_view"]),
    "state": ModalityConfig(delta_indices=[0], modality_keys=_KEYS),
    "action": ModalityConfig(
        delta_indices=list(range(16)),
        modality_keys=_KEYS,
        action_configs=[
            ActionConfig(rep=ActionRepresentation.RELATIVE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT)
            for _ in _KEYS
        ],
    ),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.action.task_description"]),
}

register_modality_config(sharpa_panda_right_arm_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
