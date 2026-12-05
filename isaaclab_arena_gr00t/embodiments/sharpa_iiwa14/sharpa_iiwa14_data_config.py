# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""GR00T N1.6 registration with relative arm and absolute hand joint actions."""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

# Keep this file importable in the separate GR00T runtime without Arena or Isaac Sim.
_KEYS = ["left_arm_joints", "left_hand_joints", "right_arm_joints", "right_hand_joints"]
_ARM_KEYS = {"left_arm_joints", "right_arm_joints"}

sharpa_iiwa14_config = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["ego_view", "left_wrist", "right_wrist", "front_view"]),
    "state": ModalityConfig(delta_indices=[0], modality_keys=_KEYS),
    "action": ModalityConfig(
        delta_indices=list(range(16)),
        modality_keys=_KEYS,
        action_configs=[
            ActionConfig(
                # rep=ActionRepresentation.RELATIVE if key in _ARM_KEYS else ActionRepresentation.ABSOLUTE,
                rep=ActionRepresentation.RELATIVE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            )
            for key in _KEYS
        ],
    ),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.action.task_description"]),
}

register_modality_config(sharpa_iiwa14_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
