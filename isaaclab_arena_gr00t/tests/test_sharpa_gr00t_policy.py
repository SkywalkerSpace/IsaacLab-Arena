# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

import pytest

from isaaclab_arena.utils.sharpa_iiwa14_schema import CAMERA_VIDEO_KEYS, JOINT_FEATURE_GROUPS, LANGUAGE_KEY
from isaaclab_arena_gr00t.policy.sharpa_gr00t_policy import SharpaGr00tPolicy, SharpaGr00tPolicyCfg

pytestmark = pytest.mark.gr00t_policy


def test_sharpa_policy_sends_four_ordered_video_views(monkeypatch):
    client = Mock()
    video_keys = list(CAMERA_VIDEO_KEYS.values())
    modalities = {
        "video": SimpleNamespace(modality_keys=video_keys),
        "state": SimpleNamespace(modality_keys=list(JOINT_FEATURE_GROUPS)),
        "action": SimpleNamespace(modality_keys=list(JOINT_FEATURE_GROUPS)),
        "language": SimpleNamespace(modality_keys=[LANGUAGE_KEY]),
    }
    client.get_modality_config.return_value = modalities
    client.get_action.return_value = (
        {key: np.zeros((1, 16, width), dtype=np.float32) for key, width in JOINT_FEATURE_GROUPS.items()},
        None,
    )
    server_client = ModuleType("gr00t.policy.server_client")
    monkeypatch.setattr(server_client, "PolicyClient", Mock(return_value=client), raising=False)
    monkeypatch.setitem(sys.modules, "gr00t.policy.server_client", server_client)

    config = SharpaGr00tPolicyCfg(language_instruction="Lift the tray.")
    policy = SharpaGr00tPolicy(config)
    obs = {
        "camera_obs": {
            f"{name}_rgb": torch.full((1, 512, 512, 3), index, dtype=torch.uint8)
            for index, name in enumerate(CAMERA_VIDEO_KEYS)
        },
        "policy": {key: torch.zeros((1, width)) for key, width in JOINT_FEATURE_GROUPS.items()},
    }
    assert policy._predict(obs, "cpu").shape == (1, 16, sum(JOINT_FEATURE_GROUPS.values()))
    video = client.get_action.call_args.args[0]["video"]
    assert list(video) == video_keys
    for index, frames in enumerate(video.values()):
        assert frames.shape == (1, 1, 512, 512, 3)
        assert frames.dtype == np.uint8
        assert (frames == index).all()

    del obs["camera_obs"]["left_wrist_cam_rgb"]
    with pytest.raises(ValueError, match="left_wrist_cam_rgb"):
        policy._predict(obs, "cpu")
    assert client.get_action.call_count == 1

    modalities["video"].modality_keys = ["front_view"]
    with pytest.raises(ValueError, match="Wrong checkpoint modality for 'video'"):
        SharpaGr00tPolicy(config)
