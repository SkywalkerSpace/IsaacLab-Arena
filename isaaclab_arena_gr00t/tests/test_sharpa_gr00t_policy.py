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


@pytest.fixture
def sharpa_client(monkeypatch):
    client = Mock()
    modalities = {
        "video": SimpleNamespace(modality_keys=list(CAMERA_VIDEO_KEYS.values())),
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
    return client, modalities


@pytest.mark.parametrize(
    "video_keys",
    [list(CAMERA_VIDEO_KEYS.values()), list(reversed(CAMERA_VIDEO_KEYS.values())), ["front_view"]],
    ids=["four-views", "reordered-views", "legacy-front-view"],
)
def test_sharpa_policy_sends_checkpoint_video_views(sharpa_client, video_keys):
    client, modalities = sharpa_client
    modalities["video"].modality_keys = video_keys
    config = SharpaGr00tPolicyCfg(language_instruction="Lift the tray.")
    policy = SharpaGr00tPolicy(config)
    obs = {
        "camera_obs": {
            f"{name}_rgb": torch.full((1, 512, 512, 3), index, dtype=torch.uint8)
            for index, (name, key) in enumerate(CAMERA_VIDEO_KEYS.items())
            if key in video_keys
        },
        "policy": {key: torch.zeros((1, width)) for key, width in JOINT_FEATURE_GROUPS.items()},
    }
    assert policy._predict(obs, "cpu").shape == (1, 16, sum(JOINT_FEATURE_GROUPS.values()))
    video = client.get_action.call_args.args[0]["video"]
    assert list(video) == video_keys
    for index, key in enumerate(CAMERA_VIDEO_KEYS.values()):
        if key in video:
            frames = video[key]
            assert frames.shape == (1, 1, 512, 512, 3)
            assert frames.dtype == np.uint8
            assert (frames == index).all()

    missing_camera = "front_cam_rgb" if video_keys == ["front_view"] else "left_wrist_cam_rgb"
    del obs["camera_obs"][missing_camera]
    with pytest.raises(ValueError, match=missing_camera):
        policy._predict(obs, "cpu")
    assert client.get_action.call_count == 1

    modalities["video"].modality_keys = ["ego_view", "front_view"]
    with pytest.raises(ValueError, match=r"server returned \['ego_view', 'front_view'\]"):
        SharpaGr00tPolicy(config)


def test_sharpa_policy_aligns_target_blocks_with_action_manager(sharpa_client):
    policy = SharpaGr00tPolicy(SharpaGr00tPolicyCfg())
    left_targets = torch.full((1, 23), 1.0)
    right_targets = torch.full((1, 23), 2.0)
    policy._chunk = torch.cat((left_targets, right_targets), dim=-1)[:, None]
    terms = {"right_joint_pos": SimpleNamespace(action_dim=23), "left_joint_pos": SimpleNamespace(action_dim=23)}
    manager = SimpleNamespace(active_terms=list(terms), get_term=terms.__getitem__, total_action_dim=46)
    env = SimpleNamespace(unwrapped=SimpleNamespace(num_envs=1, action_manager=manager))

    torch.testing.assert_close(policy.get_action(env, {}), torch.cat((right_targets, left_targets), dim=-1))

    # Reject unequal joint blocks even if their total width still matches.
    terms["left_joint_pos"].action_dim = 24
    terms["right_joint_pos"].action_dim = 22
    with pytest.raises(ValueError, match=r"num_envs=1, action_terms=.*'right_joint_pos': 22"):
        policy.get_action(env, {})
