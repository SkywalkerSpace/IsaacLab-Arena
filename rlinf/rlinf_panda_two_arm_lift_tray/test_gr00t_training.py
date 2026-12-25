# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import sys
import unittest
from queue import Empty
from types import ModuleType
from unittest.mock import Mock, PropertyMock, call, patch

import torch
from torch import nn

from panda_two_arm_lift_tray_rlinf import _build_gr00t_n1d6, _receive_sim_observation


class _Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(2, 2)
        self.action_head = nn.ModuleDict(
            {"action_decoder": nn.Linear(2, 2).requires_grad_(False), "value_head": nn.Linear(2, 1)}
        )


class Gr00tTrainingTest(unittest.TestCase):
    def test_head_only_actor_freezes_backbone_before_training(self):
        model = self._build_policy({"freeze_vl_backbone": True})
        self.assertTrue(all(not param.requires_grad for param in model.backbone.parameters()))
        self.assertTrue(all(param.requires_grad for param in model.action_head.parameters()))

        features = model.backbone(torch.ones(1, 2))
        action = model.action_head["action_decoder"](features)
        value = model.action_head["value_head"](features)
        (action.sum() + value.sum()).backward()
        self.assertTrue(all(param.grad is None for param in model.backbone.parameters()))
        self.assertTrue(all(param.grad is not None for param in model.action_head.parameters()))

    def test_builder_preserves_checkpoint_flags_when_disabled(self):
        for cfg in ({}, {"freeze_vl_backbone": False}):
            with self.subTest(cfg=cfg):
                model = self._build_policy(cfg)
                self.assertTrue(model.backbone.weight.requires_grad)
                self.assertFalse(model.action_head["action_decoder"].weight.requires_grad)

    def _build_policy(self, cfg):
        stock = ModuleType("rlinf.models.embodiment.gr00t.gr00t_n1d6")
        stock.get_model = Mock(return_value=_Policy())
        with patch.dict(sys.modules, {stock.__name__: stock}):
            model = _build_gr00t_n1d6(cfg, torch.bfloat16)
        stock.get_model.assert_called_once_with(cfg, torch.bfloat16)
        return model


class SimObservationTest(unittest.TestCase):
    def test_slow_simulator_can_still_return_observation(self):
        process = Mock(exitcode=None)
        obs_queue = Mock()
        observation = object()
        obs_queue.get.side_effect = [Empty, observation]

        self.assertIs(_receive_sim_observation(process, obs_queue, "reset"), observation)
        self.assertEqual(obs_queue.get.call_args_list, [call(timeout=1.0), call(timeout=1.0)])

    def test_simulator_exit_while_waiting_reports_exit_code(self):
        process = Mock(pid=123)
        type(process).exitcode = PropertyMock(side_effect=[None, 139])
        obs_queue = Mock()
        obs_queue.get.side_effect = Empty

        with self.assertRaisesRegex(RuntimeError, r"pid=123.*code 139 during step"):
            _receive_sim_observation(process, obs_queue, "step")
        obs_queue.get.assert_called_once_with(timeout=1.0)
