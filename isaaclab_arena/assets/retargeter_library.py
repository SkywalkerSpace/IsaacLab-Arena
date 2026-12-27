# Copyright (c) 2025-2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING

from isaaclab_arena.assets.register import register_retargeter
from isaaclab_arena.utils.sharpa_schema import RIGHT_ARM_SIDES, SIDES

if TYPE_CHECKING:
    from isaaclab.devices import DeviceCfg
    from isaaclab_teleop import IsaacTeleopCfg

    from isaaclab_arena.assets.device_library import TeleopDeviceBase


class RetargetterBase(ABC):
    """Base class for teleop retargeter entries in the Arena registry.

    Subclasses associate a (device, embodiment) pair with a pipeline builder
    function compatible with ``IsaacTeleopCfg.pipeline_builder``.
    """

    device: str
    embodiment: str

    @abstractmethod
    def get_pipeline_builder(self, embodiment: object) -> Callable | None:
        """Return an isaacteleop pipeline builder callable, or None if not applicable."""
        raise NotImplementedError

    def get_device_cfg(self, device: TeleopDeviceBase, embodiment: object) -> DeviceCfg | IsaacTeleopCfg:
        """Configure a device to emit this embodiment's actions.

        Args:
            device: Arena teleoperation device to configure.
            embodiment: Embodiment receiving the device's actions.

        Returns:
            Configuration for the selected device and embodiment.
        """
        return device.get_device_cfg(pipeline_builder=self.get_pipeline_builder(embodiment), embodiment=embodiment)


@register_retargeter
class GR1T2PinkIsaacTeleopRetargeter(RetargetterBase):
    """Isaac Teleop pipeline builder for GR1T2 with Pink IK and dex hand retargeting."""

    device = "openxr"
    embodiment = "gr1_pink"

    def __init__(self):
        pass

    def get_pipeline_builder(self, embodiment: object) -> Callable:
        from isaaclab_tasks.contrib.pick_place.pickplace_gr1t2_env_cfg import build_gr1t2_pickplace_pipeline

        return lambda: build_gr1t2_pickplace_pipeline()[0]


class _SharpaOpenXRRetargeter(RetargetterBase):
    """OpenXR pipeline for arms equipped with Sharpa hands."""

    device = "openxr"
    sides = SIDES

    def get_pipeline_builder(self, embodiment: object) -> Callable:
        from isaaclab_arena.embodiments.sharpa_xr_input import build_sharpa_openxr_pipeline

        def build():
            if not getattr(embodiment, "enable_openxr", False):
                raise ValueError("The Sharpa embodiment must be created with enable_openxr=True for the XR action layout.")
            return build_sharpa_openxr_pipeline(self.sides)

        return build


@register_retargeter
class SharpaPandaOpenXRRetargeter(_SharpaOpenXRRetargeter):
    """Retarget OpenXR input for Panda arms with Sharpa hands."""

    embodiment = "sharpa_panda"


@register_retargeter
class SharpaPandaRightArmOpenXRRetargeter(_SharpaOpenXRRetargeter):
    """Retarget only the right OpenXR hand for the single-arm Panda."""

    embodiment = "sharpa_panda_right_arm"
    sides = RIGHT_ARM_SIDES


@register_retargeter
class SharpaAuboI5RightArmOpenXRRetargeter(_SharpaOpenXRRetargeter):
    """Retarget the right OpenXR hand for an AUBO i5 with Sharpa."""

    embodiment = "sharpa_aubo_i5_right_arm"
    sides = RIGHT_ARM_SIDES


@register_retargeter
class G1WbcPinkIsaacTeleopRetargeter(RetargetterBase):
    """Isaac Teleop pipeline builder for G1 WBC Pink (locomanipulation: wrist + TriHand + locomotion)."""

    device = "openxr"
    embodiment = "g1_wbc_pink"

    def __init__(self):
        pass

    def get_pipeline_builder(self, embodiment: object) -> Callable:
        from isaaclab_arena_g1.teleop.g1_pink_locomanipulation_pipeline import _build_g1_pink_locomanipulation_pipeline

        return _build_g1_pink_locomanipulation_pipeline


@register_retargeter
class G1WbcAgilePinkIsaacTeleopRetargeter(RetargetterBase):
    """Isaac Teleop pipeline builder for G1 WBC AGILE with Pink IK."""

    device = "openxr"
    embodiment = "g1_wbc_agile_pink"

    def __init__(self):
        pass

    def get_pipeline_builder(self, embodiment: object) -> Callable:
        from isaaclab_arena_g1.teleop.g1_pink_locomanipulation_pipeline import _build_g1_pink_locomanipulation_pipeline

        return _build_g1_pink_locomanipulation_pipeline


@register_retargeter
class FrankaKeyboardRetargeter(RetargetterBase):
    device = "keyboard"
    embodiment = "franka_ik"

    def __init__(self):
        pass

    def get_pipeline_builder(self, embodiment: object) -> Callable | None:
        return None


@register_retargeter
class FrankaSpaceMouseRetargeter(RetargetterBase):
    device = "spacemouse"
    embodiment = "franka_ik"

    def __init__(self):
        pass

    def get_pipeline_builder(self, embodiment: object) -> Callable | None:
        return None


@register_retargeter
class DroidDifferentialIKKeyboardRetargeter(RetargetterBase):
    device = "keyboard"
    embodiment = "droid_differential_ik"

    def __init__(self):
        pass

    def get_pipeline_builder(self, embodiment: object) -> Callable | None:
        return None

    def get_device_cfg(self, device: TeleopDeviceBase, embodiment: object) -> DeviceCfg:
        from isaaclab_arena.embodiments.droid.teleop import DroidSe3Keyboard

        cfg = super().get_device_cfg(device, embodiment)
        cfg.class_type = DroidSe3Keyboard
        return cfg


@register_retargeter
class DroidDifferentialIKSpaceMouseRetargeter(RetargetterBase):
    device = "spacemouse"
    embodiment = "droid_differential_ik"

    def get_pipeline_builder(self, embodiment: object) -> Callable | None:
        return None

    def get_device_cfg(self, device: TeleopDeviceBase, embodiment: object) -> DeviceCfg:
        from isaaclab_arena.embodiments.droid.teleop import DroidSe3SpaceMouse

        cfg = super().get_device_cfg(device, embodiment)
        cfg.class_type = DroidSe3SpaceMouse
        return cfg


@register_retargeter
class AgibotKeyboardRetargeter(RetargetterBase):
    device = "keyboard"
    embodiment = "agibot"

    def __init__(self):
        pass

    def get_pipeline_builder(self, embodiment: object) -> Callable | None:
        return None


@register_retargeter
class GalbotKeyboardRetargeter(RetargetterBase):
    device = "keyboard"
    embodiment = "galbot"

    def __init__(self):
        pass

    def get_pipeline_builder(self, embodiment: object) -> Callable | None:
        return None
