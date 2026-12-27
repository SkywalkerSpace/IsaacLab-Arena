# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_sharpa_arm_initial_states_match(simulation_app):
    from isaaclab_arena.embodiments.sharpa_home_ik import SharpaPalmKinematics
    from isaaclab_arena.embodiments.sharpa_panda import SharpaAuboI5RightArm, SharpaPandaRightArm
    from isaaclab_arena.utils.sharpa_schema import TRACKED_FINGER_JOINT_SUFFIXES

    def initial_state(embodiment):
        cfg = embodiment.scene_config.right_arm
        joint_names = embodiment.arm_joint_names
        fk = SharpaPalmKinematics(cfg.spawn.usd_path, joint_names, cfg.init_state.pos, cfg.init_state.rot)
        T_E_P = fk.palm_pose([cfg.init_state.joint_pos[name] for name in joint_names])
        fingers = [cfg.init_state.joint_pos[f"right_{suffix}"] for suffix in TRACKED_FINGER_JOINT_SUFFIXES]
        return T_E_P, fingers

    for pose_mode in (False, True):
        T_E_P_panda, panda_fingers = initial_state(SharpaPandaRightArm(enable_pose_control=pose_mode))
        T_E_P_aubo, aubo_fingers = initial_state(SharpaAuboI5RightArm(enable_pose_control=pose_mode))
        np.testing.assert_allclose(T_E_P_aubo[:3, 3], T_E_P_panda[:3, 3], atol=1e-4)
        np.testing.assert_allclose(T_E_P_aubo[:3, :3], T_E_P_panda[:3, :3], atol=1e-3)
        assert aubo_fingers == panda_fingers == [0.0] * 22
    return True


def test_sharpa_arm_initial_states_match(monkeypatch):
    monkeypatch.delenv("AUBO_I5_SHARPA_USD", raising=False)
    monkeypatch.delenv("AUBO_I5_SHARPA_CALIBRATION", raising=False)
    assert run_function_with_persistent_simulation_app(_test_sharpa_arm_initial_states_match)
