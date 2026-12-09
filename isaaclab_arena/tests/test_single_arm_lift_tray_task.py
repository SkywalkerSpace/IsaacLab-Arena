# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import math
from types import SimpleNamespace

from isaaclab_arena.tests.utils.persistent_simulation_app import run_function_with_persistent_simulation_app


def _test_single_arm_lift_tray_signals(simulation_app):
    import torch

    from isaaclab_arena.tasks.single_arm_lift_tray_task import SingleArmLiftTrayTask

    def pickup(name, z):
        return SimpleNamespace(name=name, get_initial_pose=lambda: SimpleNamespace(position_xyz=(0.0, 0.0, z)))

    task = SingleArmLiftTrayTask(
        obj0=pickup("obj0", 1.02),
        obj1=pickup("obj1", 1.0),
        pot=SimpleNamespace(name="pot"),
        obj0_reference_offset=(-0.06, 0.0, 0.0),
        pot_reference_offset=(0.15, 0.0, 0.0),
        success_max_speed=0.2,
    )
    # Rows cover both inside, only obj1 inside, and obj1 too high, too far, or moving too fast.
    origins = torch.tensor([[1.0, -2.0, 3.0], [2.0, 0.0, 4.0], [3.0, 0.0, 5.0], [4.0, 0.0, 6.0], [5.0, 0.0, 7.0]])
    t_W_P = origins + torch.tensor([0.0, 0.0, 1.0])
    obj0_relative_W = torch.tensor([[0.12, 0.15, 0.08]]).repeat(5, 1)
    obj0_relative_W[1] = torch.tensor([0.28, 0.15, 0.04])
    obj1_relative_W = torch.tensor(
        [[0.0, 0.15, 0.06], [0.0, 0.15, 0.06], [0.0, 0.15, 0.14], [0.15, 0.0, 0.04], [0.0, 0.15, 0.06]]
    )
    # A 90-degree pot yaw rotates the pot reference offset toward +Y.
    c = math.sqrt(0.5)
    identity = torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(5, -1)
    poses = {
        "obj0": torch.cat((t_W_P + obj0_relative_W, identity), dim=-1),
        "obj1": torch.cat((t_W_P + obj1_relative_W, identity), dim=-1),
        "pot": torch.cat((t_W_P, torch.tensor([0.0, 0.0, c, c]).expand(5, -1)), dim=-1),
    }
    # A contained object may follow the pot's motion, but excessive relative motion must fail.
    pot_angular_W = torch.tensor([[0.0, 0.0, 3.0]]).expand(5, -1)
    pot_linear_W = torch.tensor([[1.0, 0.0, 0.0]]).expand(5, -1)
    root_linear_W = {
        "obj0": pot_linear_W + torch.linalg.cross(pot_angular_W, obj0_relative_W),
        "obj1": pot_linear_W + torch.linalg.cross(pot_angular_W, obj1_relative_W),
        "pot": pot_linear_W,
    }
    root_linear_W["obj1"][-1, 2] += 0.5
    env = SimpleNamespace(
        scene=SimpleNamespace(env_origins=origins),
        arena_world=SimpleNamespace(
            get_position_w=lambda name: poses[name][:, :3],
            get_pose_w=poses.__getitem__,
            get_root_angular_velocity_w=lambda _name: pot_angular_W,
            get_root_linear_velocity_w=root_linear_W.__getitem__,
        ),
    )
    termination_cfg = task.get_termination_cfg()
    (completion,) = termination_cfg.success
    (placement,) = completion.predicate_sequence
    assert placement.func(env, **placement.params).tolist() == [True, False, False, False, False]
    assert set(termination_cfg.failures) == {"obj0_dropping", "obj1_dropping", "pot_dropping"}
    terms = task.get_observation_cfg().subtask_terms
    assert terms.obj0_lifted.func(env, **terms.obj0_lifted.params).tolist() == [True, False, True, True, True]
    assert terms.obj1_lifted.func(env, **terms.obj1_lifted.params).tolist() == [True, True, True, False, True]
    assert terms.obj1_placed.func(env, **terms.obj1_placed.params).tolist() == [True, True, False, False, False]
    return True


def test_single_arm_lift_tray_signals():
    assert run_function_with_persistent_simulation_app(_test_single_arm_lift_tray_signals)
