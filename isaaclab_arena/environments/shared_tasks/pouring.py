# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Pouring props and task predicates."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from isaaclab.envs import ManagerBasedRLEnv


TABLE_SURFACE_HEIGHT = 1.0
CUP_GRASP_MIN_LIFT = 0.05  # Clear the 4 cm holder with an extra 1 cm of lift.
CUP_SCALE = (0.7, 0.7, 1.1)
CUP_HOLDER_SCALE = (1.0, 1.0, 2.0)  # Raise the authored 2 cm holder to 4 cm without widening it.
BALL_SCALE = (0.5, 0.5, 0.5)
BALL_MASS = 0.10  # kg


def pouring_collision_body(root):
    """Find the sole rigid body owning collision geometry, ignoring empty imported links."""
    from pxr import Usd, UsdPhysics

    bodies = {}
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        owner = prim
        while owner and owner.GetPath().HasPrefix(root.GetPath()):
            if owner.HasAPI(UsdPhysics.RigidBodyAPI):
                bodies[str(owner.GetPath())] = owner
                break
            owner = owner.GetParent()
    assert len(bodies) == 1, (
        f"Pouring assets require one collision-bearing rigid body under {root.GetPath()}; found {list(bodies)}"
    )
    return next(iter(bodies.values()))


def _normalize_pouring_object(root):
    """Remove empty URDF links and fixed joints from a single-body pouring prop."""
    from pxr import Usd, UsdPhysics

    body = pouring_collision_body(root)
    prims = list(Usd.PrimRange(root))
    joints = [prim for prim in prims if prim.IsA(UsdPhysics.Joint)]
    assert all(prim.IsA(UsdPhysics.FixedJoint) for prim in joints), (
        f"Pouring props must not contain movable joints: {root.GetPath()}"
    )
    for prim in joints:
        prim.SetActive(False)
    for prim in prims:
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if prim != body and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
            prim.RemoveAPI(UsdPhysics.MassAPI)
    return body


def spawn_pouring_object(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Spawn pouring props as single rigid bodies with speculative continuous collision detection."""
    import isaaclab.sim as sim_utils
    from pxr import PhysxSchema, UsdPhysics

    prim = sim_utils.spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    stage = sim_utils.get_current_stage()
    for path in sim_utils.find_matching_prim_paths(prim_path):
        body = _normalize_pouring_object(stage.GetPrimAtPath(path))
        if not UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get():
            # Speculative CCD also covers angular motion and does not require scene-level swept CCD.
            PhysxSchema.PhysxRigidBodyAPI.Apply(body).CreateEnableSpeculativeCCDAttr(True)
    return prim


def spawn_pouring_ball(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Spawn a lightweight solid ball with inertia matching its scaled radius."""
    import isaaclab.sim as sim_utils
    from pxr import Gf, UsdPhysics

    ball = spawn_pouring_object(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    stage = sim_utils.get_current_stage()
    for path in sim_utils.find_matching_prim_paths(prim_path):
        body = pouring_collision_body(stage.GetPrimAtPath(path))
        mass = UsdPhysics.MassAPI.Apply(body)
        mass.CreateMassAttr(BALL_MASS)
        # Zero requests automatic inertia computation from the collider and the new mass.
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(0.0))
    return ball


def pouring_object_dropped(env: ManagerBasedRLEnv, object_name: str, minimum_height: float = 0.5) -> torch.Tensor:
    """Detect a pouring object falling below an environment-local height [m]."""
    object_height = env.scene[object_name].data.root_pos_w.torch[:, 2] - env.scene.env_origins[:, 2]
    return object_height < minimum_height


def ball_in_bowl(
    env: ManagerBasedRLEnv,
    max_xy_distance: float,
    min_height: float,
    max_height: float,
    bowl_center_xy: tuple[float, float],
) -> torch.Tensor:
    """Approximate containment using a conservative cylinder in the upright bowl's local frame."""
    import torch

    from isaaclab.managers import SceneEntityCfg
    from isaaclab.utils.math import quat_apply, quat_apply_inverse

    from isaaclab_arena.tasks.predicates.spatial import object_in_contact_with_target

    touching_bowl = object_in_contact_with_target(env, SceneEntityCfg("ball_bowl_contact"), force_threshold=0.001)
    ball = env.scene["ball"]
    bowl = env.scene["bowl"]
    q_W_B = bowl.data.root_quat_w.torch
    p_B_ball = quat_apply_inverse(q_W_B, ball.data.root_pos_w.torch - bowl.data.root_pos_w.torch)
    center_xy = p_B_ball.new_tensor(bowl_center_xy)
    up_B = p_B_ball.new_tensor((0.0, 0.0, 1.0)).expand_as(p_B_ball)
    upright = quat_apply(q_W_B, up_B)[:, 2] > 0.95
    return (
        upright
        & touching_bowl
        & (torch.linalg.vector_norm(p_B_ball[:, :2] - center_xy, dim=1) < max_xy_distance)
        & (p_B_ball[:, 2] > min_height)
        & (p_B_ball[:, 2] < max_height)
    )


def pouring_complete(
    env: ManagerBasedRLEnv,
    ball_in_bowl_params: dict,
    bowl_bottom_offset: tuple[float, float, float],
    pad_top_offset: tuple[float, float, float],
    max_xy_distance: float,
    max_height_difference: float,
    max_speed: float,
) -> torch.Tensor:
    """Require the ball inside the bowl and the upright, slow bowl resting near the pad top."""
    import torch

    from isaaclab.managers import SceneEntityCfg
    from isaaclab.utils.math import quat_apply, quat_apply_inverse

    from isaaclab_arena.tasks.predicates.spatial import object_in_contact_with_target

    touching_pad = object_in_contact_with_target(env, SceneEntityCfg("bowl_pad_contact"), force_threshold=0.001)
    bowl = env.scene["bowl"]
    pad = env.scene["pad"]
    p_W_bowl = bowl.data.root_pos_w.torch
    p_W_pad = pad.data.root_pos_w.torch
    bottom_B = p_W_bowl.new_tensor(bowl_bottom_offset).expand_as(p_W_bowl)
    top_P = p_W_pad.new_tensor(pad_top_offset).expand_as(p_W_pad)
    p_W_bottom = p_W_bowl + quat_apply(bowl.data.root_quat_w.torch, bottom_B)
    p_W_top = p_W_pad + quat_apply(pad.data.root_quat_w.torch, top_P)
    # W is world; B/P are the bowl/pad root frames.
    difference_P = quat_apply_inverse(pad.data.root_quat_w.torch, p_W_bottom - p_W_top)
    bowl_on_pad = (
        (torch.linalg.vector_norm(difference_P[:, :2], dim=1) < max_xy_distance)
        & (torch.abs(difference_P[:, 2]) < max_height_difference)
        & torch.all(torch.abs(bowl.data.root_vel_w.torch) < max_speed, dim=1)
    )
    ball_still = torch.all(torch.abs(env.scene["ball"].data.root_vel_w.torch) < max_speed, dim=1)
    return ball_in_bowl(env, **ball_in_bowl_params) & bowl_on_pad & touching_pad & ball_still
