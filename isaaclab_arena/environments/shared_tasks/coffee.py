# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Coffee station props and physics setup."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from isaaclab.envs import ManagerBasedRLEnv


COFFEE_OBJECT_SCALE = (1.2, 1.2, 1.2)
COFFEE_POD_GRASP_MIN_LIFT = 0.03
COFFEE_POD_MASS_KG = 0.050


def _normalize_coffee_object(root):
    """Merge the coffee pod's fixed links into one root rigid body."""
    from pxr import Gf, Usd, UsdPhysics

    prims = list(Usd.PrimRange(root))
    joints = [prim for prim in prims if prim.IsA(UsdPhysics.Joint)]
    for prim in joints:
        assert prim.IsA(UsdPhysics.FixedJoint), f"Cannot merge a movable coffee joint: {prim.GetPath()}"
        prim.SetActive(False)
    for prim in prims:
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if prim != root and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
        if prim.HasAPI(UsdPhysics.MassAPI):
            prim.RemoveAPI(UsdPhysics.MassAPI)
    UsdPhysics.RigidBodyAPI.Apply(root).CreateRigidBodyEnabledAttr(True)
    # Removing MassAPI does not remove authored attributes. Reset its automatic-computation
    # sentinels so reapplying it cannot restore a source link's stale inertia or center of mass.
    mass_api = UsdPhysics.MassAPI.Apply(root)
    mass_api.CreateMassAttr(COFFEE_POD_MASS_KG)
    mass_api.CreateDensityAttr(0.0)
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(0.0))
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(float("-inf")))
    mass_api.CreatePrincipalAxesAttr(Gf.Quatf(0.0))
    return root


def spawn_coffee_object(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Spawn the converted MJCF pod as a single rigid body without changing its source USD."""
    import isaaclab.sim as sim_utils

    prim = sim_utils.spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    stage = sim_utils.get_current_stage()
    for path in sim_utils.find_matching_prim_paths(prim_path):
        _normalize_coffee_object(stage.GetPrimAtPath(path))
        # Normalization moves physics ownership to the root, so reapply its settings there.
        if cfg.rigid_props is not None:
            sim_utils.modify_rigid_body_properties(path, cfg.rigid_props)
        if cfg.activate_contact_sensors:
            sim_utils.activate_contact_sensors(path)
    return prim


def validate_coffee_pod_mass_properties(env: ManagerBasedRLEnv, env_ids: torch.Tensor | None) -> None:
    """Check the initialized pod mass and report the simulator-computed inertia."""
    import torch
    import warp as wp

    pod = env.scene["coffee_pod"]
    masses = wp.to_torch(pod.data.body_mass)
    inertias = wp.to_torch(pod.data.body_inertia)
    assert torch.isfinite(masses).all() and torch.allclose(
        masses, torch.full_like(masses, COFFEE_POD_MASS_KG), rtol=1e-4, atol=1e-7
    ), f"Coffee pod mass must be {COFFEE_POD_MASS_KG} kg; simulator returned {masses}"
    assert torch.isfinite(inertias).all() and (inertias.abs().sum(dim=-1) > 0).all(), (
        f"Coffee pod must have finite, nonzero simulator-computed inertia; got {inertias}"
    )
    print(
        f"[INFO] Coffee pod physics ({env.num_envs} envs checked): "
        f"mass={masses[0].tolist()} kg; inertia={inertias[0].tolist()} kg*m^2 "
        "(env 0, simulator body_inertia layout)"
    )
