# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Drawer cabinet and mug props and physics setup."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from isaaclab.envs import ManagerBasedRLEnv


MUG_SCALE = (0.1, 0.1, 0.1)
DRAWER_SCALE = (0.6, 0.6, 0.6)
DRAWER_HANDLE_EXTENSION = 0.02  # Additional handle clearance after scaling [m].
DRAWER_TRAVEL_MARGIN = 0.03  # Keep this much of the drawer inside at full opening [m].
DRAWER_JOINT_NAME = "goal_slidey"
DRAWER_BODY_NAME = "drawer_link_joint_frame_0"
DRAWER_BODY_REL_PATH = f"Geometry/body_0/object/base/{DRAWER_BODY_NAME}"


def spawn_drawer_mug(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Preserve explicit mug colliders, with mesh collision fallback for legacy assets."""
    import isaaclab.sim as sim_utils
    from pxr import Usd, UsdGeom, UsdPhysics

    mug_prim = sim_utils.spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    stage = sim_utils.get_current_stage()
    for mug_path in sim_utils.find_matching_prim_paths(prim_path):
        root = stage.GetPrimAtPath(mug_path)
        # The hollow asset separates visual geometry from explicitly authored convex colliders.
        # Adding collision to its visual mesh would fill the cavity and handle hole again.
        if not root.GetChild("Colliders").IsValid():
            for child in Usd.PrimRange(root):
                if child.IsA(UsdGeom.Mesh):
                    UsdPhysics.CollisionAPI.Apply(child).CreateCollisionEnabledAttr(True)
                    mesh_collision = UsdPhysics.MeshCollisionAPI.Apply(child)
                    if not mesh_collision.GetApproximationAttr().HasAuthoredValueOpinion():
                        mesh_collision.CreateApproximationAttr("convexDecomposition")
        # Legacy colliders may be added after spawn_from_usd applies its material.
        if cfg.physics_material is not None:
            material_path = cfg.physics_material_path
            if not material_path.startswith("/"):
                material_path = f"{mug_path}/{material_path}"
            sim_utils.bind_physics_material(mug_path, material_path)
    return mug_prim


def _drawer_max_travel(body_prim) -> tuple[float, float]:
    """Return the maximum opening in drawer-local units and in scaled simulation meters."""
    from pxr import Gf, Usd, UsdGeom

    bottom_prim = body_prim.GetChild("drawer_bottom_collision")
    assert bottom_prim.IsValid(), f"Expected drawer floor geometry below {body_prim.GetPath()}"
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), includedPurposes=[UsdGeom.Tokens.guide])
    bounds = bbox_cache.ComputeRelativeBound(bottom_prim, body_prim).ComputeAlignedRange()
    T_W_D = UsdGeom.XformCache().GetLocalToWorldTransform(body_prim)
    scale_y = T_W_D.TransformDir(Gf.Vec3d(0, 1, 0)).GetLength()
    travel_m = bounds.GetSize()[1] * scale_y - DRAWER_TRAVEL_MARGIN
    assert math.isfinite(travel_m) and travel_m > 0, "Scaled drawer length must exceed the travel margin"
    return travel_m / scale_y, travel_m


def spawn_drawer_cabinet(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Spawn the cabinet with drawer-length travel limits and extended handle supports."""
    import isaaclab.sim as sim_utils
    from pxr import UsdGeom, UsdPhysics

    drawer_prim = sim_utils.spawn_from_usd(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    stage = sim_utils.get_current_stage()
    # The supports run along local -Y; convert the desired world-space extension to asset units.
    extension = DRAWER_HANDLE_EXTENSION / cfg.scale[1]
    for drawer_path in sim_utils.find_matching_prim_paths(prim_path):
        body_path = f"{drawer_path}/{DRAWER_BODY_REL_PATH}"
        body_prim = stage.GetPrimAtPath(body_path)
        joint = UsdPhysics.PrismaticJoint(stage.GetPrimAtPath(f"{drawer_path}/Physics/{DRAWER_JOINT_NAME}"))
        assert joint, f"Expected prismatic drawer joint below {drawer_path}/Physics"
        travel_local, _ = _drawer_max_travel(body_prim)
        joint.CreateLowerLimitAttr(-travel_local)
        joint.CreateUpperLimitAttr(0.0)
        for purpose in ("visual", "collision"):
            for geom_id in (12, 13, 14):
                handle_path = f"{body_path}/geom_{geom_id}_{purpose}"
                handle_prim = stage.GetPrimAtPath(handle_path)
                assert handle_prim.IsValid() and handle_prim.IsA(UsdGeom.Cylinder), (
                    f"Expected a cylindrical drawer handle at {handle_path}"
                )
                cylinder = UsdGeom.Cylinder(handle_prim)
                translate_attr = handle_prim.GetAttribute("xformOp:translate")
                x, y, z = translate_attr.Get()
                if geom_id == 13:
                    # Move the grip without changing its width or thickness.
                    translate_attr.Set((x, y - extension, z))
                else:
                    # Lengthen each support outward while keeping its cabinet-side endpoint fixed.
                    height = cylinder.GetHeightAttr().Get() + extension
                    radius = cylinder.GetRadiusAttr().Get()
                    cylinder.GetHeightAttr().Set(height)
                    cylinder.GetExtentAttr().Set(
                        [(-radius, -radius, -height / 2), (radius, radius, height / 2)]
                    )
                    translate_attr.Set((x, y - extension / 2, z))
    return drawer_prim


def set_drawer_travel_limits(env: ManagerBasedRLEnv, env_ids: torch.Tensor | None) -> None:
    """Set the simulated slide range while retaining the full-opening margin."""
    import torch

    import isaaclab.sim as sim_utils

    drawer = env.scene["drawer"]
    body_prim = sim_utils.find_first_matching_prim(f"{drawer.cfg.prim_path}/{DRAWER_BODY_REL_PATH}")
    assert body_prim is not None, "Expected a moving drawer body in the spawned cabinet"
    _, travel_m = _drawer_max_travel(body_prim)
    num_envs = env.num_envs if env_ids is None else len(env_ids)
    limits = torch.tensor([-travel_m, 0.0], dtype=torch.float32, device=env.device).repeat(num_envs, 1, 1)
    # Set the initialized physics joint in simulation units, independent of how USD scaling is imported.
    drawer.write_joint_position_limit_to_sim_index(
        limits=limits, joint_ids=[drawer.joint_names.index(DRAWER_JOINT_NAME)], env_ids=env_ids
    )
