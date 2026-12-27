# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Compute a fixed-base Sharpa reset configuration without stepping physics."""

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from isaaclab_arena.utils.usd.articulation import articulation_joint_prims, compute_posed_prim_world_deltas


class SharpaPalmKinematics:
    """Evaluate the right palm pose for an arm spawned at a fixed environment-local mount."""

    def __init__(self, usd_path: str, arm_joint_names: tuple[str, ...], t_E_R, q_E_R):
        self._stage = Usd.Stage.Open(usd_path)
        root = self._stage.GetDefaultPrim()
        palm = root.GetChild("right_hand_C_MC")
        assert palm, f"Missing right_hand_C_MC under the default prim in {usd_path}."
        self._root_path = str(root.GetPath())
        self._palm_path = str(palm.GetPath())
        self._arm_joint_names = arm_joint_names
        self._meters_per_unit = UsdGeom.GetStageMetersPerUnit(self._stage)
        xforms = UsdGeom.XformCache()
        # USD matrices act on row vectors; keep double precision for IK finite differences.
        self._usd_palm_world = np.asarray(xforms.GetLocalToWorldTransform(palm))
        self._usd_world_to_root = np.asarray(xforms.GetLocalToWorldTransform(root).GetInverse())
        self._T_E_R = np.eye(4)
        self._T_E_R[:3, :3] = Rotation.from_quat(q_E_R).as_matrix()
        self._T_E_R[:3, 3] = t_E_R

        joint_prims = articulation_joint_prims(root)
        limits_deg = []
        for name in arm_joint_names:
            assert name in joint_prims, f"Missing arm joint {name} in {usd_path}."
            revolute = UsdPhysics.RevoluteJoint(joint_prims[name])
            assert revolute, f"Expected a revolute arm joint for {name} in {usd_path}."
            limits_deg.append((revolute.GetLowerLimitAttr().Get(), revolute.GetUpperLimitAttr().Get()))
        self._limits_rad = np.deg2rad(limits_deg)

    def palm_pose(self, joint_pos) -> np.ndarray:
        """Return T_E_P, the palm link pose in the local environment frame E."""
        positions = dict(zip(self._arm_joint_names, joint_pos, strict=True))
        deltas = compute_posed_prim_world_deltas(self._stage, self._root_path, positions)
        T_R_P = (self._usd_palm_world @ deltas[self._palm_path] @ self._usd_world_to_root).T.copy()
        T_R_P[:3, 3] *= self._meters_per_unit
        return self._T_E_R @ T_R_P

    def solve_home(self, T_E_P: np.ndarray, seed_joint_pos) -> np.ndarray:
        """Find bounded home joints for the requested environment-local palm pose."""
        def pose_error(joint_pos):
            T_E_P_actual = self.palm_pose(joint_pos)
            t_error_E = T_E_P_actual[:3, 3] - T_E_P[:3, 3]
            rot_error_E = Rotation.from_matrix(T_E_P_actual[:3, :3] @ T_E_P[:3, :3].T).as_rotvec()
            return np.concatenate((t_error_E, rot_error_E))

        lo, hi = self._limits_rad.T
        result = least_squares(pose_error, np.clip(seed_joint_pos, lo, hi), bounds=(lo, hi), max_nfev=200)
        pos_error = np.linalg.norm(result.fun[:3])
        rot_error = np.linalg.norm(result.fun[3:])
        if not result.success or pos_error > 1e-4 or rot_error > 1e-3:
            raise ValueError(
                f"Cannot match the shared Sharpa home pose (position error {pos_error:.4g} m, "
                f"rotation error {rot_error:.4g} rad). Check the arm mount and home IK seed."
            )
        return result.x
