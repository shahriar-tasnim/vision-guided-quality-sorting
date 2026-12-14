"""xArm pose conventions and a damped-least-squares IK for the 5-DOF arm."""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

ARM_JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5")


def rpy_to_mat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """xArm / URDF convention: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def mat_to_rpy(R: np.ndarray) -> tuple[float, float, float]:
    pitch = math.asin(-max(-1.0, min(1.0, R[2, 0])))
    if abs(math.cos(pitch)) > 1e-6:
        roll = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:  # gimbal lock
        roll = 0.0
        yaw = math.atan2(-R[0, 1], R[1, 1])
    return roll, pitch, yaw


def pose_to_target(pose) -> tuple[np.ndarray, np.ndarray]:
    """[x, y, z (mm), roll, pitch, yaw (rad)] -> (position [m], rotation matrix)."""
    pos = np.asarray(pose[:3], dtype=float) / 1000.0
    return pos, rpy_to_mat(*pose[3:6])


def rotation_error(R_target: np.ndarray, R_current: np.ndarray) -> np.ndarray:
    """Axis-angle vector (world frame) that rotates R_current onto R_target."""
    R_err = R_target @ R_current.T
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, R_err.flatten())
    if q[0] < 0:
        q = -q
    angle = 2.0 * math.atan2(np.linalg.norm(q[1:]), q[0])
    if angle < 1e-9:
        return np.zeros(3)
    axis = q[1:] / np.linalg.norm(q[1:])
    return axis * angle


@dataclass
class IKResult:
    q: np.ndarray
    pos_err_mm: float
    rot_err_deg: float
    success: bool


class XArm5IK:
    """Weighted DLS IK on the ``link_tcp`` site.

    The xArm5 has 5 joints, so a full 6-D pose is not always reachable. Position is
    weighted far above orientation: for top-down grasps (roll = 180 deg) the remaining
    orientation error is ~0; for tilted poses such as INSPECTION_POSITION the solver
    returns the closest reachable orientation, like the real controller's IK.
    """

    def __init__(self, model: mujoco.MjModel, site: str = "link_tcp"):
        self.model = model
        self.data = mujoco.MjData(model)
        self.site_id = model.site(site).id
        self.qadr = np.array([model.joint(j).qposadr[0] for j in ARM_JOINTS])
        self.dadr = np.array([model.joint(j).dofadr[0] for j in ARM_JOINTS])
        self.lo = np.array([model.joint(j).range[0] for j in ARM_JOINTS])
        self.hi = np.array([model.joint(j).range[1] for j in ARM_JOINTS])
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        return (self.data.site_xpos[self.site_id].copy(),
                self.data.site_xmat[self.site_id].reshape(3, 3).copy())

    def solve(self, pose, q_init: np.ndarray, iters: int = 200, w_rot: float = 0.25,
              damping: float = 1e-3, pos_tol_mm: float = 0.5, rot_tol_deg: float = 2.0) -> IKResult:
        p_t, R_t = pose_to_target(pose)
        q = np.clip(np.array(q_init, dtype=float), self.lo, self.hi)
        W = np.diag([1.0, 1.0, 1.0, w_rot, w_rot, w_rot])
        for _ in range(iters):
            p, R = self.fk(q)
            e = np.concatenate([p_t - p, rotation_error(R_t, R)])
            if np.linalg.norm(e[:3]) * 1000 < pos_tol_mm * 0.2 and np.degrees(np.linalg.norm(e[3:])) < 0.05:
                break
            mujoco.mj_comPos(self.model, self.data)
            mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, self.site_id)
            J = np.vstack([self._jacp[:, self.dadr], self._jacr[:, self.dadr]])
            Jw, ew = W @ J, W @ e
            dq = Jw.T @ np.linalg.solve(Jw @ Jw.T + damping * np.eye(6), ew)
            step = np.linalg.norm(dq)
            if step > 0.2:
                dq *= 0.2 / step
            q = np.clip(q + dq, self.lo, self.hi)
            if step < 1e-7:
                break
        p, R = self.fk(q)
        pos_err = float(np.linalg.norm(p_t - p) * 1000)
        rot_err = float(np.degrees(np.linalg.norm(rotation_error(R_t, R))))
        return IKResult(q, pos_err, rot_err, pos_err < pos_tol_mm)

    def tcp_pose(self, q: np.ndarray) -> list[float]:
        p, R = self.fk(q)
        return [*(p * 1000).tolist(), *mat_to_rpy(R)]
