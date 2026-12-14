"""A virtual xArm5 that speaks the same commands the real grasp node sends.

``VirtualXArm.set_position`` and ``set_gripper_position`` mirror the ROS 2 services
``/xarm/set_position`` (xarm_msgs/MoveCartesian) and ``/xarm/set_gripper_position``
(xarm_msgs/GripperMove): same units, same return convention (0 = success).
Motion is planned as a straight Cartesian line (orientation slerped), solved with IK
every 10 ms, and tracked by stiff joint servos while MuJoCo simulates contacts.
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import mujoco
import numpy as np

from . import cell_config as C
from .kinematics import ARM_JOINTS, XArm5IK, mat_to_rpy, pose_to_target

FrameHook = Callable[[mujoco.MjModel, mujoco.MjData], None]

# Error codes returned by set_position (0 = success, like the xArm API)
RET_OK = 0
RET_IK_FAILED = 1


def _slerp(R0: np.ndarray, R1: np.ndarray, s: float) -> np.ndarray:
    q0, q1 = np.empty(4), np.empty(4)
    mujoco.mju_mat2Quat(q0, R0.flatten())
    mujoco.mju_mat2Quat(q1, R1.flatten())
    if np.dot(q0, q1) < 0:
        q1 = -q1
    dot = min(1.0, float(np.dot(q0, q1)))
    theta = math.acos(dot)
    if theta < 1e-6:
        q = q0
    else:
        q = (math.sin((1 - s) * theta) * q0 + math.sin(s * theta) * q1) / math.sin(theta)
    q /= np.linalg.norm(q)
    R = np.empty(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def _min_jerk(tau: float) -> float:
    tau = min(max(tau, 0.0), 1.0)
    return tau ** 3 * (10 - 15 * tau + 6 * tau ** 2)


class VirtualXArm:
    CONTROL_DT = 0.01        # IK / setpoint rate (s)
    MAX_ROT_SPEED = math.radians(120.0)   # rad/s for orientation-only changes
    JOINT_SPEED = 1.2        # rad/s for joint-space moves (motion_type=2)
    GRIPPER_FULL_STROKE_TIME = 0.6        # s for 0 <-> 850
    SETTLE_TIME = 0.12

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData,
                 frame_hook: Optional[FrameHook] = None, frame_rate: float = 30.0):
        self.model, self.data = model, data
        self.ik = XArm5IK(model)
        self.act = np.array([model.actuator(f"act{i}").id for i in range(1, 6)])
        self.grip_act = model.actuator("gripper").id
        self.qadr = np.array([model.joint(j).qposadr[0] for j in ARM_JOINTS])
        self.tcp_site = model.site("link_tcp").id
        self.frame_hook = frame_hook
        self.frame_period = 1.0 / frame_rate
        self._next_frame_t = 0.0
        self.q_cmd = data.qpos[self.qadr].copy()
        self.grip_cmd = float(data.ctrl[self.grip_act])
        self.log: list[str] = []

    # ------------------------------------------------------------------ helpers
    def reset_to(self, pose) -> None:
        """Teleport the arm to a pose (used once at start-up)."""
        r = self.ik.solve(pose, np.array([0.0, -0.3, -1.2, 1.5, 0.0]))
        self.data.qpos[self.qadr] = r.q
        self.data.qvel[:] = 0
        self.q_cmd = r.q.copy()
        self.data.ctrl[self.act] = r.q
        mujoco.mj_forward(self.model, self.data)

    def _step(self, n: int = 1) -> None:
        for _ in range(n):
            self.data.ctrl[self.act] = self.q_cmd
            self.data.ctrl[self.grip_act] = self.grip_cmd
            mujoco.mj_step(self.model, self.data)
            if self.frame_hook is not None and self.data.time >= self._next_frame_t:
                self.frame_hook(self.model, self.data)
                self._next_frame_t += self.frame_period

    def wait(self, seconds: float) -> None:
        self._step(max(1, int(round(seconds / self.model.opt.timestep))))

    def tcp_pose(self) -> list[float]:
        """Measured TCP pose [mm, rad] (like /xarm/robot_states)."""
        p = self.data.site_xpos[self.tcp_site] * 1000
        R = self.data.site_xmat[self.tcp_site].reshape(3, 3)
        return [*p.tolist(), *mat_to_rpy(R)]

    # ------------------------------------------------------------------ motion
    def _plan_linear(self, pose, speed: float, acc: float) -> Optional[list[np.ndarray]]:
        p0, R0 = self.ik.fk(self.q_cmd)
        p1, R1 = pose_to_target(pose)
        L = float(np.linalg.norm(p1 - p0) * 1000.0)  # mm
        R_rel = R1 @ R0.T
        ang = math.acos(max(-1.0, min(1.0, (np.trace(R_rel) - 1) / 2)))
        T = max(1.875 * L / max(speed, 1e-3), math.sqrt(5.77 * L / max(acc, 1e-3)),
                1.875 * ang / self.MAX_ROT_SPEED, 0.05)
        n = max(2, int(math.ceil(T / self.CONTROL_DT)))
        q = self.q_cmd.copy()
        traj = []
        for k in range(1, n + 1):
            s = _min_jerk(k / n)
            p = p0 + s * (p1 - p0)
            R = _slerp(R0, R1, s)
            wp = [*(p * 1000).tolist(), *mat_to_rpy(R)]
            res = self.ik.solve(wp, q, iters=60 if k < n else 300)
            if res.pos_err_mm > (2.0 if k < n else 0.8):
                return None
            q = res.q
            traj.append(q.copy())
        return traj

    def _plan_joint(self, pose) -> Optional[list[np.ndarray]]:
        res = self.ik.solve(pose, self.q_cmd, iters=400)
        if not res.success:
            return None
        dq = res.q - self.q_cmd
        T = max(1.875 * float(np.max(np.abs(dq))) / self.JOINT_SPEED, 0.2)
        n = max(2, int(math.ceil(T / self.CONTROL_DT)))
        return [self.q_cmd + _min_jerk(k / n) * dq for k in range(1, n + 1)]

    def _execute(self, traj: list[np.ndarray]) -> None:
        steps_per_tick = max(1, int(round(self.CONTROL_DT / self.model.opt.timestep)))
        q_prev = self.q_cmd.copy()
        for q_next in traj:
            for i in range(1, steps_per_tick + 1):
                self.q_cmd = q_prev + (q_next - q_prev) * (i / steps_per_tick)
                self._step()
            q_prev = q_next
        self.q_cmd = traj[-1].copy()
        self.wait(self.SETTLE_TIME)

    def set_position(self, pose, speed: float = 100.0, acc: float = 2000.0, motion_type: int = 0) -> int:
        """Same arguments as xarm_msgs/srv/MoveCartesian (pose in mm / rad).

        motion_type follows the xArm SDK: 0 = linear, 1 = linear with joint-space
        fallback when the line is not reachable, 2 = joint-space motion.
        """
        pose = [float(v) for v in pose]
        traj = None
        if motion_type in (0, 1):
            traj = self._plan_linear(pose, speed, acc)
        if traj is None and motion_type in (1, 2):
            traj = self._plan_joint(pose)
        if traj is None:
            self.log.append(f"set_position IK failed: {np.round(pose[:3], 1)}")
            return RET_IK_FAILED
        self._execute(traj)
        return RET_OK

    # ------------------------------------------------------------------ gripper
    @staticmethod
    def gripper_units_to_ctrl(pos: float) -> float:
        """xArm gripper position (0 closed ... 850 open) -> Menagerie actuator (0 open ... 255 closed)."""
        pos = min(max(pos, 0.0), C.GRIPPER_OPEN)
        return 255.0 * (C.GRIPPER_OPEN - pos) / C.GRIPPER_OPEN

    def set_gripper_position(self, pos: float, wait: bool = True) -> int:
        target = self.gripper_units_to_ctrl(pos)
        start = self.grip_cmd
        T = self.GRIPPER_FULL_STROKE_TIME * abs(target - start) / 255.0
        n = max(1, int(round(T / self.model.opt.timestep)))
        for k in range(1, n + 1):
            self.grip_cmd = start + (target - start) * k / n
            self._step()
        self.grip_cmd = target
        if wait:
            self.wait(0.35)
        return RET_OK

    def set_collision_sensitivity(self, level: int) -> int:  # accepted, no-op in sim
        return RET_OK
