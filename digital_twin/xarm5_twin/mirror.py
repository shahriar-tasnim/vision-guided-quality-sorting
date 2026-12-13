"""ROS-independent core of the live mirror: real joint angles in, twin state out."""

from __future__ import annotations

import json

import mujoco
import numpy as np

from .kinematics import ARM_JOINTS, mat_to_rpy
from .scene import build_cell

GRIPPER_JOINTS = ("left_driver_joint", "right_driver_joint", "left_finger_joint",
                  "right_finger_joint", "left_inner_knuckle_joint", "right_inner_knuckle_joint")


class TwinMirror:
    """Kinematic shadow of the real cell.

    * ``set_arm`` / ``set_gripper`` copy the measured joint state into the model.
    * ``set_detections`` stores the latest /transformed_detected_objects message so a
      viewer can draw where perception thinks each part is.
    * ``tcp_pose`` gives the twin's forward kinematics, to compare against the pose the
      controller reports (a quick check that the model matches the real arm).
    """

    def __init__(self, show_roi: bool = True):
        self.model = build_cell([], show_roi=show_roi)
        self.data = mujoco.MjData(self.model)
        self.arm_qadr = np.array([self.model.joint(j).qposadr[0] for j in ARM_JOINTS])
        self.grip_qadr = np.array([self.model.joint(j).qposadr[0] for j in GRIPPER_JOINTS])
        self.tcp_site = self.model.site("link_tcp").id
        self.detections: dict = {}
        mujoco.mj_forward(self.model, self.data)

    def set_arm(self, q) -> None:
        self.data.qpos[self.arm_qadr] = np.asarray(q, dtype=float)[:5]
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)

    def set_gripper(self, drive_joint_rad: float) -> None:
        """``drive_joint`` from /xarm/joint_states (0 = open ... 0.85 = closed)."""
        self.data.qpos[self.grip_qadr] = float(np.clip(drive_joint_rad, 0.0, 0.85))
        mujoco.mj_kinematics(self.model, self.data)

    def set_detections(self, msg_json: str) -> None:
        try:
            self.detections = json.loads(msg_json)
        except json.JSONDecodeError:
            pass

    def tcp_pose(self) -> list[float]:
        p = self.data.site_xpos[self.tcp_site] * 1000.0
        R = self.data.site_xmat[self.tcp_site].reshape(3, 3)
        return [*p.tolist(), *mat_to_rpy(R)]

    @staticmethod
    def pose_error(twin_pose, real_pose) -> tuple[float, float]:
        """(position error mm, yaw error deg) between two xArm poses."""
        dp = float(np.linalg.norm(np.subtract(twin_pose[:3], real_pose[:3])))
        dyaw = (np.degrees(twin_pose[5] - real_pose[5]) + 180.0) % 360.0 - 180.0
        return dp, abs(float(dyaw))

    def draw_detections(self, scn: mujoco.MjvScene) -> None:
        """Add a translucent marker per detected object to a viewer's user scene."""
        scn.ngeom = 0
        for obj in self.detections.values():
            if scn.ngeom >= scn.maxgeom:
                break
            rgba = np.array([0.9, 0.15, 0.1, 0.45] if obj.get("IsAnomaly") else [0.1, 0.85, 0.2, 0.45])
            pos = np.array([obj["X"], obj["Y"], obj["Z"]], dtype=float)
            yaw = np.radians(obj.get("Yaw", 0.0))
            mat = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_BOX,
                                np.array([0.035, 0.035, 0.035]), pos, mat.flatten(), rgba.astype(np.float32))
            scn.ngeom += 1
