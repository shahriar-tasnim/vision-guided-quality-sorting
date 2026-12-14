#!/usr/bin/env python3
"""Live digital-twin mirror for the real xArm5 cell (ROS 2 Humble).

Run next to the real system (same ROS_DOMAIN_ID):

    source /opt/ros/humble/setup.bash && source ~/xarm_ros2_ws/install/setup.bash
    python3 digital_twin/ros2_mirror.py                 # MuJoCo viewer follows the real arm
    python3 digital_twin/ros2_mirror.py --publish-camera  # also publish the twin's wrist RGB-D

Subscribes
  /xarm/joint_states            sensor_msgs/JointState   joint1..joint5 (+ drive_joint)
  /xarm/robot_states            xarm_msgs/RobotMsg       controller TCP pose (for the FK check)
  /transformed_detected_objects std_msgs/String (JSON)   parts as seen by perception
Publishes (with --publish-camera)
  /twin/camera/color/image_raw, /twin/camera/aligned_depth_to_color/image_raw,
  /twin/camera/color/camera_info   -- compare side by side with the real D435i in rqt/RViz.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import rclpy  # noqa: E402
from rclpy.node import Node  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image, JointState  # noqa: E402
from std_msgs.msg import String  # noqa: E402

from xarm5_twin.kinematics import ARM_JOINTS  # noqa: E402
from xarm5_twin.mirror import TwinMirror  # noqa: E402

try:
    from xarm_msgs.msg import RobotMsg  # noqa: E402
except ImportError:  # the mirror still works without xarm_msgs (no FK check)
    RobotMsg = None


class TwinMirrorNode(Node):
    def __init__(self, twin: TwinMirror, publish_camera: bool, camera_hz: float):
        super().__init__("xarm5_digital_twin")
        self.twin = twin
        self.real_pose = None
        self.last_report = time.time()
        self.create_subscription(JointState, "/xarm/joint_states", self.on_joints, 10)
        self.create_subscription(String, "/transformed_detected_objects", self.on_detections, 10)
        if RobotMsg is not None:
            self.create_subscription(RobotMsg, "/xarm/robot_states", self.on_robot_state, 10)

        self.camera = None
        if publish_camera:
            os.environ.setdefault("MUJOCO_GL", "egl")
            from xarm5_twin.perception import SimWristCamera
            self.camera = SimWristCamera(twin.model, 640, 360)
            self.pub_rgb = self.create_publisher(Image, "/twin/camera/color/image_raw", 5)
            self.pub_depth = self.create_publisher(Image, "/twin/camera/aligned_depth_to_color/image_raw", 5)
            self.pub_info = self.create_publisher(CameraInfo, "/twin/camera/color/camera_info", 5)
            self.create_timer(1.0 / camera_hz, self.publish_camera)
        self.get_logger().info("Digital twin mirror running")

    def on_joints(self, msg: JointState) -> None:
        pos = dict(zip(msg.name, msg.position))
        if all(j in pos for j in ARM_JOINTS):
            self.twin.set_arm([pos[j] for j in ARM_JOINTS])
        if "drive_joint" in pos:
            self.twin.set_gripper(pos["drive_joint"])

    def on_detections(self, msg: String) -> None:
        self.twin.set_detections(msg.data)

    def on_robot_state(self, msg) -> None:
        if len(msg.pose) >= 6:
            self.real_pose = list(msg.pose[:6])  # mm, rad
        if self.real_pose and time.time() - self.last_report > 5.0:
            dp, dyaw = self.twin.pose_error(self.twin.tcp_pose(), self.real_pose)
            self.get_logger().info(f"FK check: twin vs controller TCP = {dp:.1f} mm, yaw {dyaw:.1f} deg")
            self.last_report = time.time()

    def publish_camera(self) -> None:
        rgb, depth, _ = self.camera.capture(self.twin.data)
        stamp = self.get_clock().now().to_msg()
        img = Image(height=rgb.shape[0], width=rgb.shape[1], encoding="rgb8", step=rgb.shape[1] * 3,
                    data=rgb.tobytes())
        img.header.stamp, img.header.frame_id = stamp, "camera_color_optical_frame"
        d16 = np.clip(depth * 1000.0, 0, 65535).astype(np.uint16)  # 16UC1 millimetres, like realsense2_camera
        dimg = Image(height=d16.shape[0], width=d16.shape[1], encoding="16UC1", step=d16.shape[1] * 2,
                     data=d16.tobytes())
        dimg.header = img.header
        info = CameraInfo(height=rgb.shape[0], width=rgb.shape[1], distortion_model="plumb_bob")
        info.header = img.header
        info.k = self.camera.K.flatten().tolist()
        info.p = [self.camera.fx, 0.0, self.camera.cx, 0.0, 0.0, self.camera.fy, self.camera.cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.d = [0.0] * 5
        self.pub_rgb.publish(img)
        self.pub_depth.publish(dimg)
        self.pub_info.publish(info)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--publish-camera", action="store_true", help="publish the twin's wrist RGB-D under /twin")
    ap.add_argument("--camera-hz", type=float, default=5.0)
    ap.add_argument("--headless", action="store_true", help="no viewer (e.g. only publish the camera)")
    args = ap.parse_args()

    rclpy.init()
    twin = TwinMirror()
    node = TwinMirrorNode(twin, args.publish_camera, args.camera_hz)
    try:
        if args.headless:
            rclpy.spin(node)
        else:
            import mujoco.viewer
            with mujoco.viewer.launch_passive(twin.model, twin.data) as viewer:
                while viewer.is_running() and rclpy.ok():
                    rclpy.spin_once(node, timeout_sec=0.02)
                    with viewer.lock():
                        twin.draw_detections(viewer.user_scn)
                    viewer.sync()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
