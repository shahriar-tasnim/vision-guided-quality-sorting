#!/usr/bin/env python3
"""
Transform node: averages FoundationPose detections and expresses them in the robot base frame.

Pipeline position
    FoundationPose (perception/) -> **this node** -> fp_grasp_xarm_api

Subscribes
    /pose_estimation/detected_objects  vision_msgs/Detection3DArray  poses in camera_color_optical_frame
    /anomaly_detection/result          std_msgs/String               GOOD/DEFECT decision + quality score
    /robot/ready_for_detection         std_msgs/Bool
    /xarm/robot_states                 xarm_msgs/RobotMsg
Publishes
    /transformed_detected_objects      std_msgs/String  JSON {"Object_1": {Name, X, Y, Z [m],
                                       Roll, Pitch, Yaw [deg], Grasp, IsAnomaly, AnomalyScore}, ...}

Behaviour
    * Collects N_SAMPLES detections per object (publishes with MIN_SAMPLES after a 3 s timeout).
    * Median position and quality score; quaternions averaged with the Markley eigenvector
      method (not a naive mean).
    * Transforms to link_base through TF (hand-eye calibration from easy_handeye2).
    * Uses only anomaly decisions received after the observation window opened, with a short
      (observation_delay_sec) settle delay, to avoid a race with the perception node's
      25-frame decision.
    * Checks grasp feasibility from roll/pitch and remaps yaw for parts lying on their side.
"""

import rclpy
import math
import json
import tf2_ros
import numpy as np

from rclpy.node import Node
from rclpy.time import Time
from rclpy.duration import Duration
from geometry_msgs.msg import PoseStamped, TransformStamped
from vision_msgs.msg import Detection3DArray
from xarm_msgs.msg import RobotMsg
from collections import defaultdict
from std_msgs.msg import String, Bool
from typing import List, Dict, Optional

# CRITICAL: Register PoseStamped type with tf2
import tf2_geometry_msgs  # noqa: F401

try:
    from tf_transformations import euler_from_quaternion
except ImportError:
    def euler_from_quaternion(q):
        x, y, z, w = q
        sinr_cosp = 2 * (w * x + y * z)
        cosr_cosp = 1 - 2 * (x * x + y * y)
        roll = np.arctan2(sinr_cosp, cosr_cosp)
        sinp = 2 * (w * y - z * x)
        pitch = np.arcsin(np.clip(sinp, -1, 1))
        siny_cosp = 2 * (w * z + x * y)
        cosy_cosp = 1 - 2 * (y * y + z * z)
        yaw = np.arctan2(siny_cosp, cosy_cosp)
        return roll, pitch, yaw


TARGET_FRAME = 'link_base'
CAMERA_FRAME = 'camera_color_optical_frame'
N_SAMPLES = 25

# Minimum required samples before publishing (allows some dropped frames)
MIN_SAMPLES = 10


class DetObjectsToBase(Node):
    def __init__(self):
        super().__init__('detObjects_to_base_rpy')

        self.prev_seq_n_det_objs = 0
        self.number_of_detected_objects = 0
        
        # Store raw samples for proper averaging
        self.sample_data: Dict[str, dict] = defaultdict(lambda: {
            'positions': [],
            'quaternions': [],
            'scores': [],
            'name': None,
            'class_id': None,
        })
        
        self.transformed_detected_objects_to_base = defaultdict(dict)
        
        self.new_det_objects_pose_received = False
        self.are_new_det_objects_transformed_to_base = False
        self.det_objects_pose_available = False
        
        self.is_robot_in_motion = False
        self.last_robot_motion_time = None
        self.time_out_duration_sec = 5.0

        # ============ CYCLE COUNTER ============
        self.cycle_count = 0
        self.stats = {'good': 0, 'defect': 0, 'total': 0}

        # ============ OBSERVATION DELAY ============
        # Wait for perception node to properly observe before collecting samples
        # FIXED: Reduced from 2.5s to 0.3s to avoid race condition where FoundationPose
        # stops publishing before we finish collecting samples
        self.observation_delay_sec = 0.6  # Short delay for frame stabilization
        self.observation_start_time = None
        self.waiting_for_observation = False
        
        # ============ SAMPLE COLLECTION TIMEOUT ============
        # If we don't get enough samples in this time, publish with what we have
        self.sample_collection_timeout_sec = 3.0
        self.sample_collection_start_time = None

        # ============ ANOMALY DECISION FROM PERCEPTION ============
        # Store the latest anomaly decision from perception node
        self.latest_anomaly_decision: Optional[dict] = None
        self.anomaly_decision_timestamp = None  # Track WHEN decision was received

        # TF2
        self.tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)

        # Subscriptions
        self.create_subscription(Detection3DArray, '/pose_estimation/detected_objects', self.detected_objects_callback, 10)
        self.create_subscription(RobotMsg, '/xarm/robot_states', self.robot_status_callback, 10)
        self.create_subscription(Bool, '/robot/ready_for_detection', self.robot_ready_callback, 10)
        # Subscribe to anomaly result from perception node
        self.create_subscription(String, '/anomaly_detection/result', self.anomaly_result_callback, 10)

        # Publisher
        self.pub = self.create_publisher(String, '/transformed_detected_objects', 10)

        # Timer
        self.broadcast_timer = self.create_timer(0.1, self.broadcast_transforms)

        self.get_logger().info("=" * 60)
        self.get_logger().info("TRANSFORM NODE - TIMING FIX VERSION")
        self.get_logger().info(f"N_SAMPLES={N_SAMPLES}, MIN_SAMPLES={MIN_SAMPLES}")
        self.get_logger().info(f"Observation delay: {self.observation_delay_sec}s (reduced from 2.5s)")
        self.get_logger().info(f"Sample timeout: {self.sample_collection_timeout_sec}s")
        self.get_logger().info("Anomaly decision: Received from perception node via /anomaly_detection/result")
        self.get_logger().info("=" * 60)

    def robot_ready_callback(self, msg: Bool):
        if msg.data:
            self.get_logger().info("Robot ready - accepting detections")
            self._reset_detection_state()

    def anomaly_result_callback(self, msg: String):
        """Receive anomaly decision from perception node."""
        try:
            data = json.loads(msg.data)
            self.latest_anomaly_decision = data
            self.anomaly_decision_timestamp = self.get_clock().now()  # Track when received
            is_anomaly = data.get('is_anomaly', False)
            quality = data.get('quality', 0.0)
            class_name = data.get('class_name', 'unknown')
            status = "DEFECT" if is_anomaly else "GOOD"
            self.get_logger().info(f">>> Perception decision: {class_name} = {status} (Q={quality:.3f})")
        except json.JSONDecodeError as e:
            self.get_logger().error(f"Failed to parse anomaly result: {e}")

    def robot_status_callback(self, msg: RobotMsg):
        if msg.state == 3:
            if not self.is_robot_in_motion:
                self.is_robot_in_motion = True
                self._reset_detection_state()
                self.last_robot_motion_time = self.get_clock().now()
        else:
            if self.is_robot_in_motion:
                self.last_robot_motion_time = self.get_clock().now()
            self.is_robot_in_motion = False

    def _reset_detection_state(self):
        self.number_of_detected_objects = 0
        self.new_det_objects_pose_received = False
        self.det_objects_pose_available = False
        self.are_new_det_objects_transformed_to_base = False
        self.prev_seq_n_det_objs = 0
        self.waiting_for_observation = False
        self.observation_start_time = None
        self.sample_collection_start_time = None  # Reset sample timeout
        self.sample_data = defaultdict(lambda: {
            'positions': [],
            'quaternions': [],
            'scores': [],
            'name': None,
            'class_id': None,
        })
        self.transformed_detected_objects_to_base = defaultdict(dict)
        self.latest_anomaly_decision = None  # Reset anomaly decision
        self.anomaly_decision_timestamp = None

    def detected_objects_callback(self, msg: Detection3DArray):
        if self.is_robot_in_motion:
            return

        if self.last_robot_motion_time is not None:
            elapsed = (self.get_clock().now() - self.last_robot_motion_time).nanoseconds / 1e9
            if elapsed < self.time_out_duration_sec:
                return

        num_detected = len(msg.detections)

        if num_detected == 0:
            if self.number_of_detected_objects > 0:
                self.get_logger().info("No objects detected")
            self._reset_detection_state()
            return

        # New detection set - START OBSERVATION DELAY
        if num_detected != self.prev_seq_n_det_objs:
            self.get_logger().info(f"New object(s) detected - waiting {self.observation_delay_sec}s for perception...")
            self.prev_seq_n_det_objs = num_detected
            self.number_of_detected_objects = num_detected
            self.new_det_objects_pose_received = False  # Don't start collecting yet!
            self.det_objects_pose_available = False
            self.are_new_det_objects_transformed_to_base = False
            
            # CRITICAL: Reset anomaly decision to ensure we get a FRESH one
            self.latest_anomaly_decision = None
            self.anomaly_decision_timestamp = None
            
            # Start observation delay
            self.observation_start_time = self.get_clock().now()
            self.waiting_for_observation = True

            # Reset sample storage
            self.sample_data = defaultdict(lambda: {
                'positions': [],
                'quaternions': [],
                'scores': [],
                'name': None,
                'class_id': None,
            })

            self.transformed_detected_objects_to_base = {
                f"Object_{i}": {
                    "Name": None,
                    "X": 0.0, "Y": 0.0, "Z": 0.0,
                    "dX": 0.0, "dY": 0.0, "dZ": 0.0, "dW": 1.0,
                    "Roll": 0.0, "Pitch": 0.0, "Yaw": 0.0,
                    "Grasp": False,
                    "IsAnomaly": False,
                    "AnomalyScore": 1.0,
                }
                for i in range(1, num_detected + 1)
            }
            return  # Don't process further until delay expires
        
        # Check if still in observation delay
        if self.waiting_for_observation:
            elapsed = (self.get_clock().now() - self.observation_start_time).nanoseconds / 1e9
            # FIXED: Also skip delay if we already have perception decision
            decision_received = (self.latest_anomaly_decision is not None and
                               self.anomaly_decision_timestamp is not None and
                               self.anomaly_decision_timestamp > self.observation_start_time)
            
            if elapsed < self.observation_delay_sec and not decision_received:
                return  # Still waiting for perception to observe
            else:
                # Delay complete - start collecting samples
                self.waiting_for_observation = False
                self.new_det_objects_pose_received = True
                self.sample_collection_start_time = self.get_clock().now()  # Start timeout
                self.get_logger().info(f"Observation complete - collecting samples for {num_detected} object(s)")

        # Accumulate samples
        if self.new_det_objects_pose_received and not self.det_objects_pose_available:
            for i, det in enumerate(msg.detections):
                obj_key = f"Object_{i+1}"
                
                class_id = det.results[0].hypothesis.class_id
                score = float(det.results[0].hypothesis.score)
                pose = det.results[0].pose.pose
                
                # Store sample data
                self.sample_data[obj_key]['name'] = class_id  # Name is passed as class_id
                self.sample_data[obj_key]['class_id'] = class_id
                self.sample_data[obj_key]['scores'].append(score)
                self.sample_data[obj_key]['positions'].append([
                    pose.position.x,
                    pose.position.y,
                    pose.position.z
                ])
                self.sample_data[obj_key]['quaternions'].append([
                    pose.orientation.x,
                    pose.orientation.y,
                    pose.orientation.z,
                    pose.orientation.w
                ])

            # Check if all objects have enough samples
            all_ready = all(
                len(self.sample_data[f"Object_{i}"]['positions']) >= N_SAMPLES
                for i in range(1, self.number_of_detected_objects + 1)
            )
            
            # FIXED: Also check for timeout - publish with what we have
            collection_timed_out = False
            if self.sample_collection_start_time is not None:
                elapsed = (self.get_clock().now() - self.sample_collection_start_time).nanoseconds / 1e9
                # Have we collected at least MIN_SAMPLES and timed out?
                has_min_samples = all(
                    len(self.sample_data[f"Object_{i}"]['positions']) >= MIN_SAMPLES
                    for i in range(1, self.number_of_detected_objects + 1)
                )
                if elapsed > self.sample_collection_timeout_sec and has_min_samples:
                    sample_counts = [len(self.sample_data[f"Object_{i}"]['positions']) 
                                    for i in range(1, self.number_of_detected_objects + 1)]
                    self.get_logger().warn(f"Sample timeout after {elapsed:.1f}s - proceeding with {sample_counts} samples")
                    collection_timed_out = True

            if all_ready or collection_timed_out:
                self._compute_averaged_poses()
                self.new_det_objects_pose_received = False
                self.det_objects_pose_available = True
                self._transform_to_base_frame()

    def _compute_averaged_poses(self):
        """Compute properly averaged positions and quaternions."""
        for i in range(1, self.number_of_detected_objects + 1):
            obj_key = f"Object_{i}"
            data = self.sample_data[obj_key]
            
            if len(data['positions']) < MIN_SAMPLES:
                self.get_logger().warn(f"{obj_key}: Only {len(data['positions'])} samples (need {MIN_SAMPLES})")
                continue
            
            # Average position (simple mean is fine)
            positions = np.array(data['positions'])
            avg_pos = np.median(positions, axis=0)  # Median for robustness
            
            # Average quaternion properly
            quaternions = np.array(data['quaternions'])
            avg_quat = self._average_quaternions(quaternions)
            
            # Average score
            avg_score = float(np.median(data['scores']))
            
            # ============ USE ANOMALY DECISION FROM PERCEPTION NODE ============
            # CRITICAL: Verify decision is FRESH (received after observation started)
            decision_is_fresh = (
                self.latest_anomaly_decision is not None and
                self.anomaly_decision_timestamp is not None and
                self.observation_start_time is not None and
                self.anomaly_decision_timestamp > self.observation_start_time
            )
            
            if decision_is_fresh:
                is_anomaly = self.latest_anomaly_decision.get('is_anomaly', False)
                is_good = not is_anomaly
                perception_quality = self.latest_anomaly_decision.get('quality', avg_score)
                perception_class = self.latest_anomaly_decision.get('class_name', 'unknown')
                self.get_logger().info(f"Using FRESH perception decision for {perception_class}")
            else:
                # Fallback if no fresh decision received
                self.get_logger().warn("=" * 40)
                self.get_logger().warn("WARNING: No FRESH anomaly decision from perception!")
                self.get_logger().warn("Using score-based fallback (Q >= 0.85 = GOOD)")
                self.get_logger().warn("=" * 40)
                is_good = (avg_score >= 0.88)
                perception_quality = avg_score
            
            # Store averaged values in camera frame (will be transformed later)
            self.sample_data[obj_key]['avg_position'] = avg_pos
            self.sample_data[obj_key]['avg_quaternion'] = avg_quat
            self.sample_data[obj_key]['avg_score'] = perception_quality
            self.sample_data[obj_key]['is_good'] = is_good
            
            status = "GOOD" if is_good else "DEFECT"
            self.get_logger().info(
                f"{obj_key} ({data['name']}): {len(data['positions'])} samples - "
                f"{status} (score={perception_quality:.2f})"
            )

    def _average_quaternions(self, quaternions: np.ndarray) -> np.ndarray:
        """
        Average quaternions using the method from:
        "Averaging Quaternions" by F. Landis Markley et al.
        
        Uses the eigenvector of the sum of outer products.
        """
        if len(quaternions) == 0:
            return np.array([0, 0, 0, 1])
        
        if len(quaternions) == 1:
            return quaternions[0] / np.linalg.norm(quaternions[0])
        
        # Ensure all quaternions are in the same hemisphere
        # (flip to be consistent with the first one)
        reference = quaternions[0]
        aligned = []
        for q in quaternions:
            if np.dot(q, reference) < 0:
                aligned.append(-q)
            else:
                aligned.append(q)
        aligned = np.array(aligned)
        
        # Build the accumulator matrix
        A = np.zeros((4, 4))
        for q in aligned:
            q = q / np.linalg.norm(q)  # Normalize
            A += np.outer(q, q)
        
        # Average
        A /= len(aligned)
        
        # Compute eigenvector with largest eigenvalue
        eigenvalues, eigenvectors = np.linalg.eigh(A)
        avg_quat = eigenvectors[:, -1]  # Eigenvector with largest eigenvalue
        
        # Ensure positive w for consistency
        if avg_quat[3] < 0:
            avg_quat = -avg_quat
        
        return avg_quat / np.linalg.norm(avg_quat)

    def _transform_to_base_frame(self):
        if not self.det_objects_pose_available:
            return

        try:
            if not self.tf_buffer.can_transform(TARGET_FRAME, CAMERA_FRAME, Time(), timeout=Duration(seconds=1.0)):
                self.get_logger().warn(f"Transform {CAMERA_FRAME} → {TARGET_FRAME} not available")
                return

            for i in range(1, self.number_of_detected_objects + 1):
                obj_key = f"Object_{i}"
                data = self.sample_data[obj_key]
                
                # Skip if no averaged data
                if 'avg_position' not in data:
                    continue
                
                avg_pos = data['avg_position']
                avg_quat = data['avg_quaternion']
                
                # Create PoseStamped in camera frame
                ps = PoseStamped()
                ps.header.frame_id = CAMERA_FRAME
                ps.header.stamp = Time().to_msg()
                ps.pose.position.x = float(avg_pos[0])
                ps.pose.position.y = float(avg_pos[1])
                ps.pose.position.z = float(avg_pos[2])
                ps.pose.orientation.x = float(avg_quat[0])
                ps.pose.orientation.y = float(avg_quat[1])
                ps.pose.orientation.z = float(avg_quat[2])
                ps.pose.orientation.w = float(avg_quat[3])

                # Transform to base frame
                pose_base = self.tf_buffer.transform(ps, TARGET_FRAME, timeout=Duration(seconds=1.0))

                # Store transformed pose
                self.transformed_detected_objects_to_base[obj_key]["Name"] = data['name']
                self.transformed_detected_objects_to_base[obj_key]["X"] = pose_base.pose.position.x
                self.transformed_detected_objects_to_base[obj_key]["Y"] = pose_base.pose.position.y
                self.transformed_detected_objects_to_base[obj_key]["Z"] = pose_base.pose.position.z
                self.transformed_detected_objects_to_base[obj_key]["dX"] = pose_base.pose.orientation.x
                self.transformed_detected_objects_to_base[obj_key]["dY"] = pose_base.pose.orientation.y
                self.transformed_detected_objects_to_base[obj_key]["dZ"] = pose_base.pose.orientation.z
                self.transformed_detected_objects_to_base[obj_key]["dW"] = pose_base.pose.orientation.w

                # Convert to Euler angles
                roll, pitch, yaw = euler_from_quaternion([
                    pose_base.pose.orientation.x,
                    pose_base.pose.orientation.y,
                    pose_base.pose.orientation.z,
                    pose_base.pose.orientation.w
                ])

                roll_deg = math.degrees(roll)
                pitch_deg = math.degrees(pitch)
                yaw_deg = math.degrees(yaw)

                self.transformed_detected_objects_to_base[obj_key]["Roll"] = roll_deg
                self.transformed_detected_objects_to_base[obj_key]["Pitch"] = pitch_deg
                self.transformed_detected_objects_to_base[obj_key]["Yaw"] = yaw_deg

                # Check grasp feasibility and adjust angles if needed
                grasp, adj_roll, adj_yaw = self._check_grasp_feasibility(roll_deg, pitch_deg, yaw_deg)
                self.transformed_detected_objects_to_base[obj_key]["Grasp"] = grasp
                self.transformed_detected_objects_to_base[obj_key]["Roll"] = adj_roll
                self.transformed_detected_objects_to_base[obj_key]["Yaw"] = adj_yaw

                # Store anomaly info (using averaged score!)
                is_good = data.get('is_good', True)
                score = data.get('avg_score', 1.0)
                
                self.transformed_detected_objects_to_base[obj_key]["IsAnomaly"] = not is_good
                self.transformed_detected_objects_to_base[obj_key]["AnomalyScore"] = score

                status = "GOOD" if is_good else "DEFECT"
                if grasp:
                    self.get_logger().info(
                        f"{obj_key}: GRASPABLE [{status}] - "
                        f"Pos=[{pose_base.pose.position.x*1000:.0f}, "
                        f"{pose_base.pose.position.y*1000:.0f}, "
                        f"{pose_base.pose.position.z*1000:.0f}]mm"
                    )
                else:
                    self.get_logger().warn(f"{obj_key}: NOT GRASPABLE [{status}] - Roll={roll_deg:.1f}°")

            self.are_new_det_objects_transformed_to_base = True
            self._publish_transformed_objects()

        except Exception as e:
            self.get_logger().error(f"TF transform failed: {type(e).__name__}: {e}")
            import traceback
            self.get_logger().error(traceback.format_exc())

    def _check_grasp_feasibility(self, roll_deg: float, pitch_deg: float, yaw_deg: float) -> tuple:
        """
        Check if object orientation is graspable and return adjusted angles.
        Returns: (is_graspable, adjusted_roll, adjusted_yaw)
        """
        # Normalize angles to [-180, 180]
        roll_deg = ((roll_deg + 180) % 360) - 180
        pitch_deg = ((pitch_deg + 180) % 360) - 180
        yaw_deg = ((yaw_deg + 180) % 360) - 180
        
        grasp = False
        adj_roll = roll_deg
        adj_yaw = yaw_deg

        # Case 1: Object nearly flat (roll near ±180°)
        if roll_deg > 170 or roll_deg < -170:
            grasp = True
            adj_roll = 180.0
        
        # Case 2: Object nearly flat but roll near 0°
        elif -15 <= roll_deg <= 15:
            grasp = True
            adj_roll = 180.0
        
        # Case 3: Pitch indicates top-facing (can grip from above)
        elif abs(pitch_deg) >= 75:
            grasp = True
            adj_roll = 180.0
        
        # Case 4: Object on side (roll ~+90°)
        elif 60 <= roll_deg <= 120:
            grasp = True
            adj_roll = 180.0
            adj_yaw = yaw_deg + 90.0
        
        # Case 5: Object on side (roll ~-90°)
        elif -120 <= roll_deg <= -60:
            grasp = True
            adj_roll = 180.0
            adj_yaw = yaw_deg - 90.0
        
        # Normalize adjusted yaw
        adj_yaw = ((adj_yaw + 180) % 360) - 180

        return grasp, adj_roll, adj_yaw

    def _publish_transformed_objects(self):
        if not self.are_new_det_objects_transformed_to_base:
            return
            
        # Validate before publishing
        valid_objects = {}
        for i in range(1, self.number_of_detected_objects + 1):
            obj_key = f"Object_{i}"
            obj_data = self.transformed_detected_objects_to_base.get(obj_key)
            
            if obj_data is None or obj_data.get("Name") is None:
                continue
            
            # Validate position (sanity check)
            x, y, z = obj_data["X"], obj_data["Y"], obj_data["Z"]
            if abs(x) > 2 or abs(y) > 2 or abs(z) > 2:  # > 2 meters is suspicious
                self.get_logger().warn(f"{obj_key}: Position out of bounds ({x:.2f}, {y:.2f}, {z:.2f})")
                continue
            
            valid_objects[obj_key] = obj_data
        
        if not valid_objects:
            self.get_logger().warn("No valid objects to publish")
            return
        
        json_data = json.dumps(valid_objects)
        self.pub.publish(String(data=json_data))
        
        good_count = sum(1 for obj in valid_objects.values() if not obj.get("IsAnomaly", False))
        defect_count = len(valid_objects) - good_count
        
        # Update stats
        self.stats['good'] += good_count
        self.stats['defect'] += defect_count
        self.stats['total'] += len(valid_objects)
        self.cycle_count += 1
        
        # Show per-object details
        for obj_key, obj_data in valid_objects.items():
            status = "DEFECT" if obj_data.get("IsAnomaly", False) else "GOOD"
            score = obj_data.get("AnomalyScore", 0)
            self.get_logger().info(f"  {obj_key} ({obj_data['Name']}): {status} (Q={score:.3f})")
        
        self.get_logger().info("=" * 60)
        self.get_logger().info(f"TRANSFORM: Published {len(valid_objects)} | This cycle: Good={good_count}, Defect={defect_count}")
        self.get_logger().info(f"Cycle {self.cycle_count} | Totals: Good={self.stats['good']}, Defect={self.stats['defect']}, All={self.stats['total']}")
        self.get_logger().info("=" * 60)

    def broadcast_transforms(self):
        if not self.are_new_det_objects_transformed_to_base:
            return

        now = self.get_clock().now().to_msg()
        
        for i in range(1, self.number_of_detected_objects + 1):
            obj_key = f"Object_{i}"
            obj_data = self.transformed_detected_objects_to_base.get(obj_key)
            
            if obj_data is None or obj_data.get("Name") is None:
                continue

            is_anomaly = obj_data.get("IsAnomaly", False)
            suffix = "_DEFECT" if is_anomaly else "_GOOD"
            
            t = TransformStamped()
            t.header.stamp = now
            t.header.frame_id = TARGET_FRAME
            t.child_frame_id = f"Object_{i}_{obj_data['Name']}{suffix}"
            t.transform.translation.x = obj_data["X"]
            t.transform.translation.y = obj_data["Y"]
            t.transform.translation.z = obj_data["Z"]
            t.transform.rotation.x = obj_data["dX"]
            t.transform.rotation.y = obj_data["dY"]
            t.transform.rotation.z = obj_data["dZ"]
            t.transform.rotation.w = obj_data["dW"]
            
            self.tf_broadcaster.sendTransform(t)


def main():
    rclpy.init()
    node = DetObjectsToBase()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()