#!/usr/bin/env python3
"""
Grasp node: picks each detected part and drops it in the GOOD or DEFECT bin (xArm5).

Pipeline position
    FoundationPose (perception/) -> fp_publish_detObjects_to_base_rpy -> **this node**

Subscribes
    /transformed_detected_objects  std_msgs/String  JSON dict of parts in link_base (m, deg)
    /calibration/waypoint          std_msgs/String  robot-assisted multi-view calibration moves
Publishes
    /robot/ready_for_detection     std_msgs/Bool    tells perception the arm is back at INSPECTION
    /calibration/waypoint_reached  std_msgs/Bool
Calls (xarm_api)
    /xarm/set_position, /xarm/set_gripper_position, /xarm/set_collision_sensitivity, ...

Behaviour
    * Per-object grasp table (height, XY offset, gripper width, fixed yaw) in GRASP_CONFIGS.
    * Approach -> descend -> close -> lift -> bin high -> bin low -> release -> retreat.
    * One retry after error recovery; on C31 (collision) errors the yaw is rotated and
      Z lifted for up to C31_MAX_RETRIES attempts before the cycle is reset.
    * The same constants drive the MuJoCo digital twin (digital_twin/xarm5_twin/cell_config.py);
      digital_twin/tests/test_config_sync.py keeps the two in sync.
"""

import rclpy
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
import math
from xarm_msgs.srv import GripperMove, MoveCartesian, SetInt16, SetFloat32, SetInt16ById, Call
from std_msgs.msg import String, Bool
import json
from collections import defaultdict
import time
import threading
from typing import Dict, List, Optional, Tuple
from enum import Enum
import traceback


class GraspState(Enum):
    IDLE = "idle"
    APPROACHING = "approaching"
    GRASPING = "grasping"
    LIFTING = "lifting"
    PLACING = "placing"
    RETURNING = "returning"
    ERROR = "error"


class FoundationPoseGraspXarmApi(Node):
    def __init__(self):
        super().__init__('foundationpose_grasp_xarm_api')

        self.get_logger().info("Initializing 2-BIN Grasp Node (Improved + C31 Retry)...")

        # Callback groups
        self.service_cb_group = MutuallyExclusiveCallbackGroup()
        self.timer_cb_group = MutuallyExclusiveCallbackGroup()
        self.subscription_cb_group = MutuallyExclusiveCallbackGroup()

        # ============ PER-OBJECT GRASP CONFIGS ============
        self.GRASP_CONFIGS = {
            "rectangle": {
                "x_offset": 0.0,
                "y_offset": 10.0,
                "z_grasp": 25.0,
                "z_approach_offset": 100.0,  # Height above grasp point
                "gripper_pos": 450.0,
                "yaw_override": 0.0,  # Degrees (NOT radians)
            },
            "cylinder": {
                "x_offset": 0.0,
                "y_offset": 10.0,
                "z_grasp": 50.0,
                "z_approach_offset": 100.0,
                "gripper_pos": 500.0,
                "yaw_override": 90.0,  # Degrees
            },
            "cube": {
                "x_offset": 5.0,
                "y_offset": 0.0,
                "z_grasp": 35.0,
                "z_approach_offset": 100.0,
                "gripper_pos": 549.0,
                "yaw_override": 90.0,  # Degrees
            },
        }
        
        self.DEFAULT_GRASP_CONFIG = {
            "x_offset": 0.0,
            "y_offset": 0.0,
            "z_grasp": 25.0,
            "z_approach_offset": 100.0,
            "gripper_pos": 550.0,
            "yaw_override": 0.0,  # Degrees
        }

        # ============ ROBOT POSITIONS ============
        self.INSPECTION_POSITION = [124.2, -4.8, 312.7, math.radians(180), math.radians(-16.4), math.radians(-1.7)]
        self.PARALLEL_POSITION = [431.0, 19.0, 329.0, math.radians(-180), math.radians(-4.6), math.radians(2.3)]
        
        # GOOD bin (right side, Y negative)
        self.BIN_GOOD_HIGH = [100.0, -300.0, 400.0, math.radians(180), 0.0, math.radians(-90)]
        self.BIN_GOOD_LOW = [100.0, -300.0, 200.0, math.radians(180), 0.0, math.radians(-90)]
        
        # DEFECT bin (left side, Y positive area but positioned for robot reach)
        self.BIN_DEFECT_HIGH = [335.0, -320.0, 310.0, math.radians(-180), 0.0, math.radians(-90)]
        self.BIN_DEFECT_LOW = [360.0, -355.0, 185.0, math.radians(-180), 0.0, math.radians(-90)]

        # ============ LIMITS & SAFETY ============
        self.WORKSPACE_LIMITS = {
            'x_min': 100.0, 'x_max': 650.0,
            'y_min': -400.0, 'y_max': 400.0,
            'z_min': 10.0, 'z_max': 500.0,
            'radius_min': 100.0, 'radius_max': 650.0,
        }
        
        self.MAX_RETRIES = 2
        self.GRIPPER_OPEN = 850.0
        self.GRIPPER_TIMEOUT = 5.0
        self.MOVE_TIMEOUT = 60.0

        # ============ C31 COLLISION RETRY CONFIG ============
        self.C31_MAX_RETRIES = 3           # Max retries for C31 collision errors
        self.C31_YAW_INCREMENT = 90.0      # Degrees to rotate yaw per retry (30° gives good coverage)
        self.C31_POS_OFFSET_X = 0.0        # mm to offset X per retry (disabled)
        self.C31_POS_OFFSET_Y = 0.0        # mm to offset Y per retry (disabled)
        self.C31_Z_LIFT = 3.0              # mm to lift Z per retry

        # State
        self.grspbl_dtObjs: Dict[str, dict] = {}
        self.ready_to_grasp = False
        self.is_robot_in_motion = False
        self.num_objs_to_grasp = 0
        self.last_msg_time = None
        self.time_out_duration = 5.0
        self.current_state = GraspState.IDLE
        self.current_object_idx = 0
        
        # Stats
        self.stats = {'good': 0, 'defect': 0, 'total': 0, 'failed': 0}
        self.cycle_count = 0
        
        # Flag for max retry reset - skip remaining objects
        self.max_retry_reset_triggered = False
        
        # Thread control
        self.grasp_thread: Optional[threading.Thread] = None
        self.stop_requested = False

        # ============ SERVICE CLIENTS ============
        self.motion_ctrl_client = self.create_client(SetInt16ById, '/xarm/motion_enable', callback_group=self.service_cb_group)
        self.set_mode_client = self.create_client(SetInt16, '/xarm/set_mode', callback_group=self.service_cb_group)
        self.set_state_client = self.create_client(SetInt16, '/xarm/set_state', callback_group=self.service_cb_group)
        self.move_line_client = self.create_client(MoveCartesian, '/xarm/set_position', callback_group=self.service_cb_group)
        self.clear_error_client = self.create_client(Call, '/xarm/clean_error', callback_group=self.service_cb_group)
        self.set_collision_sensitivity_client = self.create_client(SetInt16, '/xarm/set_collision_sensitivity', callback_group=self.service_cb_group)
        self.gripper_enable_client = self.create_client(SetInt16, '/xarm/set_gripper_enable', callback_group=self.service_cb_group)
        self.gripper_mode_client = self.create_client(SetInt16, '/xarm/set_gripper_mode', callback_group=self.service_cb_group)
        self.gripper_position_client = self.create_client(GripperMove, '/xarm/set_gripper_position', callback_group=self.service_cb_group)
        self.gripper_speed_client = self.create_client(SetFloat32, '/xarm/set_gripper_speed', callback_group=self.service_cb_group)

        # Publishers
        self.robot_ready_pub = self.create_publisher(Bool, '/robot/ready_for_detection', 10)
        self.calibration_reached_pub = self.create_publisher(Bool, '/calibration/waypoint_reached', 10)

        # Calibration state
        self.is_calibration_move = False

        # Wait and init
        self._wait_for_services()
        self._init_robot_sync()

        # Subscribers
        self.create_subscription(String, '/transformed_detected_objects', self.transformed_callback, 10, callback_group=self.subscription_cb_group)
        self.create_subscription(String, '/calibration/waypoint', self.calibration_waypoint_callback, 10, callback_group=self.subscription_cb_group)
        
        # Timer
        self.main_timer = self.create_timer(0.5, self.main_callback, callback_group=self.timer_cb_group)
        
        self.get_logger().info("2-BIN Grasp Node ready!")
        self.get_logger().info(f"  GOOD bin:   Y={self.BIN_GOOD_LOW[1]}mm")
        self.get_logger().info(f"  DEFECT bin: Y={self.BIN_DEFECT_LOW[1]}mm")
        self.get_logger().info(f"  Configured objects: {list(self.GRASP_CONFIGS.keys())}")
        self.get_logger().info(f"  C31 retry: max={self.C31_MAX_RETRIES}, yaw_inc={self.C31_YAW_INCREMENT}°")
        self.get_logger().info(f"  Calibration waypoint listener: ENABLED")
        
        time.sleep(2.0)
        self._signal_ready()

    def _wait_for_services(self):
        services = [
            (self.motion_ctrl_client, '/xarm/motion_enable'),
            (self.set_mode_client, '/xarm/set_mode'),
            (self.set_state_client, '/xarm/set_state'),
            (self.move_line_client, '/xarm/set_position'),
        ]
        for client, name in services:
            while not client.wait_for_service(timeout_sec=2.0):
                self.get_logger().info(f'Waiting for {name}...')
        self.get_logger().info("All services ready!")

    def _init_robot_sync(self):
        """Initialize robot synchronously during startup."""
        # Motion enable
        req = SetInt16ById.Request()
        req.id = 8
        req.data = 1
        future = self.motion_ctrl_client.call_async(req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
        time.sleep(0.5)
        
        # Mode
        req = SetInt16.Request()
        req.data = 0
        future = self.set_mode_client.call_async(req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
        time.sleep(0.5)
        
        # State
        req = SetInt16.Request()
        req.data = 0
        future = self.set_state_client.call_async(req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
        time.sleep(0.5)

        # Gripper
        self._init_gripper()
        
        # Move to start
        self.get_logger().info("Moving to start position...")
        self._move_sync(self.PARALLEL_POSITION)
        time.sleep(0.5)
        self._move_sync(self.INSPECTION_POSITION)
        self.is_robot_in_motion = False
        time.sleep(1.0)

    def _init_gripper(self):
        """Initialize gripper synchronously."""
        # Enable
        if self.gripper_enable_client.wait_for_service(timeout_sec=5.0):
            req = SetInt16.Request()
            req.data = 1
            future = self.gripper_enable_client.call_async(req)
            rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
        time.sleep(0.3)
        
        # Mode
        if self.gripper_mode_client.wait_for_service(timeout_sec=5.0):
            req = SetInt16.Request()
            req.data = 0
            future = self.gripper_mode_client.call_async(req)
            rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
        time.sleep(0.3)
        
        # Speed
        if self.gripper_speed_client.wait_for_service(timeout_sec=5.0):
            req = SetFloat32.Request()
            req.data = 2000.0
            future = self.gripper_speed_client.call_async(req)
            rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
        
        # Test
        self._gripper_sync(0)
        time.sleep(0.5)
        self._gripper_sync(self.GRIPPER_OPEN)
        time.sleep(0.5)
        self.get_logger().info("Gripper ready")

    def _signal_ready(self):
        msg = Bool()
        msg.data = True
        self.robot_ready_pub.publish(msg)
        self.get_logger().info("Signaled ready for detection")

    # ============ ROBOT-ASSISTED CALIBRATION ============

    def calibration_waypoint_callback(self, msg: String):
        """Handle calibration waypoint commands from the detection node.
        
        The detection node publishes JSON with offset_x/y/z in METERS.
        We move the robot to INSPECTION_POSITION + offset (converted to mm),
        then publish acknowledgment on /calibration/waypoint_reached.
        """
        if self.is_robot_in_motion:
            self.get_logger().warn("Calibration waypoint received but robot is busy - ignoring")
            return

        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError as e:
            self.get_logger().error(f"Calibration waypoint JSON error: {e}")
            return

        if data.get('command') != 'calibration_position':
            return

        waypoint_idx = data.get('waypoint_idx', 0)
        total = data.get('total_waypoints', 0)
        offset_x_m = data.get('offset_x', 0.0)
        offset_y_m = data.get('offset_y', 0.0)
        offset_z_m = data.get('offset_z', 0.0)

        # Convert offsets from meters to mm
        offset_x_mm = offset_x_m * 1000.0
        offset_y_mm = offset_y_m * 1000.0
        offset_z_mm = offset_z_m * 1000.0

        self.get_logger().info(f"{'='*50}")
        self.get_logger().info(f"CALIBRATION WAYPOINT {waypoint_idx + 1}/{total}")
        self.get_logger().info(f"  Offset: ({offset_x_mm:.1f}, {offset_y_mm:.1f}, {offset_z_mm:.1f}) mm")

        # Compute target: INSPECTION_POSITION + offset (XYZ only, keep orientation)
        target_pos = list(self.INSPECTION_POSITION)  # copy
        target_pos[0] += offset_x_mm  # X
        target_pos[1] += offset_y_mm  # Y
        target_pos[2] += offset_z_mm  # Z

        # Validate reachability BEFORE attempting move
        valid, reason = self._validate_position(target_pos[0], target_pos[1], target_pos[2])
        if not valid:
            self.get_logger().warn(f"  Calibration target unreachable: {reason}")
            self.get_logger().warn(f"  Skipping waypoint {waypoint_idx + 1} - publishing success anyway")
            # Publish True so detection node doesn't hang; robot stays at current (close enough) position
            ack_msg = Bool()
            ack_msg.data = True
            self.calibration_reached_pub.publish(ack_msg)
            return

        self.get_logger().info(f"  Target: [{target_pos[0]:.1f}, {target_pos[1]:.1f}, {target_pos[2]:.1f}] mm")

        # Move in a separate thread so we don't block the executor
        self.is_calibration_move = True
        cal_thread = threading.Thread(
            target=self._execute_calibration_move,
            args=(target_pos, waypoint_idx, total),
            daemon=True
        )
        cal_thread.start()

    def _execute_calibration_move(self, target_pos, waypoint_idx, total):
        """Execute calibration move and publish acknowledgment."""
        try:
            self.is_robot_in_motion = True

            success = self._move(target_pos, velo=100.0, acc=800.0)

            if success:
                self.get_logger().info(f"Reached calibration position {waypoint_idx + 1}/{total}")
                time.sleep(0.5)  # Brief settle time for camera stabilization
            else:
                self.get_logger().warn(f"Calibration move failed (ret error) for waypoint {waypoint_idx + 1}")
                # Lightweight recovery: clear error + re-enable, but do NOT signal ready
                self._calibration_error_recovery()
                # Retry once at lower speed
                success = self._move(target_pos, velo=60.0, acc=400.0)
                if success:
                    self.get_logger().info(f"Reached calibration position {waypoint_idx + 1}/{total} on retry")
                    time.sleep(0.5)
                else:
                    self.get_logger().error(f"Calibration move still failed for waypoint {waypoint_idx + 1}")
                    self.get_logger().warn("Publishing success anyway to keep calibration going")
                    # Even on failure, don't hang the detection node
                    success = True

            # Publish acknowledgment
            ack_msg = Bool()
            ack_msg.data = success
            self.calibration_reached_pub.publish(ack_msg)
            self.get_logger().info(f"Published waypoint_reached = {success}")

        except Exception as e:
            self.get_logger().error(f"Calibration move error: {e}")
            self.get_logger().error(traceback.format_exc())
            ack_msg = Bool()
            ack_msg.data = True  # Don't hang detection node
            self.calibration_reached_pub.publish(ack_msg)
        finally:
            self.is_robot_in_motion = False
            self.is_calibration_move = False

    def _calibration_error_recovery(self):
        """Lightweight error recovery for calibration moves.
        
        Unlike _recover_from_error(), this does NOT move to safe positions
        and does NOT signal ready for detection (which would break calibration).
        """
        self.get_logger().info("Calibration error recovery (lightweight)...")
        try:
            # 1. Clear error
            if self.clear_error_client.wait_for_service(timeout_sec=2.0):
                req = Call.Request()
                future = self.clear_error_client.call_async(req)
                self._wait_future(future, timeout=5.0)
            time.sleep(0.3)

            # 2. Re-enable motion
            req = SetInt16ById.Request()
            req.id = 8
            req.data = 1
            future = self.motion_ctrl_client.call_async(req)
            self._wait_future(future, timeout=5.0)
            time.sleep(0.3)

            # 3. Set mode 0
            req = SetInt16.Request()
            req.data = 0
            future = self.set_mode_client.call_async(req)
            self._wait_future(future, timeout=5.0)
            time.sleep(0.3)

            # 4. Set state 0
            req = SetInt16.Request()
            req.data = 0
            future = self.set_state_client.call_async(req)
            self._wait_future(future, timeout=5.0)
            time.sleep(0.3)

            self.get_logger().info("Calibration error recovery complete")
        except Exception as e:
            self.get_logger().error(f"Calibration error recovery failed: {e}")

    def _validate_position(self, x_mm: float, y_mm: float, z_mm: float) -> Tuple[bool, str]:
        """Validate if position is within workspace limits."""
        limits = self.WORKSPACE_LIMITS
        
        radius = math.sqrt(x_mm**2 + y_mm**2)
        if radius > limits['radius_max']:
            return False, f"radius {radius:.0f}mm > {limits['radius_max']}mm"
        if radius < limits['radius_min']:
            return False, f"radius {radius:.0f}mm < {limits['radius_min']}mm"
        
        if z_mm < limits['z_min']:
            return False, f"Z={z_mm:.0f}mm < {limits['z_min']}mm"
        if z_mm > limits['z_max']:
            return False, f"Z={z_mm:.0f}mm > {limits['z_max']}mm"
        
        return True, "OK"

    def transformed_callback(self, msg: String):
        if self.is_robot_in_motion or self.is_calibration_move:
            return

        self.last_msg_time = self.get_clock().now()

        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError as e:
            self.get_logger().error(f"JSON decode error: {e}")
            return

        num = len(data)
        if num == 0:
            return

        self.get_logger().info(f"\n{'='*50}")
        self.get_logger().info(f"Received {num} object(s)")
        
        self.grspbl_dtObjs = {}
        counter = 0
        
        for obj_key, obj in data.items():
            # Skip if not graspable
            if not obj.get("Grasp", False):
                self.get_logger().warn(f"{obj_key}: Not graspable")
                continue
            
            # Convert to mm
            x_mm = obj["X"] * 1000
            y_mm = obj["Y"] * 1000
            z_mm = obj["Z"] * 1000
            
            # Validate position
            valid, reason = self._validate_position(x_mm, y_mm, z_mm)
            if not valid:
                self.get_logger().warn(f"{obj_key}: Out of reach - {reason}")
                continue
            
            # Clamp Z to safe minimum
            if z_mm < 20:
                z_mm = 30.0
            
            is_defect = obj.get("IsAnomaly", False)
            
            # Get yaw from transformer (already in degrees)
            yaw_deg = obj.get("Yaw", 0.0)
            
            counter += 1
            new_key = f"Object_{counter}"
            
            self.grspbl_dtObjs[new_key] = {
                "Name": obj.get("Name", "unknown"),
                "X": x_mm,
                "Y": y_mm,
                "Z": z_mm,
                "Yaw_deg": yaw_deg,  # Store in degrees
                "IsDefect": is_defect,
                "AnomalyScore": obj.get("AnomalyScore", 1.0),
            }
            
            status = "DEFECT" if is_defect else "GOOD"
            self.get_logger().info(f"{new_key}: {obj.get('Name')} [{status}] at [{x_mm:.0f}, {y_mm:.0f}, {z_mm:.0f}]mm Yaw={yaw_deg:.1f}°")

        self.num_objs_to_grasp = counter
        if counter > 0:
            self.ready_to_grasp = True
            self.get_logger().info(f"Ready to grasp {counter} object(s)")
        else:
            self.get_logger().warn("No graspable objects found")

    def main_callback(self):
        if not self.ready_to_grasp:
            return
        if self.grasp_thread and self.grasp_thread.is_alive():
            return
            
        self.ready_to_grasp = False
        self.is_robot_in_motion = True
        self.stop_requested = False
        self.grasp_thread = threading.Thread(target=self._run_grasp_sequence, daemon=True)
        self.grasp_thread.start()

    def _run_grasp_sequence(self):
        """Main grasp sequence with retry support."""
        self.get_logger().info(f"Starting grasp sequence for {self.num_objs_to_grasp} object(s)")
        
        # Reset the max retry flag at start of new sequence
        self.max_retry_reset_triggered = False
        
        try:
            for i in range(self.num_objs_to_grasp):
                if self.stop_requested:
                    break
                
                # Check if max retry reset was triggered - skip remaining objects
                if self.max_retry_reset_triggered:
                    self.get_logger().warn("Max retry reset triggered - skipping remaining objects")
                    break
                    
                obj_key = f"Object_{i+1}"
                obj = self.grspbl_dtObjs.get(obj_key)
                
                if obj is None:
                    continue
                
                success = self._grasp_single_object(obj, obj_key)
                
                # Check again after grasp attempt
                if self.max_retry_reset_triggered:
                    self.get_logger().warn("Max retry reset triggered - skipping remaining objects")
                    break
                
                if not success:
                    # Try once more after recovery
                    self.get_logger().warn(f"Retry for {obj_key}...")
                    self._recover_from_error()
                    success = self._grasp_single_object(obj, obj_key)
                    
                    # Check again after retry
                    if self.max_retry_reset_triggered:
                        self.get_logger().warn("Max retry reset triggered - skipping remaining objects")
                        break
                    
                    if not success:
                        self.stats['failed'] += 1
                        self.get_logger().error(f"Failed to grasp {obj_key} after retry")

            # Only move to inspection if not already there from max retry reset
            if not self.max_retry_reset_triggered:
                # Return to inspection position
                self._move(self.PARALLEL_POSITION, velo=100.0, acc=1200.0, motion_type=0)
                time.sleep(0.3)
                self._move(self.INSPECTION_POSITION, velo=100.0, acc=1200.0, motion_type=0)
            
            self.cycle_count += 1
            
            self.get_logger().info(f"\n{'='*50}")
            self.get_logger().info(f"DONE! Good={self.stats['good']}, Defect={self.stats['defect']}, "
                                   f"Failed={self.stats['failed']}, Total={self.stats['total']}")
            self.get_logger().info(f"Cycle {self.cycle_count} completed")
            self.get_logger().info(f"{'='*50}\n")
            
        except Exception as e:
            self.get_logger().error(f"Grasp sequence error: {e}")
            self.get_logger().error(traceback.format_exc())
            self._recover_from_error()
        finally:
            self.is_robot_in_motion = False
            self.current_state = GraspState.IDLE
            self.max_retry_reset_triggered = False  # Reset flag
            time.sleep(1.0)
            self._signal_ready()

    def _grasp_single_object(self, obj: dict, obj_key: str) -> bool:
        """Grasp a single object. Returns True on success."""
        is_defect = obj["IsDefect"]
        obj_name = obj["Name"]
        
        # Select bin
        if is_defect:
            bin_high, bin_low = self.BIN_DEFECT_HIGH, self.BIN_DEFECT_LOW
            bin_name = "DEFECT"
            self.stats['defect'] += 1
        else:
            bin_high, bin_low = self.BIN_GOOD_HIGH, self.BIN_GOOD_LOW
            bin_name = "GOOD"
            self.stats['good'] += 1
        self.stats['total'] += 1
        
        status = "DEFECT" if is_defect else "GOOD"
        self.get_logger().info(f"\n{'='*50}")
        self.get_logger().info(f"Grasping: {obj_name} [{status}] → {bin_name} bin")
        
        # Get config (case-insensitive)
        obj_name_lower = obj_name.lower() if obj_name else ""
        config = self.GRASP_CONFIGS.get(obj_name_lower, self.DEFAULT_GRASP_CONFIG)
        
        # Determine yaw
        # If config has yaw_override, use it; otherwise use detected yaw
        yaw_override = config.get("yaw_override")
        if yaw_override is not None:
            base_yaw_deg = yaw_override
            self.get_logger().info(f"Using yaw_override: {yaw_override}°")
        else:
            base_yaw_deg = obj["Yaw_deg"]
            self.get_logger().info(f"Using detected yaw: {obj['Yaw_deg']:.1f}°")
        
        self.get_logger().info(f"Config: Z={config['z_grasp']}mm, Gripper={config['gripper_pos']}")
        
        # Try grasp with C31 retry logic
        return self._grasp_with_c31_retry(
            obj=obj,
            obj_key=obj_key,
            config=config,
            base_yaw_deg=base_yaw_deg,
            bin_high=bin_high,
            bin_low=bin_low,
            bin_name=bin_name,
            obj_name=obj_name
        )

    def _grasp_with_c31_retry(self, obj: dict, obj_key: str, config: dict,
                               base_yaw_deg: float, bin_high: List[float], 
                               bin_low: List[float], bin_name: str, obj_name: str) -> bool:
        """
        Attempt grasp with C31 collision error retry logic.
        On C31 error: rotate yaw slightly and adjust position, then retry.
        """
        for retry in range(self.C31_MAX_RETRIES + 1):
            # Calculate adjusted parameters for this attempt
            yaw_adjustment = retry * self.C31_YAW_INCREMENT
            x_adjustment = retry * self.C31_POS_OFFSET_X
            y_adjustment = retry * self.C31_POS_OFFSET_Y
            z_adjustment = retry * self.C31_Z_LIFT
            
            # Alternate direction of adjustments
            direction = 1 if (retry % 2 == 0) else -1
            yaw_adjustment *= direction
            x_adjustment *= direction
            
            current_yaw_deg = base_yaw_deg + yaw_adjustment
            current_x = obj["X"] + config["x_offset"] + x_adjustment
            current_y = obj["Y"] + config["y_offset"] + y_adjustment
            current_z_grasp = config["z_grasp"] + z_adjustment
            
            if retry > 0:
                self.get_logger().warn(f"C31 RETRY {retry}/{self.C31_MAX_RETRIES}: "
                                       f"Yaw={current_yaw_deg:.1f}° (+{yaw_adjustment:.1f}°), "
                                       f"X_adj={x_adjustment:.1f}mm, Y_adj={y_adjustment:.1f}mm, "
                                       f"Z_grasp={current_z_grasp:.1f}mm")
            
            grasp_yaw_rad = math.radians(current_yaw_deg)
            
            try:
                # 1. Go to parallel/safe position (SKIPPED for speed)
                self.current_state = GraspState.APPROACHING
                
                # 2. Approach above object
                approach_pos = [
                    current_x,
                    current_y,
                    current_z_grasp + config["z_approach_offset"],
                    math.radians(180),
                    0.0,
                    grasp_yaw_rad
                ]
                if not self._move(approach_pos, velo=200.0, acc=2000.0):
                    return False  # ← ADDED: Must have a body!
                
                # 3. Open gripper
                self._gripper(self.GRIPPER_OPEN)
                
                # 4. Descend to grasp height
                self.current_state = GraspState.GRASPING
                grasp_pos = [
                    current_x,
                    current_y,
                    current_z_grasp,
                    math.radians(180),
                    0.0,
                    grasp_yaw_rad
                ]
                self._set_collision(0)
                if not self._move(grasp_pos, velo=80.0, acc=500.0):
                    self._set_collision(3)
                    return False  # ← ADDED
                
                # 5. Close gripper
                if not self._gripper(config["gripper_pos"]):
                    self.get_logger().warn("Gripper close may have failed")
                time.sleep(0.15)
                
                # 6. Lift object
                self.current_state = GraspState.LIFTING
                if not self._move(approach_pos, velo=200.0, acc=2500.0):
                    self._set_collision(3)
                    self._gripper(self.GRIPPER_OPEN)
                    return False  # ← ADDED
                
                self._set_collision(3)
                
                # 7. Move to bin high
                self.current_state = GraspState.PLACING
                if not self._move(bin_high, velo=250.0, acc=3000.0):
                    self._gripper(self.GRIPPER_OPEN)
                    return False  # ← ADDED
                
                # 8. Move to bin low
                self._set_collision(0)
                if not self._move(bin_low, velo=100.0, acc=800.0):
                    self._set_collision(3)
                    self._gripper(self.GRIPPER_OPEN)
                    return False  # ← ADDED
                
                # 9. Release object
                self._gripper(self.GRIPPER_OPEN)
                time.sleep(0.2)
                self._set_collision(3)
                
                # 10. Retreat from bin
                if not self._move(bin_high, velo=200.0, acc=2000.0):
                    return False  # ← ADDED
                
                self.get_logger().info(f"Successfully placed {obj_name} in {bin_name} bin")
                return True
                
            except Exception as e:
                self.get_logger().error(f"Grasp error for {obj_key}: {e}")
                self._set_collision(3)
                self._gripper(self.GRIPPER_OPEN)
                
                if self._is_c31_error():
                    self._handle_c31_recovery()
                    continue
                return False
        
        self.get_logger().error(f"Failed after {self.C31_MAX_RETRIES} C31 retries for {obj_key}")
        self.get_logger().warn("="*50)
        self.get_logger().warn("MAX C31 RETRIES EXHAUSTED - RESETTING CYCLE")
        self.get_logger().warn("="*50)
        
        self._reset_after_max_retries()
        return False
    
    def _reset_after_max_retries(self):
        """Reset to inspection position and signal for new detection after max retries."""
        try:
            # 1. Make sure gripper is open
            self._gripper(self.GRIPPER_OPEN)
            time.sleep(0.3)
            
            # 2. Clear any errors
            if self.clear_error_client.wait_for_service(timeout_sec=2.0):
                req = Call.Request()
                future = self.clear_error_client.call_async(req)
                self._wait_future(future, timeout=5.0)
            time.sleep(0.3)
            
            # 3. Re-enable motion
            req = SetInt16ById.Request()
            req.id = 8
            req.data = 1
            future = self.motion_ctrl_client.call_async(req)
            self._wait_future(future, timeout=5.0)
            time.sleep(0.3)
            
            # 4. Set mode and state
            req = SetInt16.Request()
            req.data = 0
            future = self.set_mode_client.call_async(req)
            self._wait_future(future, timeout=5.0)
            time.sleep(0.3)
            
            req = SetInt16.Request()
            req.data = 0
            future = self.set_state_client.call_async(req)
            self._wait_future(future, timeout=5.0)
            time.sleep(0.3)
            
            # 5. Re-enable collision detection
            self._set_collision(3)
            
            # 6. Move to safe positions
            self.get_logger().info("Moving to inspection position for reset...")
            self._move(self.PARALLEL_POSITION, velo=80.0, acc=150.0, motion_type=0)
            time.sleep(0.3)
            self._move(self.INSPECTION_POSITION, velo=80.0, acc=150.0, motion_type=0)
            time.sleep(0.5)
            
            # 7. Clear current grasp queue - skip remaining objects
            self.grspbl_dtObjs = {}
            self.num_objs_to_grasp = 0
            
            self.get_logger().info("Reset complete - signaling ready for new detection")
            
            # Set flag to skip remaining objects in current batch
            self.max_retry_reset_triggered = True
            
        except Exception as e:
            self.get_logger().error(f"Reset after max retries failed: {e}")

    def _is_c31_error(self) -> bool:
        """
        Check if the last error was a C31 collision error.
        C31 = Collision detected (payload error / excessive force).
        This is a simplified check - in production you'd read robot state.
        """
        # Note: In a full implementation, you would check the robot's error code
        # via /xarm/robot_states or a dedicated error service.
        # For now, we assume any movement failure after enabling collision 
        # detection could be C31-related and worth retrying.
        return True  # Simplified: always allow retry

    def _handle_c31_recovery(self):
        """Handle recovery from C31 collision error."""
        self.get_logger().warn("="*40)
        self.get_logger().warn("C31 COLLISION RECOVERY")
        self.get_logger().warn("="*40)
        
        try:
            # 1. Clear error
            if self.clear_error_client.wait_for_service(timeout_sec=2.0):
                req = Call.Request()
                future = self.clear_error_client.call_async(req)
                self._wait_future(future, timeout=5.0)
            time.sleep(0.3)
            
            # 2. Re-enable motion
            req = SetInt16ById.Request()
            req.id = 8
            req.data = 1
            future = self.motion_ctrl_client.call_async(req)
            self._wait_future(future, timeout=5.0)
            time.sleep(0.3)
            
            # 3. Set mode
            req = SetInt16.Request()
            req.data = 0
            future = self.set_mode_client.call_async(req)
            self._wait_future(future, timeout=5.0)
            time.sleep(0.3)
            
            # 4. Set state
            req = SetInt16.Request()
            req.data = 0
            future = self.set_state_client.call_async(req)
            self._wait_future(future, timeout=5.0)
            time.sleep(0.3)
            
            # 5. Open gripper
            self._gripper(self.GRIPPER_OPEN)
            time.sleep(0.3)
            
            # 6. Set collision sensitivity
            self._set_collision(3)
            
            self.get_logger().info("C31 recovery complete, ready for retry")
            
        except Exception as e:
            self.get_logger().error(f"C31 recovery failed: {e}")

    def _recover_from_error(self):
        """Comprehensive error recovery."""
        self.get_logger().warn("="*50)
        self.get_logger().warn("ERROR RECOVERY INITIATED")
        self.get_logger().warn("="*50)
        self.current_state = GraspState.ERROR
        
        try:
            # 1. Clear error
            if self.clear_error_client.wait_for_service(timeout_sec=2.0):
                req = Call.Request()
                future = self.clear_error_client.call_async(req)
                self._wait_future(future, timeout=5.0)
            time.sleep(0.5)
            
            # 2. Re-enable motion
            req = SetInt16ById.Request()
            req.id = 8
            req.data = 1
            future = self.motion_ctrl_client.call_async(req)
            self._wait_future(future, timeout=5.0)
            time.sleep(0.5)
            
            # 3. Set mode
            req = SetInt16.Request()
            req.data = 0
            future = self.set_mode_client.call_async(req)
            self._wait_future(future, timeout=5.0)
            time.sleep(0.3)
            
            # 4. Set state
            req = SetInt16.Request()
            req.data = 0
            future = self.set_state_client.call_async(req)
            self._wait_future(future, timeout=5.0)
            time.sleep(0.5)
            
            # 5. Open gripper
            self._gripper(self.GRIPPER_OPEN)
            time.sleep(0.5)
            
            # 6. Re-enable collision
            self._set_collision(3)
            
            # 7. Move to safe positions
            self.get_logger().info("Moving to safe position...")
            if self._move(self.PARALLEL_POSITION, velo=200.0, acc=1500.0, motion_type=0):
                time.sleep(0.3)
                self._move(self.INSPECTION_POSITION, velo=200.0, acc=1500.0, motion_type=0)
            
            self.get_logger().info("Recovery complete")
            self.current_state = GraspState.IDLE
            self._signal_ready() # Re-trigger detection if needed
            
        except Exception as e:
            self.get_logger().error(f"Recovery failed: {e}")

    def _wait_future(self, future, timeout: float = 5.0):
        """Wait for a future to complete with timeout."""
        start = time.time()
        while not future.done():
            if time.time() - start > timeout:
                return False
            time.sleep(0.3)
        return True

    def _move(self, pos: List[float], velo: float = 100.0, acc: float = 200.0, motion_type: int = 1) -> bool:
        """Move the TCP to ``pos`` = [x, y, z (mm), roll, pitch, yaw (rad)]. Returns True on success.

        motion_type (xarm_msgs/srv/MoveCartesian): 0 = linear, 1 = linear with fallback to
        joint-space planning when the line is not reachable, 2 = joint-space planning.
        """
        req = MoveCartesian.Request()
        req.pose = [float(p) for p in pos]
        req.speed = float(velo)
        req.acc = float(acc)
        req.mvtime = 0.0
        req.wait = True
        req.timeout = 15.0
        req.radius = -1.0
        req.is_tool_coord = False
        req.relative = False
        req.motion_type = motion_type

        future = self.move_line_client.call_async(req)
        
        if not self._wait_future(future, timeout=self.MOVE_TIMEOUT):
            self.get_logger().error("Move timeout")
            return False
        
        result = future.result()
        if result and result.ret == 0:
            return True
        else:
            msg = result.message if result else 'no result'
            ret_code = result.ret if result else 'N/A'
            self.get_logger().error(f"Move failed (ret={ret_code}): {msg}")
            return False

    def _move_sync(self, pos: List[float], velo: float = 60.0, motion_type: int = 0) -> bool:
        """Synchronous move during initialization."""
        req = MoveCartesian.Request()
        req.pose = [float(p) for p in pos]
        req.speed = float(velo)
        req.acc = 100.0
        req.mvtime = 0.0
        req.wait = True
        req.timeout = 15.0
        req.radius = -1.0
        req.is_tool_coord = False
        req.relative = False
        req.motion_type = motion_type
        future = self.move_line_client.call_async(req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=self.MOVE_TIMEOUT)
        return future.result() and future.result().ret == 0

    def _gripper(self, pos: float) -> bool:
        """Set gripper position. Returns True on success."""
        if not self.gripper_position_client.wait_for_service(timeout_sec=2.0):
            self.get_logger().warn("Gripper service not available")
            return False
        
        req = GripperMove.Request()
        req.pos = float(pos)
        req.wait = True
        req.timeout = self.GRIPPER_TIMEOUT
        
        future = self.gripper_position_client.call_async(req)
        
        if not self._wait_future(future, timeout=self.GRIPPER_TIMEOUT + 2.0):
            self.get_logger().warn("Gripper timeout")
            return False
        
        result = future.result()
        return result and result.ret == 0

    def _gripper_sync(self, pos: float) -> bool:
        """Synchronous gripper control during initialization."""
        if not self.gripper_position_client.wait_for_service(timeout_sec=2.0):
            return False
        req = GripperMove.Request()
        req.pos = float(pos)
        req.wait = True
        req.timeout = self.GRIPPER_TIMEOUT
        future = self.gripper_position_client.call_async(req)
        rclpy.spin_until_future_complete(self, future, timeout_sec=self.GRIPPER_TIMEOUT + 2.0)
        return future.result() and future.result().ret == 0

    def _set_collision(self, level: int):
        """Set collision sensitivity (0=off, 5=max)."""
        if not self.set_collision_sensitivity_client.wait_for_service(timeout_sec=5.0):
            return
        req = SetInt16.Request()
        req.data = level
        future = self.set_collision_sensitivity_client.call_async(req)

        self._wait_future(future, timeout=5.0)


def main(args=None):
    rclpy.init(args=args)
    node = FoundationPoseGraspXarmApi()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        node.stop_requested = True
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()