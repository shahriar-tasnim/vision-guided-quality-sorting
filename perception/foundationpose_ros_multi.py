#!/usr/bin/env python3
"""
FoundationPose + SAM perception node with calibration-based defect detection.
================================================================================

What it does
- Segments parts inside a fixed image ROI with SAM (ultralytics), matches each mask to a
  reference mesh (demo_data/<name>/<name>.obj) and tracks its 6-DoF pose with FoundationPose.
- Classifies every part GOOD / DEFECT by comparing depth + contour statistics against a
  per-object baseline captured during calibration (six independent checks: void ratio,
  solidity, depth IQR/std, centre-edge depth, convexity defects, inner holes).
- Publishes /pose_estimation/detected_objects (vision_msgs/Detection3DArray) and
  /anomaly_detection/result (std_msgs/String JSON) for foundationpose_bridge.

Calibration
- Click a known-GOOD reference part; it is captured from several views (optionally with the
  robot moving the wrist camera through CALIBRATION_WAYPOINTS) and the median + range of each
  statistic is stored in ~/fp_calibration.json (example: perception/config/fp_calibration.json).

Usage (run from the FoundationPoseROS2 checkout, see docs/RUNNING.md)
    python3 foundationpose_ros_multi.py                          # detect + sort
    python3 foundationpose_ros_multi.py --calibration_views 5    # number of calibration views
    python3 foundationpose_ros_multi.py --reset_calibration      # start calibration from scratch
    python3 foundationpose_ros_multi.py --add_objects            # keep saved calibration, calibrate new parts
    python3 foundationpose_ros_multi.py --collect_metrics        # label each decision g/d -> thesis_metrics/
    python3 foundationpose_ros_multi.py --save_images            # save annotated decision images

Learned inspection (optional, see learned_inspection/README.md)
    python3 foundationpose_ros_multi.py --log_dataset ~/li_data --log_label GOOD   # collect GOOD parts
    python3 foundationpose_ros_multi.py --log_dataset ~/li_test                    # label g/d per part
    python3 foundationpose_ros_multi.py --learned_model ~/li_models --decision either
"""

import sys
sys.path.append('./FoundationPose')
sys.path.append('./FoundationPose/nvdiffrast')

import rclpy
from rclpy.node import Node
from estimater import *
import cv2
import numpy as np
import trimesh
from sensor_msgs.msg import Image, CameraInfo
from vision_msgs.msg import Detection3DArray, Detection3D, ObjectHypothesisWithPose
from cv_bridge import CvBridge
import argparse
import os
from scipy.spatial.transform import Rotation as R
from ultralytics import SAM
import glob
from std_msgs.msg import String, Bool
import json
from typing import Optional, Dict, List, Tuple
import time
from pathlib import Path
import hashlib
from datetime import datetime
from dataclasses import dataclass, field, asdict


# ============ CONFIGURATION ============

# FP_CALIBRATION_FILE lets the Docker setup keep the baseline in a mounted folder.
CALIBRATION_FILE = os.path.expanduser(os.environ.get("FP_CALIBRATION_FILE", "~/fp_calibration.json"))
METRICS_OUTPUT_DIR = "thesis_metrics"
DETECTION_IMAGES_DIR = "detection_images"

QUALITY_THRESHOLD = 0.85
TOLERANCE_RATIO = 0.35
CALIBRATION_STAT_FRAMES = 50
DECISION_FRAMES = 25
MIN_QUALITY_SAMPLES = 10
TRACKER_REUSE_TIMEOUT = 2000000.0

# ============ MULTI-VIEW CALIBRATION ============
CALIBRATION_VIEWS = 5  # Number of different views/positions for calibration
FRAMES_PER_VIEW = 25   # Frames to collect per view

# ============ ROBOT-ASSISTED CALIBRATION ============
# When enabled, robot moves to different positions within ROI for better calibration
ROBOT_ASSISTED_CALIBRATION = True  # Set to True to enable
# Calibration waypoints relative to ROI center (x_offset, y_offset, z_offset in meters)
# Robot will move camera to these positions to capture different angles
CALIBRATION_WAYPOINTS = [
    (0.0, 0.0, 0.0),       # Center view (home position)
    (0.03, 0.0, 0.0),      # 3cm right  
    (-0.02, 0.0, 0.0),     # 2cm left   
    (0.0, 0.02, 0.0),      # 4cm forward (Y has more room)
    (0.0, -0.02, 0.0),     # 4cm back
]

# ============ RETRY CONFIGURATION ============
MAX_UNKNOWN_RETRIES = 2  # Max retries for unknown objects
UNKNOWN_RETRY_DELAY = 2.0  # REDUCED: Seconds to wait before retry (was 10.0)


ROI = {
    'x_min': 503,
    'y_min': 128,
    'x_max': 1048,
    'y_max': 557,
    'enabled': True,
}


NO_OBJECT_TIMEOUT = 100.0  # FIXED: Seconds to wait before auto-reset (was infinity)

# Patch FoundationPose
original_init = FoundationPose.__init__
original_register = FoundationPose.register

def modified_init(self, model_pts, model_normals, symmetry_tfs=None, mesh=None, 
                  scorer=None, refiner=None, glctx=None, debug=0, debug_dir='./FoundationPose'):
    original_init(self, model_pts, model_normals, symmetry_tfs, mesh, scorer, refiner, glctx, debug, debug_dir)
    self.is_register = False

def modified_register(self, K, rgb, depth, ob_mask, iteration):
    pose = original_register(self, K, rgb, depth, ob_mask, iteration)
    if pose is not None:
        self.is_register = True
    return pose

FoundationPose.__init__ = modified_init
FoundationPose.register = modified_register


parser = argparse.ArgumentParser()
parser.add_argument('--est_refine_iter', type=int, default=5)
parser.add_argument('--track_refine_iter', type=int, default=3)
parser.add_argument('--setup_frames', type=int, default=FRAMES_PER_VIEW, help='Frames per calibration view')
parser.add_argument('--calibration_views', type=int, default=CALIBRATION_VIEWS, help='Number of calibration views/positions')
parser.add_argument('--decision_frames', type=int, default=DECISION_FRAMES)
parser.add_argument('--quality_threshold', type=float, default=QUALITY_THRESHOLD)
parser.add_argument('--reset_calibration', action='store_true', help='Delete existing calibration')
parser.add_argument('--add_objects', action='store_true',
                    help='Keep the saved calibration but open the calibration screen to add new objects')
parser.add_argument('--collect_metrics', action='store_true', help='Enable thesis metrics collection with manual labeling')
parser.add_argument('--save_images', action='store_true', help='Save annotated PNG on each detection decision')
# ---- learned inspection (optional) ----
parser.add_argument('--log_dataset', default='',
                    help='Write pose-normalised RGB-D views of every inspected part to this folder')
parser.add_argument('--log_label', default='ask', choices=['ask', 'GOOD', 'DEFECT'],
                    help="Label of logged parts: 'ask' = press g/d after each decision, GOOD/DEFECT = whole session")
parser.add_argument('--log_every', type=int, default=5,
                    help='Use every N-th tracked frame for logging and learned scoring')
parser.add_argument('--learned_model', default='', help='Model folder written by learned_inspection.train')
parser.add_argument('--decision', default='either', choices=['rules', 'learned', 'either', 'both'],
                    help='With --learned_model: how rule checks and the learned model are combined')
parser.add_argument('--learned_device', default='cuda')
parser.add_argument('--learned_path', default='',
                    help='Repo root containing learned_inspection/ (default: $LEARNED_INSPECTION_PATH, '
                         '~/xarm_ros2_ws, ~/Documents/xarm_ros2_ws)')
args = parser.parse_args()


# ============================================================
# THESIS METRICS COLLECTOR (Embedded)
# ============================================================

@dataclass
class DetectionResult:
    """Single detection event for thesis metrics."""
    timestamp: str
    object_name: str
    ground_truth: str  # "GOOD" or "DEFECT" - manually labeled
    predicted: str     # "GOOD" or "DEFECT" - system prediction
    quality_score: float
    
    # Depth statistics (original)
    depth_iqr: float = 0.0
    depth_std: float = 0.0
    center_edge_diff: float = 0.0
    solidity: float = 0.0
    void_ratio: float = 0.0
    
    # NEW: Convexity defect metrics (for corner cutouts)
    convexity_defect_count: int = 0
    convexity_max_depth: float = 0.0
    convexity_defect_ratio: float = 0.0
    
    # NEW: Corner analysis metrics
    corner_deficit: int = 0
    corner_score: float = 1.0
    
    # NEW: Inner hole metrics (for through-holes)
    inner_hole_count: int = 0
    inner_hole_ratio: float = 0.0
    
    # Pose metrics
    pose_registration_success: bool = True
    tracking_frames: int = 0
    
    # Timing
    detection_time_ms: float = 0.0
    total_cycle_time_ms: float = 0.0


@dataclass
class GraspResult:
    """Single grasp event for thesis metrics."""
    timestamp: str
    object_name: str
    predicted_class: str
    target_bin: str
    grasp_success: bool = True
    placement_success: bool = True


class ThesisMetricsCollector:
    """Collects metrics during system operation for thesis evaluation."""
    
    def __init__(self, output_dir: str = METRICS_OUTPUT_DIR, enabled: bool = True):
        self.enabled = enabled
        self.output_dir = Path(output_dir)
        
        if self.enabled:
            self.output_dir.mkdir(exist_ok=True)
        
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.start_time = datetime.now().isoformat()
        
        self.detections: List[DetectionResult] = []
        self.grasps: List[GraspResult] = []
        
        self._detection_start_time = None
        self._cycle_start_time = None
        
        # Current detection stats (accumulated during frames)
        self.current_stats: Dict = {}
        
        if self.enabled:
            print(f"\n{'='*60}")
            print("THESIS METRICS COLLECTION ENABLED")
            print(f"Session: {self.session_id}")
            print(f"Output: {self.output_dir}")
            print("After each detection, press 'g' for GOOD or 'd' for DEFECT")
            print(f"{'='*60}\n")
    
    def start_cycle_timer(self):
        """Call when starting a new detection cycle."""
        if self.enabled:
            self._cycle_start_time = time.time()
            self._detection_start_time = time.time()
            self.current_stats = {}
    
    def update_stats(self, stats: dict):
        """Update current detection statistics."""
        if self.enabled and stats:
            self.current_stats.update(stats)
    
    def log_detection(self, 
                      object_name: str,
                      ground_truth: str,
                      predicted: str,
                      quality_score: float,
                      tracking_frames: int = 0,
                      pose_success: bool = True):
        """Log a detection result with ground truth."""
        if not self.enabled:
            return
        
        detection_time = 0.0
        cycle_time = 0.0
        
        if self._detection_start_time:
            detection_time = (time.time() - self._detection_start_time) * 1000
        if self._cycle_start_time:
            cycle_time = (time.time() - self._cycle_start_time) * 1000
        
        result = DetectionResult(
            timestamp=datetime.now().isoformat(),
            object_name=object_name,
            ground_truth=ground_truth.upper(),
            predicted=predicted.upper(),
            quality_score=quality_score,
            # Original metrics
            depth_iqr=self.current_stats.get('depth_iqr', 0),
            depth_std=self.current_stats.get('depth_std', 0),
            center_edge_diff=self.current_stats.get('center_edge_diff', 0),
            solidity=self.current_stats.get('solidity', 0),
            void_ratio=self.current_stats.get('void_ratio', 0),
            # NEW: Convexity defect metrics
            convexity_defect_count=int(self.current_stats.get('convexity_defect_count', 0)),
            convexity_max_depth=self.current_stats.get('convexity_max_depth', 0),
            convexity_defect_ratio=self.current_stats.get('convexity_defect_ratio', 0),
            # NEW: Corner analysis
            corner_deficit=int(self.current_stats.get('corner_deficit', 0)),
            corner_score=self.current_stats.get('corner_score', 1.0),
            # NEW: Inner hole metrics
            inner_hole_count=int(self.current_stats.get('inner_hole_count', 0)),
            inner_hole_ratio=self.current_stats.get('inner_hole_ratio', 0),
            # Other metrics
            pose_registration_success=pose_success,
            tracking_frames=tracking_frames,
            detection_time_ms=detection_time,
            total_cycle_time_ms=cycle_time,
        )
        
        self.detections.append(result)
        
        # Print feedback
        correct = "✓" if ground_truth.upper() == predicted.upper() else "✗"
        print(f"\n[METRICS] {correct} {object_name}: GT={ground_truth}, Pred={predicted}, Q={quality_score:.3f}")
        print(f"[METRICS] Total detections: {len(self.detections)}")
    
    def save_session(self):
        """Save session metrics to JSON file."""
        if not self.enabled:
            return None
        
        data = {
            'session_id': self.session_id,
            'start_time': self.start_time,
            'end_time': datetime.now().isoformat(),
            'config': {
                'quality_threshold': QUALITY_THRESHOLD,
                'tolerance_ratio': TOLERANCE_RATIO,
            },
            'detections': [asdict(d) for d in self.detections],
            'grasps': [asdict(g) for g in self.grasps],
            'summary': self._compute_summary(),
        }
        
        filepath = self.output_dir / f"metrics_{self.session_id}.json"
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"\n[METRICS] Saved {len(self.detections)} detections to {filepath}")
        return filepath
    
    def _compute_summary(self) -> dict:
        """Compute quick summary statistics."""
        if not self.detections:
            return {}
        
        tp = tn = fp = fn = 0
        for d in self.detections:
            gt_defect = (d.ground_truth == "DEFECT")
            pred_defect = (d.predicted == "DEFECT")
            if gt_defect and pred_defect: tp += 1
            elif not gt_defect and not pred_defect: tn += 1
            elif not gt_defect and pred_defect: fp += 1
            else: fn += 1
        
        total = tp + tn + fp + fn
        eps = 1e-10
        
        return {
            'total_samples': total,
            'accuracy': (tp + tn) / (total + eps),
            'precision': tp / (tp + fp + eps),
            'recall': tp / (tp + fn + eps),
            'f1_score': 2 * tp / (2 * tp + fp + fn + eps),
            'confusion_matrix': {'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn},
        }
    
    def print_summary(self):
        """Print current session summary."""
        if not self.enabled or not self.detections:
            return
        
        summary = self._compute_summary()
        
        print(f"\n{'='*50}")
        print("THESIS METRICS SESSION SUMMARY")
        print(f"{'='*50}")
        print(f"Total Detections: {summary['total_samples']}")
        print(f"Accuracy:         {summary['accuracy']:.1%}")
        print(f"Precision:        {summary['precision']:.1%}")
        print(f"Recall:           {summary['recall']:.1%}")
        print(f"F1 Score:         {summary['f1_score']:.3f}")
        cm = summary['confusion_matrix']
        print(f"\nConfusion Matrix:")
        print(f"  TP={cm['TP']}, TN={cm['TN']}, FP={cm['FP']}, FN={cm['FN']}")
        print(f"{'='*50}\n")


# ============================================================
# MAIN NODE CLASS
# ============================================================

class CalibratedPoseEstimationNode(Node):
    def __init__(self, mesh_files):
        super().__init__('pose_estimation_node')
        
        # ============ THESIS METRICS ============
        self.metrics = ThesisMetricsCollector(enabled=args.collect_metrics)
        
        # ROS
        self.image_sub = self.create_subscription(Image, '/camera/camera/color/image_raw', self.image_callback, 10)
        self.depth_sub = self.create_subscription(Image, '/camera/camera/aligned_depth_to_color/image_raw', self.depth_callback, 10)
        self.info_sub = self.create_subscription(CameraInfo, '/camera/camera/color/camera_info', self.camera_info_callback, 10)
        self.detected_objects_pub = self.create_publisher(Detection3DArray, '/pose_estimation/detected_objects', 10)
        self.anomaly_result_pub = self.create_publisher(String, '/anomaly_detection/result', 10)
        
        self.robot_ready_sub = self.create_subscription(Bool, '/robot/ready_for_detection', self.robot_ready_callback, 10)
        
        # ============ ROBOT-ASSISTED CALIBRATION PUBLISHERS ============
        # Publisher for calibration waypoints (robot moves to these positions)
        self.calibration_waypoint_pub = self.create_publisher(String, '/calibration/waypoint', 10)
        # Subscriber for calibration waypoint reached confirmation
        self.calibration_waypoint_reached_sub = self.create_subscription(
            Bool, '/calibration/waypoint_reached', self.calibration_waypoint_reached_callback, 10
        )
        self.waiting_for_robot_position = False
        self.robot_at_calibration_position = False
        
        self.bridge = CvBridge()
        self.depth_image = None
        self.color_image = None
        self.cam_K = None
        
        # Load meshes
        self.mesh_files = mesh_files
        self.mesh_names = [os.path.splitext(os.path.basename(mf))[0] for mf in mesh_files]
        self.mesh_hashes = {}
        self.meshes = []
        self.bounds = []
        self.bboxes = []
        
        for mf, name in zip(mesh_files, self.mesh_names):
            try:
                mesh = trimesh.load(mf, force='mesh')
                self.meshes.append(mesh)
                bound = trimesh.bounds.oriented_bounds(mesh)
                self.bounds.append(bound)
                self.bboxes.append(np.stack([-bound[1]/2, bound[1]/2], axis=0).reshape(2, 3))
                self.mesh_hashes[name] = self._compute_mesh_hash(mesh)
            except Exception as e:
                self.get_logger().error(f"Failed to load mesh {mf}: {e}")
                raise
        
        # FP resources
        self.scorer = ScorePredictor()
        self.refiner = PoseRefinePredictor()
        self.glctx = dr.RasterizeCudaContext()
        self.seg_model = SAM("sam2.1_b.pt")
        
        # Calibration data
        self.calibration_data: Dict[str, dict] = {}
        self.configured_objects: Dict[str, dict] = {}
        
        if args.reset_calibration:
            self.get_logger().warn("Reset flag set - starting with fresh calibration")
            if os.path.exists(CALIBRATION_FILE):
                os.remove(CALIBRATION_FILE)
        else:
            self._load_calibration()
        
        # Tracker cache
        self.tracker_cache: Dict[str, dict] = {}
        self.tracker_last_used: Dict[str, float] = {}
        
        # Active tracker
        self.active_tracker = None
        self.current_quality = 0.0
        self.current_is_good = True
        self.cached_mask = None
        self.quality_history: List[float] = []
        self.anomaly_reason = ""
        
        # ============ CURRENT DETECTION STATS (for metrics) ============
        self.current_detection_stats: Dict = {}
        
        # Setup state
        self.setup_complete = False
        self.setup_phase = "SELECT"
        self.current_calibration = None
        self.calibration_frames = 0
        self.calibration_stats: List[dict] = []
        self.selected_mask = None
        self.mesh_selector_idx = 0
        self.detected_objects_in_view = []
        
        # ============ MULTI-VIEW CALIBRATION STATE ============
        self.calibration_view_count = 0
        self.calibration_total_views = args.calibration_views
        self.all_view_stats: List[List[dict]] = []  # Stats from all views
        self.waiting_for_reposition = False
        
        # Robot handshake
        self.robot_ready = False
        
        # Detection state
        self.frames_published = 0
        self.decision_frames = args.decision_frames
        self.quality_threshold = args.quality_threshold
        
        # Timeout tracking
        self.last_activity_time = time.time()
        
        # Stats
        self.stats = {'good': 0, 'defect': 0}
        
        # Detection image saving
        self.save_images = args.save_images
        self.last_detection_vis = None
        if self.save_images:
            self.detection_images_dir = Path(DETECTION_IMAGES_DIR)
            self.detection_images_dir.mkdir(exist_ok=True)
            self.get_logger().info(f"Detection image saving: ENABLED → {self.detection_images_dir}")
        
        # Retry tracking for unknown objects
        self.unknown_retry_count = 0
        self.last_retry_time = 0.0

        # ============ LEARNED INSPECTION (optional) ============
        self.li = self._init_learned_inspection() if (args.log_dataset or args.learned_model) else None
        
        self._log_startup()

    def _init_learned_inspection(self):
        """Dataset logging and/or learned GOOD/DEFECT scoring (learned_inspection package).

        The node is usually copied into the FoundationPoseROS2 checkout, so the package is looked
        up in: --learned_path, $LEARNED_INSPECTION_PATH, next to the (real) file, then the usual
        clone locations of this repository.
        """
        here = os.path.dirname(os.path.realpath(__file__))
        candidates = [args.learned_path, os.environ.get('LEARNED_INSPECTION_PATH', ''),
                      os.path.dirname(here), here,
                      '~/xarm_ros2_ws', '~/Documents/xarm_ros2_ws']
        root = next((os.path.expanduser(c) for c in candidates
                     if c and os.path.isdir(os.path.join(os.path.expanduser(c), 'learned_inspection'))), None)
        if root is None:
            raise RuntimeError("learned_inspection/ not found: pass --learned_path <repo root> "
                               "or set LEARNED_INSPECTION_PATH (e.g. ~/Documents/xarm_ros2_ws)")
        if root not in sys.path:
            sys.path.append(root)
        self.get_logger().info(f"[learned] using learned_inspection from {root}")
        from learned_inspection.node_hooks import NodeHooks
        return NodeHooks(log_dir=args.log_dataset, log_label=args.log_label, log_every=args.log_every,
                         model_dir=args.learned_model, decision=args.decision, device=args.learned_device,
                         log=self.get_logger().info)

    def _compute_mesh_hash(self, mesh) -> str:
        data = mesh.vertices.tobytes() + mesh.faces.tobytes()
        return hashlib.md5(data).hexdigest()[:8]

    def _log_startup(self):
        self.get_logger().info("=" * 60)
        self.get_logger().info("CALIBRATED POSE ESTIMATION WITH MULTI-VIEW CALIBRATION")
        self.get_logger().info(f"Calibration views: {args.calibration_views}")
        self.get_logger().info(f"Frames per view: {args.setup_frames}")
        self.get_logger().info(f"Metrics collection: {'ENABLED' if args.collect_metrics else 'DISABLED'}")
        self.get_logger().info(f"Detection image saving: {'ENABLED → ' + DETECTION_IMAGES_DIR if args.save_images else 'DISABLED'}")
        self.get_logger().info(f"Robot-assisted calibration: {'ENABLED' if ROBOT_ASSISTED_CALIBRATION else 'DISABLED'}")
        if ROBOT_ASSISTED_CALIBRATION:
            self.get_logger().info(f"  Calibration waypoints: {len(CALIBRATION_WAYPOINTS)} positions")
        self.get_logger().info(f"Calibration file: {CALIBRATION_FILE}")
        self.get_logger().info(f"Quality threshold: {self.quality_threshold}")
        self.get_logger().info(f"Meshes: {', '.join(self.mesh_names)}")
        self.get_logger().info("=" * 60)
        
        if self.calibration_data:
            self.get_logger().info("Loaded calibration for:")
            for name, data in self.calibration_data.items():
                views = data.get('calibration_views', 1)
                self.get_logger().info(f"  {name}: IQR={data.get('depth_iqr', 0)*1000:.1f}mm ({views} views)")
        else:
            self.get_logger().info("No calibration loaded - setup required")
        self.get_logger().info("=" * 60)

    # ==================== CALIBRATION FILE I/O ====================
    
    def _load_calibration(self):
        if not os.path.exists(CALIBRATION_FILE):
            return
            
        try:
            with open(CALIBRATION_FILE, 'r') as f:
                data = json.load(f)
            
            if 'calibration' not in data:
                return
            
            loaded_count = 0
            
            for name, cal_data in data.get('calibration', {}).items():
                mesh_idx = None
                for i, mesh_name in enumerate(self.mesh_names):
                    if mesh_name.lower() == name.lower():
                        mesh_idx = i
                        break
                
                if mesh_idx is None:
                    continue
                
                required_fields = ['depth_iqr', 'solidity', 'class_id']
                if not all(field in cal_data for field in required_fields):
                    continue
                
                self.calibration_data[name] = cal_data
                
                to_origin = cal_data.get('to_origin', np.eye(4).tolist())
                if isinstance(to_origin, list):
                    to_origin = np.array(to_origin)
                
                self.configured_objects[name] = {
                    'mesh_idx': mesh_idx,
                    'to_origin': to_origin,
                    'class_id': cal_data.get('class_id', len(self.configured_objects) + 1),
                }
                loaded_count += 1
            
            self.get_logger().info(f"Loaded {loaded_count} calibration(s)")
            
            if self.configured_objects and not args.add_objects:
                self.setup_complete = True
                self.robot_ready = True
                self.last_activity_time = time.time()
                
        except Exception as e:
            self.get_logger().error(f"Failed to load calibration: {e}")
    
    def _save_calibration(self):
        try:
            save_data = {
                'calibration': {},
                'metadata': {
                    'quality_threshold': self.quality_threshold,
                    'tolerance_ratio': TOLERANCE_RATIO,
                    'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                    'version': '2.2-enhanced-defect',
                }
            }
            
            for name, cal_data in self.calibration_data.items():
                save_data['calibration'][name] = {
                    # Original metrics
                    'depth_iqr': float(cal_data.get('depth_iqr', 0)),
                    'depth_iqr_range': float(cal_data.get('depth_iqr_range', 0)),
                    'depth_std': float(cal_data.get('depth_std', 0)),
                    'depth_range': float(cal_data.get('depth_range', 0)),
                    'center_edge_diff': float(cal_data.get('center_edge_diff', 0)),
                    'center_edge_range': float(cal_data.get('center_edge_range', 0)),
                    'solidity': float(cal_data.get('solidity', 0)),
                    'solidity_range': float(cal_data.get('solidity_range', 0)),
                    'circularity': float(cal_data.get('circularity', 0)),
                    'aspect_ratio': float(cal_data.get('aspect_ratio', 0)),
                    'void_ratio': float(cal_data.get('void_ratio', 0)),
                    'void_ratio_range': float(cal_data.get('void_ratio_range', 0)),
                    'class_id': int(cal_data.get('class_id', 0)),
                    'calibration_views': int(cal_data.get('calibration_views', 1)),
                    
                    # NEW: Convexity defect metrics (for corner cutouts)
                    'convexity_defect_count': float(cal_data.get('convexity_defect_count', 0)),
                    'convexity_defect_count_range': float(cal_data.get('convexity_defect_count_range', 0)),
                    'convexity_max_depth': float(cal_data.get('convexity_max_depth', 0)),
                    'convexity_max_depth_range': float(cal_data.get('convexity_max_depth_range', 0)),
                    'convexity_defect_ratio': float(cal_data.get('convexity_defect_ratio', 0)),
                    'convexity_defect_ratio_range': float(cal_data.get('convexity_defect_ratio_range', 0)),
                    
                    # NEW: Corner analysis metrics
                    'corner_deficit': float(cal_data.get('corner_deficit', 0)),
                    'corner_deficit_range': float(cal_data.get('corner_deficit_range', 0)),
                    'corner_score': float(cal_data.get('corner_score', 1.0)),
                    'corner_score_range': float(cal_data.get('corner_score_range', 0)),
                    
                    # NEW: Inner hole metrics
                    'inner_hole_count': float(cal_data.get('inner_hole_count', 0)),
                    'inner_hole_count_range': float(cal_data.get('inner_hole_count_range', 0)),
                    'inner_hole_ratio': float(cal_data.get('inner_hole_ratio', 0)),
                    'inner_hole_ratio_range': float(cal_data.get('inner_hole_ratio_range', 0)),
                    
                    'to_origin': cal_data.get('to_origin', np.eye(4)).tolist() 
                        if isinstance(cal_data.get('to_origin'), np.ndarray) 
                        else cal_data.get('to_origin', np.eye(4).tolist()),
                }
            
            temp_file = CALIBRATION_FILE + '.tmp'
            with open(temp_file, 'w') as f:
                json.dump(save_data, f, indent=2)
            os.replace(temp_file, CALIBRATION_FILE)
            
        except Exception as e:
            self.get_logger().error(f"Failed to save calibration: {e}")

    # ==================== STATISTICS COMPUTATION ====================
    
    def _compute_depth_statistics(self, depth, mask) -> Optional[dict]:
        stats = {}
        
        masked_depth = depth.copy()
        masked_depth[mask == 0] = 0
        valid_depths = masked_depth[masked_depth > 0]
        
        if len(valid_depths) < 50:
            return None
        
        stats['depth_min'] = float(np.min(valid_depths))
        stats['depth_max'] = float(np.max(valid_depths))
        stats['depth_median'] = float(np.median(valid_depths))
        stats['depth_std'] = float(np.std(valid_depths))
        stats['depth_range'] = float(np.ptp(valid_depths))
        
        p25 = np.percentile(valid_depths, 25)
        p75 = np.percentile(valid_depths, 75)
        stats['depth_iqr'] = float(p75 - p25)
        
        stats['center_edge_diff'] = self._compute_center_edge_diff(depth, mask)
        stats['solidity'] = self._compute_solidity(mask)
        stats['circularity'], stats['aspect_ratio'] = self._compute_shape_metrics(mask)
        stats['void_ratio'] = self._compute_void_ratio(depth, mask, valid_depths)
        
        # ============ ENHANCED DEFECT METRICS ============
        # Convexity defects (for corner cutouts)
        convexity = self._compute_convexity_defects(mask)
        stats['convexity_defect_count'] = convexity['defect_count']
        stats['convexity_max_depth'] = convexity['max_defect_depth']
        stats['convexity_defect_ratio'] = convexity['defect_ratio']
        
        # Corner analysis (for missing corners)
        corners = self._compute_corner_analysis(mask)
        stats['corner_deficit'] = corners['corner_deficit']
        stats['corner_score'] = corners['corner_score']
        
        # Inner hole detection (for through-holes)
        holes = self._compute_inner_hole_metrics(mask)
        stats['inner_hole_count'] = holes['hole_count']
        stats['inner_hole_ratio'] = holes['hole_area_ratio']
        stats['inner_hole_circularity'] = holes['hole_circularity']
        
        return stats
    
    def _compute_center_edge_diff(self, depth, mask) -> float:
        coords = np.where(mask > 0)
        if len(coords[0]) == 0:
            return 0.0
        
        y_min, y_max = np.min(coords[0]), np.max(coords[0])
        x_min, x_max = np.min(coords[1]), np.max(coords[1])
        
        cy = (y_min + y_max) // 2
        cx = (x_min + x_max) // 2
        h = max(1, (y_max - y_min) // 4)
        w = max(1, (x_max - x_min) // 4)
        
        center_mask = np.zeros_like(mask)
        center_mask[max(0, cy-h):cy+h, max(0, cx-w):cx+w] = 255
        center_mask = center_mask & mask
        
        edge_mask = mask.copy()
        edge_mask[max(0, cy-h):cy+h, max(0, cx-w):cx+w] = 0
        
        center_depths = depth[center_mask > 0]
        edge_depths = depth[edge_mask > 0]
        
        center_depths = center_depths[center_depths > 0]
        edge_depths = edge_depths[edge_depths > 0]
        
        if len(center_depths) < 10 or len(edge_depths) < 10:
            return 0.0
        
        return (np.median(center_depths) - np.median(edge_depths)) * 1000
    
    def _compute_solidity(self, mask) -> float:
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return 1.0
        
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        
        if area < 100:
            return 1.0
        
        hull = cv2.convexHull(largest)
        hull_area = cv2.contourArea(hull)
        
        if hull_area == 0:
            return 1.0
        
        solidity = area / hull_area
        
        total_mask_pixels = np.sum(mask > 0)
        if hierarchy is not None and len(contours) > 1:
            hole_pixels = 0
            for i, (cnt, h) in enumerate(zip(contours, hierarchy[0])):
                if h[3] >= 0:
                    hole_pixels += cv2.contourArea(cnt)
            
            if total_mask_pixels > 0 and hole_pixels > 50:
                hole_ratio = hole_pixels / total_mask_pixels
                solidity = solidity * (1.0 - hole_ratio)
        
        return float(np.clip(solidity, 0, 1))
    
    def _compute_shape_metrics(self, mask) -> Tuple[float, float]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return 0.0, 1.0
        
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        perimeter = cv2.arcLength(largest, True)
        
        if area < 100 or perimeter < 1:
            return 0.0, 1.0
        
        circularity = (4 * np.pi * area) / (perimeter ** 2)
        
        x, y, w, h = cv2.boundingRect(largest)
        aspect_ratio = max(w, h) / max(1, min(w, h))
        
        return float(np.clip(circularity, 0, 1)), float(aspect_ratio)
    
    def _compute_void_ratio(self, depth, mask, valid_depths) -> float:
        if len(valid_depths) < 40:
            return 0.0
        
        surface_depth = np.percentile(valid_depths, 30)
        deep_threshold = surface_depth + 0.040
        
        depth_masked = depth.copy()
        depth_masked[mask == 0] = 0
        
        deep_mask = (depth_masked > deep_threshold) & (mask > 0)
        total_pixels = np.sum(mask > 0)
        
        if total_pixels == 0:
            return 0.0
        
        void_ratio = np.sum(deep_mask) / total_pixels
        
        if void_ratio > 0.02:
            deep_uint8 = deep_mask.astype(np.uint8) * 255
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(deep_uint8, connectivity=8)
            
            significant_void_pixels = 0
            for i in range(1, num_labels):
                area = stats[i, cv2.CC_STAT_AREA]
                if area > 100:
                    significant_void_pixels += area
            
            void_ratio = significant_void_pixels / total_pixels
        
        return float(np.clip(void_ratio, 0, 1))

    # ==================== ENHANCED DEFECT DETECTION ====================
    
    def _compute_convexity_defects(self, mask) -> dict:
        """
        CONVEXITY DEFECT DETECTION - for corner cutouts
        ================================================
        Measures gaps between the contour and its convex hull.
        
        Corner cutouts create large convexity defects where the contour
        deviates significantly from the convex hull.
        
        Returns:
            dict with:
            - defect_count: Number of significant convexity defects
            - max_defect_depth: Maximum depth of any defect (pixels)
            - total_defect_area: Approximate area of all defects
            - defect_ratio: Defect area / convex hull area
        """
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        result = {
            'defect_count': 0,
            'max_defect_depth': 0.0,
            'total_defect_area': 0.0,
            'defect_ratio': 0.0,
        }
        
        if not contours:
            return result
        
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        
        if area < 500:  # Too small to analyze
            return result
        
        # Compute convex hull with indices for defect detection
        hull_indices = cv2.convexHull(largest, returnPoints=False)
        
        if len(hull_indices) < 3:
            return result
        
        # Sort hull indices (required by convexityDefects)
        hull_indices = np.sort(hull_indices, axis=0)
        
        try:
            defects = cv2.convexityDefects(largest, hull_indices)
        except cv2.error:
            return result
        
        if defects is None:
            return result
        
        # Analyze defects
        significant_defects = []
        total_defect_area = 0.0
        max_depth = 0.0
        
        # Threshold: defect must be at least 5% of sqrt(area) to be significant
        # This scales with object size
        min_defect_depth = 0.05 * np.sqrt(area)
        
        for i in range(defects.shape[0]):
            start_idx, end_idx, far_idx, depth_fixed = defects[i, 0]
            # depth is in fixed-point format (multiply by 1/256)
            depth = depth_fixed / 256.0
            
            if depth > min_defect_depth:
                significant_defects.append({
                    'start': tuple(largest[start_idx][0]),
                    'end': tuple(largest[end_idx][0]),
                    'far': tuple(largest[far_idx][0]),
                    'depth': depth,
                })
                
                # Approximate defect area as triangle
                # Area = 0.5 * base * height
                start_pt = largest[start_idx][0]
                end_pt = largest[end_idx][0]
                base = np.linalg.norm(start_pt - end_pt)
                defect_area = 0.5 * base * depth
                total_defect_area += defect_area
                
                if depth > max_depth:
                    max_depth = depth
        
        # Compute hull area for ratio
        hull = cv2.convexHull(largest)
        hull_area = cv2.contourArea(hull)
        
        result['defect_count'] = len(significant_defects)
        result['max_defect_depth'] = float(max_depth)
        result['total_defect_area'] = float(total_defect_area)
        result['defect_ratio'] = float(total_defect_area / hull_area) if hull_area > 0 else 0.0
        
        return result

    def _compute_corner_analysis(self, mask) -> dict:
        """
        CORNER ANALYSIS - detects missing corners
        ==========================================
        For rectangular/cubic objects, analyzes if expected corners are present.
        
        Returns:
            dict with:
            - expected_corners: Number of corners expected (4 for rect/cube)
            - detected_corners: Number of corners actually detected
            - corner_deficit: expected - detected
            - corner_score: detected / expected (1.0 = all corners present)
        """
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        result = {
            'expected_corners': 4,
            'detected_corners': 4,
            'corner_deficit': 0,
            'corner_score': 1.0,
        }
        
        if not contours:
            return result
        
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        
        if area < 500:
            return result
        
        # Approximate contour to polygon
        epsilon = 0.02 * cv2.arcLength(largest, True)
        approx = cv2.approxPolyDP(largest, epsilon, True)
        
        # Use Harris corner detection for more robust corner counting
        mask_float = mask.astype(np.float32) / 255.0
        corners = cv2.cornerHarris(mask.astype(np.uint8), blockSize=5, ksize=3, k=0.04)
        
        # Threshold corners
        corner_threshold = 0.01 * corners.max()
        corner_mask = corners > corner_threshold
        
        # Dilate to merge nearby corners
        kernel = np.ones((5, 5), np.uint8)
        corner_mask = cv2.dilate(corner_mask.astype(np.uint8), kernel, iterations=2)
        
        # Count distinct corner regions
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(corner_mask, connectivity=8)
        
        # Filter by minimum size (noise removal)
        detected_corners = 0
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] > 10:
                detected_corners += 1
        
        # Also use polygon approximation as sanity check
        poly_corners = len(approx)
        
        # Use the more conservative estimate
        detected_corners = min(detected_corners, poly_corners)
        
        result['detected_corners'] = detected_corners
        result['corner_deficit'] = max(0, 4 - detected_corners)
        result['corner_score'] = min(1.0, detected_corners / 4.0)
        
        return result

    def _compute_inner_hole_metrics(self, mask) -> dict:
        """
        INNER HOLE DETECTION - for through-holes in objects
        ====================================================
        Detects holes (internal contours) within the mask.
        
        Returns:
            dict with:
            - hole_count: Number of internal holes detected
            - total_hole_area: Total area of all holes
            - hole_area_ratio: Hole area / total mask area
            - largest_hole_area: Area of the largest hole
            - hole_circularity: Circularity of largest hole (1.0 = perfect circle)
        """
        # Use RETR_TREE to get hierarchy (parent-child relationships)
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        result = {
            'hole_count': 0,
            'total_hole_area': 0.0,
            'hole_area_ratio': 0.0,
            'largest_hole_area': 0.0,
            'hole_circularity': 0.0,
        }
        
        if not contours or hierarchy is None:
            return result
        
        total_mask_area = np.sum(mask > 0)
        if total_mask_area == 0:
            return result
        
        # Find inner contours (children of outer contour)
        # hierarchy[i] = [next, prev, child, parent]
        holes = []
        for i, (cnt, h) in enumerate(zip(contours, hierarchy[0])):
            # h[3] >= 0 means this contour has a parent (it's an inner contour / hole)
            if h[3] >= 0:
                hole_area = cv2.contourArea(cnt)
                if hole_area > 50:  # Minimum hole size
                    perimeter = cv2.arcLength(cnt, True)
                    circularity = (4 * np.pi * hole_area) / (perimeter ** 2) if perimeter > 0 else 0
                    holes.append({
                        'area': hole_area,
                        'circularity': circularity,
                        'contour': cnt,
                    })
        
        if not holes:
            return result
        
        total_hole_area = sum(h['area'] for h in holes)
        largest_hole = max(holes, key=lambda h: h['area'])
        
        result['hole_count'] = len(holes)
        result['total_hole_area'] = float(total_hole_area)
        result['hole_area_ratio'] = float(total_hole_area / total_mask_area)
        result['largest_hole_area'] = float(largest_hole['area'])
        result['hole_circularity'] = float(largest_hole['circularity'])
        
        return result

    # ==================== ROS CALLBACKS ====================

    def robot_ready_callback(self, msg):
        if msg.data:
            self.get_logger().info("=" * 40)
            self.get_logger().info("ROBOT READY - Resetting for new object")
            self.get_logger().info("=" * 40)
            
            self.robot_ready = True
            self.frames_published = 0
            self.active_tracker = None
            self.current_quality = 0.0
            self.current_is_good = True
            self.cached_mask = None
            self.quality_history = []
            self.anomaly_reason = ""
            self.current_detection_stats = {}
            self.last_activity_time = time.time()
            
            # ============ START METRICS TIMER ============
            self.metrics.start_cycle_timer()

    def calibration_waypoint_reached_callback(self, msg):
        """Called when robot reaches a calibration waypoint position."""
        if msg.data:
            self.get_logger().info("Robot reached calibration waypoint")
            self.robot_at_calibration_position = True
            self.waiting_for_robot_position = False

    def _send_calibration_waypoint(self, waypoint_idx: int):
        """Send calibration waypoint to robot for positioning."""
        if waypoint_idx >= len(CALIBRATION_WAYPOINTS):
            return False
        
        waypoint = CALIBRATION_WAYPOINTS[waypoint_idx]
        msg = String()
        msg.data = json.dumps({
            'command': 'calibration_position',
            'waypoint_idx': waypoint_idx,
            'offset_x': waypoint[0],
            'offset_y': waypoint[1],
            'offset_z': waypoint[2],
            'total_waypoints': len(CALIBRATION_WAYPOINTS),
        })
        self.calibration_waypoint_pub.publish(msg)
        
        self.get_logger().info(f"Sent calibration waypoint {waypoint_idx + 1}/{len(CALIBRATION_WAYPOINTS)}: "
                               f"offset=({waypoint[0]:.3f}, {waypoint[1]:.3f}, {waypoint[2]:.3f})m")
        
        self.waiting_for_robot_position = True
        self.robot_at_calibration_position = False
        return True

    def image_callback(self, msg):
        self.color_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')

    def depth_callback(self, msg):
        try:
            depth_raw = self.bridge.imgmsg_to_cv2(msg, desired_encoding='16UC1')
            self.depth_image = depth_raw.astype(np.float32)
        except Exception as e:
            self.get_logger().error(f"Depth conversion error: {e}")
            return
            
        if self.color_image is not None and self.cam_K is not None:
            self.process_images()

    def camera_info_callback(self, msg):
        if self.cam_K is None:
            self.cam_K = np.array(msg.k).reshape(3, 3)

    def process_images(self):
        if self.depth_image is None or self.color_image is None or self.cam_K is None:
            return

        color = np.array(self.color_image)
        
        depth = np.array(self.depth_image).astype(np.float32)
        if np.max(depth) > 10:
            depth = depth / 1000.0
        
        depth[(depth < 0.1) | (depth >= np.inf)] = 0
        H, W = color.shape[:2]

        if not self.setup_complete:
            self._run_setup(color, depth, H, W)
        else:
            self._run_detection(color, depth, H, W)

    # ==================== SETUP WITH MULTI-VIEW ====================
    
    def _run_setup(self, color, depth, H, W):
        if self.setup_phase == "SELECT":
            self._setup_select(color, depth, H, W)
        elif self.setup_phase == "CALIBRATE":
            self._setup_calibrate(color, depth, H, W)
        elif self.setup_phase == "REPOSITION":
            self._setup_reposition(color, depth, H, W)
        elif self.setup_phase == "ROBOT_REPOSITION":
            self._setup_robot_reposition(color, depth, H, W)

    def _setup_select(self, color, depth, H, W):
        vis = color.copy()
        
        if ROI['enabled']:
            cv2.rectangle(vis, (ROI['x_min'], ROI['y_min']), (ROI['x_max'], ROI['y_max']), (255, 255, 0), 2)
        
        res = self.seg_model.predict(color)[0]
        self.detected_objects_in_view = []
        
        total_pixels = H * W
        max_mask_ratio = 0.25  # Max 25% of image - filters out background
        min_mask_ratio = 0.002  # Min size to be valid object
        
        if res:
            for r in res:
                for c in r:
                    mask = np.zeros((H, W), np.uint8)
                    contour = np.array(c.masks.xy[0]).astype(np.int32).reshape(-1, 1, 2)
                    cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
                    
                    # SIZE FILTER - reject background and tiny objects
                    area = np.sum(mask > 0)
                    area_ratio = area / total_pixels
                    if area_ratio > max_mask_ratio or area_ratio < min_mask_ratio:
                        continue  # Skip background or noise
                    
                    moments = cv2.moments(mask)
                    if moments["m00"] > 0:
                        cx = moments["m10"] / moments["m00"]
                        cy = moments["m01"] / moments["m00"]
                        
                        if ROI['enabled']:
                            if cx < ROI['x_min'] or cx > ROI['x_max'] or cy < ROI['y_min'] or cy > ROI['y_max']:
                                continue
                        
                        self.detected_objects_in_view.append({'mask': mask, 'contour': contour, 'area': area})
                        cv2.drawContours(vis, [contour], -1, (0, 255, 0), 2)
        
        cv2.putText(vis, "CALIBRATION: Click a GOOD (solid) reference object", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(vis, f"Multi-view calibration: {self.calibration_total_views} views", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        if self.configured_objects:
            cv2.putText(vis, f"Calibrated: {', '.join(self.configured_objects.keys())}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
            cv2.putText(vis, "Press 'c' to START DETECTION", (10, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        
        cv2.imshow('Setup', vis[..., ::-1])
        cv2.setMouseCallback('Setup', self._on_click)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('c') and self.configured_objects:
            self.setup_complete = True
            self.robot_ready = True
            self.last_activity_time = time.time()
            cv2.destroyAllWindows()
            self.get_logger().info("CALIBRATION COMPLETE - Starting detection")
            self.metrics.start_cycle_timer()  # Start first cycle

    def _on_click(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        
        # Handle reposition click - ANY click continues (we'll auto-find best mask)
        if self.setup_phase == "REPOSITION":
            # First try: clicked directly on an object
            clicked_mask = None
            for obj in self.detected_objects_in_view:
                if obj['mask'][y, x] == 255:
                    clicked_mask = obj['mask'].copy()
                    break
            
            # Second try: if no direct click, use the largest filtered object
            if clicked_mask is None and self.detected_objects_in_view:
                # Objects are already filtered (no background), so largest is safe
                best_obj = max(self.detected_objects_in_view, 
                              key=lambda o: o.get('area', np.sum(o['mask'] > 0)))
                clicked_mask = best_obj['mask'].copy()
                self.get_logger().info("Auto-selected largest detected object")
            
            if clicked_mask is not None:
                self.selected_mask = clicked_mask
                self.current_calibration['mask'] = self.selected_mask
                self.current_calibration['pose_est'].is_register = False  # Reset for new view
                self.calibration_frames = 0
                self.calibration_stats = []
                self.waiting_for_reposition = False
                self.setup_phase = "CALIBRATE"
                self.get_logger().info(f"View {self.calibration_view_count + 1}/{self.calibration_total_views}: Starting capture...")
            else:
                self.get_logger().warn("No object detected! Reposition object and try again.")
            return
        
        # Handle initial selection click
        for obj in self.detected_objects_in_view:
            if obj['mask'][y, x] == 255:
                self.selected_mask = obj['mask'].copy()
                self._show_mesh_selector()
                break

    def _show_mesh_selector(self):
        self.mesh_selector_idx = 0
        
        while True:
            disp = np.zeros((300, 400, 3), np.uint8)
            cv2.putText(disp, "SELECT MESH (W/S + ENTER)", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            y = 80
            for i, name in enumerate(self.mesh_names):
                if name in self.configured_objects:
                    col, txt = (80, 80, 80), f"[CALIBRATED] {name}"
                elif i == self.mesh_selector_idx:
                    col, txt = (0, 255, 0), f">>> {name}"
                else:
                    col, txt = (200, 200, 200), f"    {name}"
                cv2.putText(disp, txt, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
                y += 35
            
            cv2.imshow('Mesh', disp)
            key = cv2.waitKey(0) & 0xFF
            
            if key in [ord('w'), 82]:
                self.mesh_selector_idx = max(0, self.mesh_selector_idx - 1)
            elif key in [ord('s'), 84]:
                self.mesh_selector_idx = min(len(self.mesh_names)-1, self.mesh_selector_idx + 1)
            elif key in [13, 32]:
                name = self.mesh_names[self.mesh_selector_idx]
                if name not in self.configured_objects:
                    cv2.destroyWindow('Mesh')
                    self._start_calibration(self.mesh_selector_idx)
                    return
            elif key == 27:
                cv2.destroyWindow('Mesh')
                self.selected_mask = None
                return

    def _start_calibration(self, mesh_idx):
        name = self.mesh_names[mesh_idx]
        mesh = self.meshes[mesh_idx]
        to_origin, _ = self.bounds[mesh_idx]
        
        pose_est = FoundationPose(
            model_pts=mesh.vertices.copy(),
            model_normals=mesh.vertex_normals.copy(),
            mesh=mesh,
            scorer=self.scorer,
            refiner=self.refiner,
            glctx=self.glctx
        )
        
        self.current_calibration = {
            'name': name,
            'mesh_idx': mesh_idx,
            'pose_est': pose_est,
            'to_origin': to_origin,
            'mask': self.selected_mask,
        }
        self.calibration_frames = 0
        self.calibration_stats = []
        self.calibration_view_count = 0
        self.all_view_stats = []
        self.setup_phase = "CALIBRATE"
        self.get_logger().info(f"Calibrating '{name}' - View 1/{self.calibration_total_views}...")

    def _setup_calibrate(self, color, depth, H, W):
        vis = color.copy()
        cal = self.current_calibration
        mask = cal['mask']
        
        overlay = np.zeros_like(color)
        overlay[mask > 0] = [0, 255, 0]
        vis = cv2.addWeighted(vis, 1.0, overlay, 0.3, 0)
        
        success = False
        try:
            if not cal['pose_est'].is_register:
                pose = cal['pose_est'].register(K=self.cam_K, rgb=color, depth=depth, ob_mask=mask, iteration=args.est_refine_iter)
            else:
                pose = cal['pose_est'].track_one(rgb=color, depth=depth, K=self.cam_K, iteration=args.track_refine_iter)
            
            if pose is not None:
                center_pose = pose @ np.linalg.inv(cal['to_origin'])
                bbox = self.bboxes[cal['mesh_idx']]
                vis = draw_posed_3d_box(self.cam_K, img=vis, ob_in_cam=center_pose, bbox=bbox)
                
                stats = self._compute_depth_statistics(depth, mask)
                if stats is not None:
                    self.calibration_stats.append(stats)
                    self.calibration_frames += 1
                    success = True
        except Exception as e:
            self.get_logger().warn(f"Calibration error: {e}")
        
        col = (0, 255, 0) if success else (0, 0, 255)
        view_info = f"View {self.calibration_view_count + 1}/{self.calibration_total_views}"
        cv2.putText(vis, f"CALIBRATING '{cal['name']}' ({view_info}): {self.calibration_frames}/{args.setup_frames}", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
        
        cv2.imshow('Setup', vis[..., ::-1])
        cv2.waitKey(1)
        
        if self.calibration_frames >= args.setup_frames:
            self._finish_view()

    def _finish_view(self):
        """Finish current view and either request reposition or complete calibration."""
        # Save stats from this view
        if self.calibration_stats:
            self.all_view_stats.append(self.calibration_stats.copy())
            self.get_logger().info(f"View {self.calibration_view_count + 1} captured: {len(self.calibration_stats)} frames")
        
        self.calibration_view_count += 1
        
        if self.calibration_view_count < self.calibration_total_views:
            # Need more views - request reposition
            if ROBOT_ASSISTED_CALIBRATION:
                # Robot moves to next calibration position automatically
                self.setup_phase = "ROBOT_REPOSITION"
                waypoint_idx = self.calibration_view_count  # Next waypoint
                self._send_calibration_waypoint(waypoint_idx)
                self.get_logger().info(f"Robot moving to calibration position {self.calibration_view_count + 1}/{self.calibration_total_views}")
            else:
                # Manual repositioning
                self.setup_phase = "REPOSITION"
                self.waiting_for_reposition = True
                self.get_logger().info(f"Please REPOSITION object for view {self.calibration_view_count + 1}/{self.calibration_total_views}")
        else:
            # All views collected - finish calibration
            # If robot-assisted, return to home position
            if ROBOT_ASSISTED_CALIBRATION:
                self._send_calibration_waypoint(0)  # Return to center/home
            self._finish_calibration()

    def _setup_reposition(self, color, depth, H, W):
        """Prompt user to reposition object and click again."""
        vis = color.copy()
        
        if ROI['enabled']:
            cv2.rectangle(vis, (ROI['x_min'], ROI['y_min']), (ROI['x_max'], ROI['y_max']), (255, 255, 0), 2)
        
        # Run segmentation to show current objects
        res = self.seg_model.predict(color)[0]
        self.detected_objects_in_view = []
        
        total_pixels = H * W
        max_mask_ratio = 0.25  # Max 25% of image - filters out background
        min_mask_ratio = 0.002  # Min size to be valid object
        
        if res:
            for r in res:
                for c in r:
                    mask = np.zeros((H, W), np.uint8)
                    contour = np.array(c.masks.xy[0]).astype(np.int32).reshape(-1, 1, 2)
                    cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
                    
                    # SIZE FILTER - reject background and tiny objects
                    area = np.sum(mask > 0)
                    area_ratio = area / total_pixels
                    if area_ratio > max_mask_ratio or area_ratio < min_mask_ratio:
                        continue  # Skip background or noise
                    
                    moments = cv2.moments(mask)
                    if moments["m00"] > 0:
                        cx = moments["m10"] / moments["m00"]
                        cy = moments["m01"] / moments["m00"]
                        
                        if ROI['enabled']:
                            if cx < ROI['x_min'] or cx > ROI['x_max'] or cy < ROI['y_min'] or cy > ROI['y_max']:
                                continue
                        
                        self.detected_objects_in_view.append({'mask': mask, 'contour': contour, 'area': area})
                        cv2.drawContours(vis, [contour], -1, (0, 255, 255), 2)  # Yellow for reposition
        
        cal = self.current_calibration
        
        # Display instructions
        cv2.putText(vis, f"REPOSITION '{cal['name']}' - Show different angle/corner", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(vis, f"View {self.calibration_view_count + 1}/{self.calibration_total_views}: SPACE or Click to continue", 
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(vis, "Rotate object ~90 degrees or change camera angle", 
                    (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(vis, f"Views completed: {self.calibration_view_count}/{self.calibration_total_views}", 
                    (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Show detected object count
        if self.detected_objects_in_view:
            cv2.putText(vis, f"Objects detected: {len(self.detected_objects_in_view)} (ready!)", 
                        (10, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        else:
            cv2.putText(vis, "No objects detected - reposition object", 
                        (10, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        # Show progress bar
        bar_width = 300
        bar_height = 20
        bar_x = 10
        bar_y = H - 40
        progress = self.calibration_view_count / self.calibration_total_views
        cv2.rectangle(vis, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (100, 100, 100), -1)
        cv2.rectangle(vis, (bar_x, bar_y), (bar_x + int(bar_width * progress), bar_y + bar_height), (0, 255, 0), -1)
        cv2.putText(vis, f"Calibration Progress: {self.calibration_view_count}/{self.calibration_total_views}", 
                    (bar_x, bar_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow('Setup', vis[..., ::-1])
        cv2.setMouseCallback('Setup', self._on_click)
        
        key = cv2.waitKey(1) & 0xFF
        # SPACE key to auto-continue with largest detected object (already filtered, so safe)
        if key == ord(' ') and self.detected_objects_in_view:
            best_obj = max(self.detected_objects_in_view, key=lambda o: o.get('area', np.sum(o['mask'] > 0)))
            self.selected_mask = best_obj['mask'].copy()
            self.current_calibration['mask'] = self.selected_mask
            self.current_calibration['pose_est'].is_register = False
            self.calibration_frames = 0
            self.calibration_stats = []
            self.waiting_for_reposition = False
            self.setup_phase = "CALIBRATE"
            self.get_logger().info(f"View {self.calibration_view_count + 1}/{self.calibration_total_views}: Starting capture (SPACE pressed)...")

    def _setup_robot_reposition(self, color, depth, H, W):
        """Wait for robot to reach calibration position, then auto-continue."""
        vis = color.copy()
        
        cal = self.current_calibration
        waypoint_idx = self.calibration_view_count
        
        # Show current view
        if ROI['enabled']:
            cv2.rectangle(vis, (ROI['x_min'], ROI['y_min']), (ROI['x_max'], ROI['y_max']), (255, 255, 0), 2)
        
        # Check if robot has reached position
        if self.robot_at_calibration_position:
            # Run segmentation to find object at new position
            res = self.seg_model.predict(color)[0]
            best_mask = self._get_best_mask(res, H, W)
            
            if best_mask is not None:
                # Found object - start capturing this view
                self.selected_mask = best_mask
                self.current_calibration['mask'] = self.selected_mask
                self.current_calibration['pose_est'].is_register = False
                self.calibration_frames = 0
                self.calibration_stats = []
                self.setup_phase = "CALIBRATE"
                self.get_logger().info(f"Robot at position - capturing view {self.calibration_view_count + 1}/{self.calibration_total_views}")
                return
            else:
                cv2.putText(vis, "Robot at position - searching for object...", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        else:
            # Show waiting status
            cv2.putText(vis, f"ROBOT MOVING to calibration position {waypoint_idx + 1}/{len(CALIBRATION_WAYPOINTS)}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            
            waypoint = CALIBRATION_WAYPOINTS[waypoint_idx] if waypoint_idx < len(CALIBRATION_WAYPOINTS) else (0, 0, 0)
            cv2.putText(vis, f"Offset: ({waypoint[0]*100:.1f}cm, {waypoint[1]*100:.1f}cm, {waypoint[2]*100:.1f}cm)", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        cv2.putText(vis, f"Calibrating: '{cal['name']}'", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Show progress bar
        bar_width = 300
        bar_height = 20
        bar_x = 10
        bar_y = H - 40
        progress = self.calibration_view_count / self.calibration_total_views
        cv2.rectangle(vis, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (100, 100, 100), -1)
        cv2.rectangle(vis, (bar_x, bar_y), (bar_x + int(bar_width * progress), bar_y + bar_height), (0, 255, 0), -1)
        cv2.putText(vis, f"Calibration Progress: {self.calibration_view_count}/{self.calibration_total_views} views", 
                    (bar_x, bar_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow('Setup', vis[..., ::-1])
        cv2.waitKey(1)

    def _finish_calibration(self):
        """Aggregate statistics from all views and save calibration."""
        cal = self.current_calibration
        class_id = len(self.configured_objects) + 1
        
        if not self.all_view_stats:
            self.get_logger().warn(f"No statistics collected for '{cal['name']}'")
            self._reset_calibration_state()
            return
        
        # Flatten all stats from all views
        all_stats = []
        for view_stats in self.all_view_stats:
            all_stats.extend(view_stats)
        
        if not all_stats:
            self.get_logger().warn(f"No valid statistics for '{cal['name']}'")
            self._reset_calibration_state()
            return
        
        # Compute aggregated statistics with ranges
        avg_stats = {}
        keys = all_stats[0].keys()
        
        # Keys that need range tracking for anomaly detection thresholds
        range_keys = [
            'depth_iqr', 'center_edge_diff', 'solidity', 'void_ratio',
            # NEW: Enhanced defect metrics
            'convexity_defect_count', 'convexity_max_depth', 'convexity_defect_ratio',
            'corner_deficit', 'corner_score',
            'inner_hole_count', 'inner_hole_ratio',
        ]
        
        for key in keys:
            values = [s.get(key) for s in all_stats if s.get(key) is not None]
            if values:
                avg_stats[key] = float(np.median(values))
                # Store range for key metrics (useful for tolerance adjustment)
                if key in range_keys:
                    avg_stats[f'{key}_range'] = float(np.ptp(values))
                    avg_stats[f'{key}_std'] = float(np.std(values))
        
        avg_stats['class_id'] = class_id
        avg_stats['to_origin'] = cal['to_origin']
        avg_stats['calibration_views'] = self.calibration_view_count
        avg_stats['total_frames'] = len(all_stats)
        
        self.calibration_data[cal['name']] = avg_stats
        
        # Log detailed summary
        self.get_logger().info("=" * 60)
        self.get_logger().info(f"CALIBRATION COMPLETE: '{cal['name']}'")
        self.get_logger().info(f"  Views captured: {self.calibration_view_count}")
        self.get_logger().info(f"  Total frames: {len(all_stats)}")
        self.get_logger().info("-" * 40)
        self.get_logger().info("  Original Metrics:")
        self.get_logger().info(f"    Depth IQR: {avg_stats.get('depth_iqr', 0)*1000:.2f}mm (range: {avg_stats.get('depth_iqr_range', 0)*1000:.2f}mm)")
        self.get_logger().info(f"    Solidity: {avg_stats.get('solidity', 0):.1%} (range: {avg_stats.get('solidity_range', 0):.1%})")
        self.get_logger().info(f"    Center-Edge: {avg_stats.get('center_edge_diff', 0):.2f}mm")
        self.get_logger().info(f"    Void Ratio: {avg_stats.get('void_ratio', 0):.1%}")
        self.get_logger().info("-" * 40)
        self.get_logger().info("  Enhanced Defect Metrics:")
        self.get_logger().info(f"    Convexity Defects: {avg_stats.get('convexity_defect_count', 0):.1f} (ratio: {avg_stats.get('convexity_defect_ratio', 0):.2%})")
        self.get_logger().info(f"    Corner Score: {avg_stats.get('corner_score', 1.0):.1%} (deficit: {avg_stats.get('corner_deficit', 0):.1f})")
        self.get_logger().info(f"    Inner Holes: {avg_stats.get('inner_hole_count', 0):.1f} (ratio: {avg_stats.get('inner_hole_ratio', 0):.2%})")
        self.get_logger().info("=" * 60)
        
        self.configured_objects[cal['name']] = {
            'mesh_idx': cal['mesh_idx'],
            'to_origin': cal['to_origin'],
            'class_id': class_id,
        }
        
        self._save_calibration()
        self._reset_calibration_state()
    
    def _reset_calibration_state(self):
        """Reset calibration state for next object."""
        self.setup_phase = "SELECT"
        self.current_calibration = None
        self.selected_mask = None
        self.calibration_stats = []
        self.calibration_frames = 0
        self.calibration_view_count = 0
        self.all_view_stats = []
        self.waiting_for_reposition = False

    # ==================== TRACKER CACHE ====================
    
    def _get_or_create_tracker(self, obj_name: str, config: dict) -> dict:
        now = time.time()
        
        stale_keys = [k for k, t in self.tracker_last_used.items() 
                      if now - t > TRACKER_REUSE_TIMEOUT * 2]
        for k in stale_keys:
            self.tracker_cache.pop(k, None)
            self.tracker_last_used.pop(k, None)
        
        if obj_name in self.tracker_cache:
            self.tracker_last_used[obj_name] = now
            return self.tracker_cache[obj_name]
        
        mesh_idx = config['mesh_idx']
        mesh = self.meshes[mesh_idx]
        
        pose_est = FoundationPose(
            model_pts=mesh.vertices.copy(),
            model_normals=mesh.vertex_normals.copy(),
            mesh=mesh,
            scorer=self.scorer,
            refiner=self.refiner,
            glctx=self.glctx
        )
        
        tracker = {
            'name': obj_name,
            'pose_est': pose_est,
            'mesh_idx': mesh_idx,
            'to_origin': config['to_origin'],
            'class_id': config['class_id'],
        }
        
        self.tracker_cache[obj_name] = tracker
        self.tracker_last_used[obj_name] = now
        
        return tracker

    # ==================== DETECTION ====================
    
    def _run_detection(self, color, depth, H, W):
        vis = color.copy()
        
        # Only show ROI when searching for new object (not during detection)
        show_roi = (self.cached_mask is None) and self.robot_ready
        if ROI['enabled'] and show_roi:
            cv2.rectangle(vis, (ROI['x_min'], ROI['y_min']), (ROI['x_max'], ROI['y_max']), (255, 255, 0), 2)
        
        elapsed = time.time() - self.last_activity_time
        if not self.robot_ready and elapsed > NO_OBJECT_TIMEOUT:
            self.robot_ready = True
            self.frames_published = 0
            self.active_tracker = None
            self.cached_mask = None
            self.quality_history = []
            self.last_activity_time = time.time()
            self.metrics.start_cycle_timer()
        
        if not self.robot_ready:
            cv2.putText(vis, f"Waiting for robot... ({elapsed:.0f}s)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            cv2.imshow('Detection', vis[..., ::-1])
            cv2.waitKey(1)
            return
        
        # ============ ENFORCE RETRY DELAY ============
        # If we're in a retry state, wait before trying again
        if self.unknown_retry_count > 0 and hasattr(self, 'last_retry_time'):
            time_since_retry = time.time() - self.last_retry_time
            if time_since_retry < UNKNOWN_RETRY_DELAY:
                remaining = UNKNOWN_RETRY_DELAY - time_since_retry
                cv2.putText(vis, f"Retry {self.unknown_retry_count}/{MAX_UNKNOWN_RETRIES} in {remaining:.1f}s...", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
                cv2.imshow('Detection', vis[..., ::-1])
                cv2.waitKey(1)
                return
        
        if self.cached_mask is None:
            res = self.seg_model.predict(color)[0]
            current_mask = self._get_best_mask(res, H, W)
            if current_mask is not None:
                self.cached_mask = current_mask
                self.last_activity_time = time.time()
                self.get_logger().info("Object detected - analyzing...")
                if self.li is not None:
                    self.li.begin()
            else:
                cv2.putText(vis, "Searching for object...", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
                cv2.imshow('Detection', vis[..., ::-1])
                cv2.waitKey(1)
                return
        
        current_mask = self.cached_mask
        
        if self.active_tracker is None:
            self._try_match_object(color, depth, current_mask)
        
        pose = None
        obj_name = "unknown"
        class_id = 99
        frame_quality = 0.0
        
        if self.active_tracker is not None:
            tracker = self.active_tracker
            try:
                if not tracker['pose_est'].is_register:
                    pose = tracker['pose_est'].register(K=self.cam_K, rgb=color, depth=depth, ob_mask=current_mask, iteration=args.est_refine_iter)
                else:
                    pose = tracker['pose_est'].track_one(rgb=color, depth=depth, K=self.cam_K, iteration=args.track_refine_iter)
                
                if pose is not None:
                    pose = pose @ np.linalg.inv(tracker['to_origin'])
                    obj_name = tracker['name']
                    class_id = tracker['class_id']
                    
                    frame_quality, reason = self._detect_anomaly_calibrated(depth, current_mask, obj_name)
                    self.quality_history.append(frame_quality)
                    self.anomaly_reason = reason

                    if self.li is not None:
                        try:
                            self.li.on_frame(color, depth, current_mask, self.cam_K, pose, obj_name,
                                             self.meshes[tracker['mesh_idx']], tracker['to_origin'],
                                             extra={'rule_quality': float(frame_quality), 'rule_reason': reason})
                        except Exception as e:
                            self.get_logger().warn(f"[learned] frame skipped: {e}")
                    
                    bbox = self.bboxes[tracker['mesh_idx']]
                    vis = draw_posed_3d_box(self.cam_K, img=vis, ob_in_cam=pose, bbox=bbox)
                    vis = draw_xyz_axis(vis, ob_in_cam=pose, scale=0.1, K=self.cam_K, thickness=3, transparency=0, is_input_rgb=True)
            except Exception as e:
                self.get_logger().warn(f"Tracking error: {e}")
        
        if pose is None:
            pose = self._compute_centroid_pose(depth, current_mask)
            frame_quality = 0.0
            self.quality_history.append(frame_quality)
            self.anomaly_reason = "No mesh match"
            obj_name = "unmatched"
            class_id = 99
        
        if pose is None:
            cv2.putText(vis, "Pose failed", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.imshow('Detection', vis[..., ::-1])
            cv2.waitKey(1)
            return
        
        if len(self.quality_history) >= MIN_QUALITY_SAMPLES:
            # CRITICAL FIX: Use MINIMUM, not median!
            # If ANY frame detected a defect (quality=0.3), the object is defective.
            # Median can miss defects if mask doesn't consistently capture the hole.
            self.current_quality = float(np.min(self.quality_history))
        elif self.quality_history:
            self.current_quality = float(np.min(self.quality_history))
        
        self.current_is_good = (self.current_quality >= self.quality_threshold)
        
        status = "GOOD" if self.current_is_good else "DEFECT"
        color_status = (0, 255, 0) if self.current_is_good else (0, 0, 255)
        
        overlay = np.zeros_like(vis)
        overlay[current_mask > 0] = color_status
        vis = cv2.addWeighted(vis, 1.0, overlay, 0.3, 0)
        
        self._publish_detection(pose, obj_name, self.current_quality)
        self.frames_published += 1
        self.last_activity_time = time.time()
        
        cv2.putText(vis, f"Frame {self.frames_published}/{self.decision_frames}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(vis, f"{status}: {obj_name}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_status, 2)
        # Show EXACT quality score (1.0=GOOD, 0.3=DEFECT) with threshold comparison
        quality_text = f"Quality: {self.current_quality:.2f} (threshold: {self.quality_threshold:.2f})"
        cv2.putText(vis, quality_text, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        # Show defect reason if any
        if self.anomaly_reason and self.anomaly_reason != "GOOD":
            cv2.putText(vis, f"Reason: {self.anomaly_reason}", (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 150, 255), 1)
        if self.li is not None and self.li.last_text:
            cv2.putText(vis, self.li.last_text, (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        # ============ SHOW BIN DESTINATION ============
        bin_text = ">>> GOOD BIN" if self.current_is_good else ">>> DEFECT BIN"
        bin_color = (0, 255, 0) if self.current_is_good else (0, 0, 255)
        # Draw bin destination with background for visibility
        (text_w, text_h), _ = cv2.getTextSize(bin_text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 3)
        cv2.rectangle(vis, (W - text_w - 20, 10), (W - 10, 20 + text_h + 10), bin_color, -1)
        cv2.putText(vis, bin_text, (W - text_w - 15, 15 + text_h), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
        
        if args.collect_metrics:
            cv2.putText(vis, "[METRICS] Press g=GOOD, d=DEFECT after decision", (10, H-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        # Store last annotated frame for image saving
        if self.save_images:
            self.last_detection_vis = vis.copy()
        
        if self.frames_published >= self.decision_frames:
            self._publish_final_decision()
            self.robot_ready = False
            self.frames_published = 0
            self.active_tracker = None
            self.cached_mask = None
            self.quality_history = []
        
        cv2.imshow('Detection', vis[..., ::-1])
        cv2.waitKey(1)

    def _try_match_object(self, color, depth, mask):
        """
        Match object to best mesh based on SHAPE DISTANCE, not quality.
        
        This ensures a defective cube matches to cube mesh (not cylinder)
        even if both register successfully.
        """
        candidates = []
        
        # Step 1: Find all shape-matching candidates with their distances
        for obj_name, config in self.configured_objects.items():
            shape_matches, distance = self._shape_matches_mesh(mask, obj_name)
            if shape_matches:
                candidates.append({
                    'name': obj_name,
                    'config': config,
                    'shape_distance': distance,
                })
        
        if not candidates:
            self.get_logger().warn(f"[MATCH FAILED] No shape candidates matched! Configured objects: {list(self.configured_objects.keys())}")
            self.current_is_good = False
            self.current_quality = 0.0
            return
        
        # Step 2: Sort by shape distance (lower = better match)
        candidates.sort(key=lambda c: c['shape_distance'])
        
        # Step 3: Try to register with best shape match first
        for candidate in candidates:
            obj_name = candidate['name']
            config = candidate['config']
            
            tracker = self._get_or_create_tracker(obj_name, config)
            tracker['pose_est'].is_register = False
            
            try:
                pose = tracker['pose_est'].register(
                    K=self.cam_K, rgb=color, depth=depth, 
                    ob_mask=mask, iteration=args.est_refine_iter
                )
                
                if pose is not None:
                    quality, reason = self._detect_anomaly_calibrated(depth, mask, obj_name)
                    
                    # Store stats for metrics
                    stats = self._compute_depth_statistics(depth, mask)
                    if stats:
                        self.current_detection_stats = stats
                        self.metrics.update_stats(stats)
                    
                    # Use this match (best shape distance that registered)
                    self.active_tracker = tracker
                    self.current_quality = quality
                    self.current_is_good = (quality >= self.quality_threshold)
                    
                    # Reset retry count on successful match
                    self.unknown_retry_count = 0
                    
                    self.get_logger().info(
                        f"[MATCH] {obj_name} (distance={candidate['shape_distance']:.3f})"
                    )
                    return
            except:
                continue
        
        # No successful registration
        self.get_logger().warn(f"[MATCH FAILED] {len(candidates)} candidates found but none registered successfully")
        self.current_is_good = False
        self.current_quality = 0.0

  

    def _detect_anomaly_calibrated(self, depth, mask, obj_name) -> Tuple[float, str]:
            """
            ENHANCED DEFECT DETECTION — CALIBRATION-TUNED THRESHOLDS
            =========================================================
            Six independent checks — ANY failure → DEFECT
            
            1. VOID RATIO    — through-holes via depth analysis
            2. SOLIDITY      — edge defects (notches, bites, chunks)
            3. DEPTH IQR/STD — surface irregularities / deep gouges
            4. CENTER-EDGE   — depth profile shift (dents, material removal)
            5. CONVEXITY     — corner cutouts (contour vs convex hull)
            6. INNER HOLES   — through-holes via contour hierarchy
            
            TUNING NOTES (tilted-view, robot-assisted 5-view calibration):
            ──────────────────────────────────────────────────────────────
            • Void cap is now RELATIVE to baseline (baseline + 10%) instead
              of absolute 0.12. Fixes critical bug where cylinder baseline
              (15.6%) exceeded the old absolute cap → always flagged DEFECT.
            • IQR floor tightened from 3.5× → 2.5× baseline (old was too loose,
              rectangle got 52mm threshold). Absolute floor 10mm → 8mm.
            • Depth-std multiplier tightened from 3.0× → 2.5×.
            • Center-edge diff check added — catches surface defects that
              change depth profile between object center and edges.
            • Solidity floor at 0.94, adaptive halfway to calibrated value.
            """
            ref = self.calibration_data.get(obj_name)
            if ref is None:
                return 0.5, "No calibration"
            
            current = self._compute_depth_statistics(depth, mask)
            if current is None:
                return 0.0, "Stats failed"
            
            # Store for metrics
            self.current_detection_stats = current
            self.metrics.update_stats(current)
            
            defect_reasons = []
            is_defect = False
            
            # ── Pull calibration baselines ──
            ref_void        = ref.get('void_ratio', 0)
            ref_void_range  = ref.get('void_ratio_range', 0.02)
            ref_sol         = ref.get('solidity', 1.0)
            ref_sol_range   = ref.get('solidity_range', 0.01)
            ref_iqr         = ref.get('depth_iqr', 0)
            ref_iqr_range   = ref.get('depth_iqr_range', 0.005)
            ref_depth_std   = ref.get('depth_std', 0.01)
            ref_center_edge = ref.get('center_edge_diff', 0.0)
            ref_center_edge_range = ref.get('center_edge_range', 0.0)
            
            ref_convex_defect       = ref.get('convexity_defect_ratio', 0.0)
            ref_convex_defect_range = ref.get('convexity_defect_ratio_range', 0.01)
            ref_hole_ratio          = ref.get('inner_hole_ratio', 0.0)
            ref_hole_ratio_range    = ref.get('inner_hole_ratio_range', 0.01)
            
            # ── Pull current measurements ──
            cur_void         = current.get('void_ratio', 0)
            cur_sol          = current.get('solidity', 1.0)
            cur_iqr          = current.get('depth_iqr', 0)
            cur_depth_std    = current.get('depth_std', 0)
            cur_center_edge  = current.get('center_edge_diff', 0.0)
            cur_convex_defect = current.get('convexity_defect_ratio', 0)
            cur_convex_count  = current.get('convexity_defect_count', 0)
            cur_convex_depth  = current.get('convexity_max_depth', 0)
            cur_hole_ratio    = current.get('inner_hole_ratio', 0)
            cur_hole_count    = current.get('inner_hole_count', 0)
            
            # ================================================================
            # CHECK 1: VOID RATIO (through-holes via depth)
            # ================================================================
            # FIX: Cap must be RELATIVE to baseline, not absolute.
            # Old bug: cylinder baseline (15.6%) > absolute cap (12%) → always defect.
            # New approach: cap = baseline + fixed headroom, ensuring threshold
            # is always ABOVE the baseline.
            effective_void_range = min(ref_void_range, max(ref_void * 0.5, 0.03))
            void_threshold = ref_void + effective_void_range * 2.0
            # Adaptive floor: at least 3% above baseline for low-void objects,
            # or 5% above baseline for high-void objects (cylinder).
            void_headroom = max(0.03, ref_void * 0.35)
            void_floor = ref_void + void_headroom
            void_threshold = max(void_threshold, void_floor)
            # Cap: no more than baseline + 10% absolute (prevents runaway)
            void_cap = ref_void + 0.10
            void_threshold = min(void_threshold, void_cap)
            
            if cur_void > void_threshold:
                is_defect = True
                defect_reasons.append(f"VOID({cur_void:.1%}>{void_threshold:.1%})")
            
            # ================================================================
            # CHECK 2: SOLIDITY (edge defects, notches)
            # ================================================================
            # ×2.0 on range.  Floor raised to 0.94 — all calibrated objects
            # sit above 0.986.
            sol_threshold = ref_sol - ref_sol_range * 2.0
            # Adaptive floor: halfway between 0.94 and calibrated value
            sol_floor = max(0.94, (ref_sol + 0.94) / 2.0)
            sol_threshold = max(sol_threshold, sol_floor)
            
            if cur_sol < sol_threshold:
                is_defect = True
                defect_reasons.append(f"SHAPE({cur_sol:.1%}<{sol_threshold:.1%})")
            
            # ================================================================
            # CHECK 3: DEPTH VARIANCE (surface irregularities)
            # ================================================================
            # Primary: IQR check with ×2.5 multiplier on range
            iqr_threshold = ref_iqr + ref_iqr_range * 2.5
            # Adaptive floor: at least 2.5× baseline or 8mm absolute
            # (tightened from 3.5× / 10mm — old values were too loose)
            iqr_floor = max(ref_iqr * 2.5, 0.008)
            iqr_threshold = max(iqr_threshold, iqr_floor)
            
            if cur_iqr > iqr_threshold:
                is_defect = True
                defect_reasons.append(f"DEPTH_VAR({cur_iqr*1000:.1f}>{iqr_threshold*1000:.1f}mm)")
            
            # Secondary: depth-std guard — catches high-frequency surface
            # damage that IQR alone might miss (tightened from 3.0× to 2.5×)
            std_threshold = max(ref_depth_std * 2.5, 0.015)
            if cur_depth_std > std_threshold:
                is_defect = True
                defect_reasons.append(f"DEPTH_STD({cur_depth_std*1000:.1f}>{std_threshold*1000:.1f}mm)")
            
            # ================================================================
            # CHECK 4: CENTER-EDGE DEPTH DIFFERENCE
            # ================================================================
            # Catches surface defects that change the depth profile between
            # center and edges (e.g., large dents, material removal).
            # Tilted views make this metric sensitive to gouges/protrusions.
            ce_deviation = abs(cur_center_edge - ref_center_edge)
            ce_range_margin = max(ref_center_edge_range * 2.5, 3.0)  # min 3mm deviation
            if ce_deviation > ce_range_margin:
                is_defect = True
                defect_reasons.append(f"CENTER_EDGE(dev={ce_deviation:.1f}mm>thr={ce_range_margin:.1f}mm)")
            
            # ================================================================
            # CHECK 5: CONVEXITY DEFECTS (corner cutouts)
            # ================================================================
            convex_threshold = ref_convex_defect + ref_convex_defect_range * 2.0
            convex_threshold = max(convex_threshold, 0.015)  # 1.5% floor
            
            # Deep-cut threshold
            convex_depth_threshold = 10.0
            
            if cur_convex_defect > convex_threshold:
                is_defect = True
                defect_reasons.append(f"CORNER_CUT({cur_convex_defect:.1%}>{convex_threshold:.1%})")
            elif cur_convex_count > 0 and cur_convex_depth > convex_depth_threshold:
                is_defect = True
                defect_reasons.append(f"DEEP_CUT(depth={cur_convex_depth:.0f}px)")
            
            # ================================================================
            # CHECK 6: INNER HOLES (through-holes via contour)
            # ================================================================
            hole_threshold = ref_hole_ratio + ref_hole_ratio_range * 2.0
            hole_threshold = max(hole_threshold, 0.015)  # 1.5% floor
            
            if cur_hole_ratio > hole_threshold:
                is_defect = True
                defect_reasons.append(f"HOLE({cur_hole_count}x,{cur_hole_ratio:.1%}>{hole_threshold:.1%})")
            elif cur_hole_count > 0 and ref_hole_ratio == 0:
                # Reference had zero holes — any hole is anomalous
                is_defect = True
                defect_reasons.append(f"UNEXPECTED_HOLE({cur_hole_count}x)")
            
            # ================================================================
            # FINAL DECISION
            # ================================================================
            if is_defect:
                reason = " + ".join(defect_reasons)
                quality = 0.3  # Clear defect signal
            else:
                reason = "GOOD"
                quality = 1.0
            
            # Log details for debugging
            self.get_logger().info(
                f"[ANOMALY] {obj_name}: "
                f"void={cur_void:.1%}(thr={void_threshold:.1%}) "
                f"sol={cur_sol:.1%}(thr={sol_threshold:.1%}) "
                f"iqr={cur_iqr*1000:.1f}mm(thr={iqr_threshold*1000:.1f}) "
                f"std={cur_depth_std*1000:.1f}mm(thr={std_threshold*1000:.1f}) "
                f"ce_diff={cur_center_edge:.1f}mm(ref={ref_center_edge:.1f}) "
                f"convex={cur_convex_defect:.1%}({cur_convex_count}d) "
                f"holes={cur_hole_ratio:.1%}({cur_hole_count}x) → {reason}"
            )
            
            return quality, reason

    def _shape_matches_mesh(self, mask, mesh_name) -> Tuple[bool, float]:
        """
        Match detected shape to mesh using CALIBRATED metrics comparison.
        
        Compares hull circularity and aspect ratio against calibrated baselines.
        Returns (matches, distance) where lower distance = better match.
        """
        # Get hull-based metrics (defect-resistant)
        hull_circ, hull_aspect = self._compute_hull_shape_metrics(mask)
        
        # Get calibrated values for this mesh
        ref = self.calibration_data.get(mesh_name)
        if not ref:
            self.get_logger().warn(f"[SHAPE] {mesh_name}: No calibration data!")
            return True, 0.5  # No calibration, allow with penalty
        
        ref_circ = ref.get('circularity', 0.5)
        ref_aspect = ref.get('aspect_ratio', 1.0)
        
        # Compute distance from calibration
        circ_diff = abs(hull_circ - ref_circ)
        aspect_diff = abs(hull_aspect - ref_aspect)
        
        # Weighted distance (circularity more important for round vs square)
        distance = circ_diff * 2.0 + aspect_diff * 0.5
        
        # USE CALIBRATED VALUES for shape matching (not hardcoded thresholds)
        mesh_lower = mesh_name.lower()
        
        is_cylinder = 'cylinder' in mesh_lower or 'sphere' in mesh_lower
        is_cube = 'cube' in mesh_lower or 'square' in mesh_lower
        is_rectangle = 'rectangle' in mesh_lower or 'rect' in mesh_lower
        
        # Get calibrated circularity for this specific object
        cal_circ = ref.get('circularity', 0.75)
        circ_tolerance = 0.15  # INCREASED: Allow ±15% deviation from calibrated value
        
        # DEBUG: Log shape metrics for every match attempt
        self.get_logger().info(
            f"[SHAPE DEBUG] {mesh_name}: detected_circ={hull_circ:.3f} cal_circ={cal_circ:.3f} "
            f"detected_aspect={hull_aspect:.2f} cal_aspect={ref_aspect:.2f} distance={distance:.3f}"
        )
        
        # Cylinder: circularity should be close to calibrated value (typically ~0.8-0.85)
        if is_cylinder:
            min_circ = max(0.65, cal_circ - circ_tolerance)  # RELAXED: 0.65 minimum
            self.get_logger().info(f"[SHAPE DEBUG] Cylinder check: hull_circ={hull_circ:.3f} >= min_circ={min_circ:.3f} ?")
            if hull_circ < min_circ:
                self.get_logger().warn(f"[SHAPE REJECT] {mesh_name}: hull_circ {hull_circ:.3f} < {min_circ:.3f}")
                return False, 1.0  # Not round enough
        
        # Cube: must NOT be very circular, and aspect ratio close to 1
        if is_cube:
            max_circ = min(0.90, cal_circ + circ_tolerance)  # RELAXED
            if hull_circ > max_circ:  # Too round = cylinder
                self.get_logger().warn(f"[SHAPE REJECT] {mesh_name}: hull_circ {hull_circ:.3f} > {max_circ:.3f} (too round)")
                return False, 1.0
            if hull_aspect > 1.6:  # RELAXED: Too elongated = rectangle
                self.get_logger().warn(f"[SHAPE REJECT] {mesh_name}: aspect {hull_aspect:.2f} > 1.6 (too elongated)")
                return False, 1.0
        
        # Rectangle: must be elongated (aspect > 1.3) - RELAXED from 1.4
        if is_rectangle:
            if hull_aspect < 1.3:
                self.get_logger().warn(f"[SHAPE REJECT] {mesh_name}: aspect {hull_aspect:.2f} < 1.3 (not elongated)")
                return False, 1.0  # Not elongated enough
        
        # Check if distance is acceptable - RELAXED threshold
        max_distance = 0.40  # RELAXED from 0.30
        if distance > max_distance:
            self.get_logger().warn(f"[SHAPE REJECT] {mesh_name}: distance {distance:.3f} > {max_distance:.3f}")
            return False, distance
        
        self.get_logger().info(f"[SHAPE MATCH] {mesh_name}: ACCEPTED (distance={distance:.3f})")
        return True, distance
    
    def _compute_hull_shape_metrics(self, mask) -> Tuple[float, float]:
        """
        Compute shape metrics on the CONVEX HULL of the mask.
        
        This is more robust to defects like corner cutouts because the
        convex hull "fills in" the missing parts.
        
        Returns:
            (circularity, aspect_ratio) of the convex hull
        """
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return 0.0, 1.0
        
        largest = max(contours, key=cv2.contourArea)
        
        # Get convex hull
        hull = cv2.convexHull(largest)
        hull_area = cv2.contourArea(hull)
        hull_perimeter = cv2.arcLength(hull, True)
        
        if hull_area < 100 or hull_perimeter < 1:
            return 0.0, 1.0
        
        # Circularity of hull
        hull_circularity = (4 * np.pi * hull_area) / (hull_perimeter ** 2)
        
        # Aspect ratio from bounding rect of hull
        x, y, w, h = cv2.boundingRect(hull)
        hull_aspect_ratio = max(w, h) / max(1, min(w, h))
        
        return float(np.clip(hull_circularity, 0, 1)), float(hull_aspect_ratio)

    def _compute_centroid_pose(self, depth, mask):
        moments = cv2.moments(mask)
        if moments["m00"] == 0:
            return None
        
        cx = int(moments["m10"] / moments["m00"])
        cy = int(moments["m01"] / moments["m00"])
        
        obj_depth = depth[mask > 0]
        obj_depth = obj_depth[obj_depth > 0]
        if len(obj_depth) == 0:
            return None
        
        z = float(np.median(obj_depth))
        fx, fy = self.cam_K[0, 0], self.cam_K[1, 1]
        cx_cam, cy_cam = self.cam_K[0, 2], self.cam_K[1, 2]
        
        pose = np.eye(4)
        pose[0, 3] = (cx - cx_cam) * z / fx
        pose[1, 3] = (cy - cy_cam) * z / fy
        pose[2, 3] = z
        return pose

    def _get_best_mask(self, res, H, W):
        if not res:
            return None
        
        best_mask = None
        best_score = 0
        
        total_pixels = H * W
        max_mask_ratio = 0.25
        min_mask_ratio = 0.002
        
        roi_x_min = ROI['x_min'] if ROI['enabled'] else 0
        roi_y_min = ROI['y_min'] if ROI['enabled'] else 0
        roi_x_max = ROI['x_max'] if ROI['enabled'] else W
        roi_y_max = ROI['y_max'] if ROI['enabled'] else H
        
        for r in res:
            for c in r:
                mask = np.zeros((H, W), np.uint8)
                contour = np.array(c.masks.xy[0]).astype(np.int32).reshape(-1, 1, 2)
                cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
                
                moments = cv2.moments(mask)
                if moments["m00"] == 0:
                    continue
                
                cx = moments["m10"] / moments["m00"]
                cy = moments["m01"] / moments["m00"]
                
                if cx < roi_x_min or cx > roi_x_max or cy < roi_y_min or cy > roi_y_max:
                    continue
                
                area = np.sum(mask > 0)
                area_ratio = area / total_pixels
                
                if area_ratio < min_mask_ratio or area_ratio > max_mask_ratio:
                    continue
                
                roi_cx = (roi_x_min + roi_x_max) / 2
                roi_cy = (roi_y_min + roi_y_max) / 2
                dist = np.sqrt((cx - roi_cx)**2 + (cy - roi_cy)**2)
                
                score = min(area_ratio / 0.05, 1.0) * 0.6 + max(0, 1 - dist/300) * 0.4
                
                if score > best_score:
                    best_score = score
                    best_mask = mask
        
        return best_mask

    def _publish_detection(self, pose, class_id, score):
        detections = Detection3DArray()
        detections.header.stamp = self.get_clock().now().to_msg()
        detections.header.frame_id = "camera_color_optical_frame"
        
        det = Detection3D()
        det.header = detections.header
        det.bbox.center.orientation.w = 1.0
        
        result = ObjectHypothesisWithPose()
        result.hypothesis.class_id = str(class_id)
        result.hypothesis.score = float(score)
        
        result.pose.pose.position.x = float(pose[0, 3])
        result.pose.pose.position.y = float(pose[1, 3])
        result.pose.pose.position.z = float(pose[2, 3])
        
        quat = R.from_matrix(pose[:3, :3]).as_quat()
        result.pose.pose.orientation.x = float(quat[0])
        result.pose.pose.orientation.y = float(quat[1])
        result.pose.pose.orientation.z = float(quat[2])
        result.pose.pose.orientation.w = float(quat[3])
        
        result.pose.covariance = [0.0] * 36
        
        det.results.append(result)
        detections.detections.append(det)
        self.detected_objects_pub.publish(detections)

    def _publish_final_decision(self):
        """Publish final decision and collect metrics with ground truth labeling."""
        obj_name = self.active_tracker['name'] if self.active_tracker else "unknown"
        
        # ============ HANDLE UNKNOWN OBJECTS WITH RETRY ============
        if obj_name == "unknown" or obj_name == "unmatched":
            self.unknown_retry_count += 1
            
            if self.unknown_retry_count < MAX_UNKNOWN_RETRIES:
                self.get_logger().warn("=" * 50)
                self.get_logger().warn(f"UNKNOWN OBJECT - RETRY {self.unknown_retry_count}/{MAX_UNKNOWN_RETRIES}")
                self.get_logger().warn(f"Waiting {UNKNOWN_RETRY_DELAY}s before retry...")
                self.get_logger().warn("=" * 50)
                
                # Reset detection state for retry (but keep robot_ready = True)
                self.frames_published = 0
                self.active_tracker = None
                self.cached_mask = None
                self.quality_history = []
                self.anomaly_reason = ""
                self.current_detection_stats = {}
                self.last_activity_time = time.time()
                self.last_retry_time = time.time()
                
                # Don't publish anything - just retry
                return
            else:
                self.get_logger().error("=" * 50)
                self.get_logger().error(f"UNKNOWN OBJECT - MAX RETRIES ({MAX_UNKNOWN_RETRIES}) EXCEEDED")
                self.get_logger().error("Treating as DEFECT and continuing...")
                self.get_logger().error("=" * 50)
                
                # Reset retry count for next object
                self.unknown_retry_count = 0
                
                # Force DEFECT classification for unknown objects
                self.current_is_good = False
                self.current_quality = 0.0
                self.anomaly_reason = "Unknown object after max retries"
        else:
            # Successful detection - reset retry count
            self.unknown_retry_count = 0

        # ============ LEARNED INSPECTION: combine with the rule checks ============
        li_info = None
        rule_status = "GOOD" if self.current_is_good else "DEFECT"
        if self.li is not None and obj_name not in ("unknown", "unmatched"):
            self.current_is_good, li_info = self.li.decide(
                self.current_is_good, self.current_quality, self.anomaly_reason, self.current_detection_stats)
            lr = li_info.get('learned')
            if lr is not None:
                self.anomaly_reason = (f"{self.anomaly_reason} | learned z={lr['score']:+.1f} "
                                       f"(thr {lr['threshold']:.1f}, rules={rule_status}, mode={li_info['decision_mode']})")
        
        if self.current_is_good:
            self.stats['good'] += 1
        else:
            self.stats['defect'] += 1
        
        status = "GOOD" if self.current_is_good else "DEFECT"
        
        result_msg = String()
        result_msg.data = json.dumps({
            'is_anomaly': not self.current_is_good,
            'class_name': obj_name,
            'quality': float(self.current_quality),
            'reason': self.anomaly_reason,
            'stats': self.stats,
            'learned': (li_info or {}).get('learned'),
            'rule_decision': rule_status,
        })
        self.anomaly_result_pub.publish(result_msg)
        
        self.get_logger().info("=" * 50)
        self.get_logger().info(f"DECISION: {status}")
        self.get_logger().info(f"  Object: {obj_name}")
        self.get_logger().info(f"  Quality: {self.current_quality:.3f}")
        self.get_logger().info(f"  Analysis: {self.anomaly_reason}")
        self.get_logger().info(f"  Stats: Good={self.stats['good']}, Defect={self.stats['defect']}")
        self.get_logger().info("=" * 50)
        
        # ============ SAVE DETECTION IMAGE ============
        if self.save_images and self.last_detection_vis is not None:
            try:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                filename = f"{timestamp}_{obj_name}_{status}_Q{self.current_quality:.2f}.png"
                filepath = self.detection_images_dir / filename
                # Convert RGB → BGR for cv2.imwrite
                cv2.imwrite(str(filepath), self.last_detection_vis[..., ::-1])
                self.get_logger().info(f"Saved detection image: {filepath}")
            except Exception as e:
                self.get_logger().warn(f"Failed to save detection image: {e}")
            self.last_detection_vis = None
        
        # ============ METRICS COLLECTION WITH GROUND TRUTH ============
        ground_truth = None  # stays None unless --collect_metrics is set (avoids UnboundLocalError)
        if args.collect_metrics or (self.li is not None and self.li.wants_label_prompt):
            self.get_logger().info("")
            self.get_logger().info(">>> GROUND TRUTH LABELING <<<")
            self.get_logger().info(f">>> System predicted: {status}")
            self.get_logger().info(">>> Press 'g' for GOOD, 'd' for DEFECT, 's' to skip (timeout in 10s):")
            
            start_time = time.time()
            input_timeout = 10.0  # Auto-skip after 10s for continuity
            ground_truth = None
            
            while ground_truth is None and (time.time() - start_time) < input_timeout:
                key = cv2.waitKey(1) & 0xFF  # Non-blocking
                if key == ord('g'):
                    ground_truth = "GOOD"
                elif key == ord('d'):
                    ground_truth = "DEFECT"
                elif key == ord('s'):
                    self.get_logger().info("Skipped this sample")
                    break
                elif key == ord('q'):
                    self.metrics.save_session()
                    self.metrics.print_summary()
                    raise KeyboardInterrupt("User requested quit")
                
                # Yield to ROS spin (short sleep to allow message processing)
                time.sleep(0.01)
            
            if ground_truth is None:
                self.get_logger().warn("Input timeout - skipping sample for continuity")

        if ground_truth:
            self.metrics.log_detection(
                object_name=obj_name,
                ground_truth=ground_truth,
                predicted=status,
                quality_score=self.current_quality,
                tracking_frames=self.decision_frames,
                pose_success=self.active_tracker is not None,
            )
            
            if len(self.metrics.detections) % 10 == 0:
                self.metrics.save_session()

        if self.li is not None:
            self.li.finish(ground_truth, info={'object': obj_name, 'rule_status': rule_status,
                                               'final_status': status})

    def shutdown(self):
        """Clean shutdown with metrics saving."""
        if args.collect_metrics:
            self.metrics.save_session()
            self.metrics.print_summary()


def main(args_ros=None):
    source_directory = "demo_data"
    file_paths = glob.glob(os.path.join(source_directory, '**', '*.obj'), recursive=True) + \
                 glob.glob(os.path.join(source_directory, '**', '*.stl'), recursive=True) + \
                 glob.glob(os.path.join(source_directory, '**', '*.STL'), recursive=True)

    if not file_paths:
        print("ERROR: No mesh files in demo_data/")
        return

    rclpy.init(args=args_ros)
    node = CalibratedPoseEstimationNode(file_paths)
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()