"""Simulated wrist RGB-D camera and a ground-truth stand-in for the perception stack.

The real pipeline is FoundationPose + SAM (perception/foundationpose_ros_multi.py) ->
fp_publish_detObjects_to_base_rpy, which publishes a JSON dict on
``/transformed_detected_objects``. ``detect_objects`` produces the same dict from
simulator ground truth (optionally with pose noise / label flips), so the grasp logic
downstream is exercised exactly as on the real robot.
"""

from __future__ import annotations

import math
import random
from typing import Optional

import cv2
import mujoco
import numpy as np

from . import cell_config as C
from .scene import PartSpec


# --------------------------------------------------------------------------------------
# Port of fp_publish_detObjects_to_base_rpy._check_grasp_feasibility (kept identical)
# --------------------------------------------------------------------------------------
def check_grasp_feasibility(roll_deg: float, pitch_deg: float, yaw_deg: float):
    roll_deg = ((roll_deg + 180) % 360) - 180
    pitch_deg = ((pitch_deg + 180) % 360) - 180
    yaw_deg = ((yaw_deg + 180) % 360) - 180
    grasp, adj_roll, adj_yaw = False, roll_deg, yaw_deg
    if roll_deg > 170 or roll_deg < -170:
        grasp, adj_roll = True, 180.0
    elif -15 <= roll_deg <= 15:
        grasp, adj_roll = True, 180.0
    elif abs(pitch_deg) >= 75:
        grasp, adj_roll = True, 180.0
    elif 60 <= roll_deg <= 120:
        grasp, adj_roll, adj_yaw = True, 180.0, yaw_deg + 90.0
    elif -120 <= roll_deg <= -60:
        grasp, adj_roll, adj_yaw = True, 180.0, yaw_deg - 90.0
    adj_yaw = ((adj_yaw + 180) % 360) - 180
    return grasp, adj_roll, adj_yaw


class SimWristCamera:
    """Renders colour, metric depth and a per-part mask from the wrist D435i."""

    def __init__(self, model: mujoco.MjModel, width: int = C.IMAGE_WIDTH, height: int = C.IMAGE_HEIGHT):
        self.model = model
        self.width, self.height = width, height
        self.cam_id = model.camera("wrist_d435i").id
        self._rgb = mujoco.Renderer(model, height, width)
        self._depth = mujoco.Renderer(model, height, width)
        self._depth.enable_depth_rendering()
        self._seg = mujoco.Renderer(model, height, width)
        self._seg.enable_segmentation_rendering()
        fovy = math.radians(model.cam_fovy[self.cam_id])
        self.fy = self.fx = 0.5 * height / math.tan(fovy / 2)
        self.cx, self.cy = width / 2, height / 2
        self.sx, self.sy = width / C.IMAGE_WIDTH, height / C.IMAGE_HEIGHT

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]])

    def capture(self, data: mujoco.MjData):
        for r in (self._rgb, self._depth, self._seg):
            r.update_scene(data, camera=self.cam_id)
        rgb = self._rgb.render()
        depth = self._depth.render()
        seg = self._seg.render()
        return rgb, depth, seg

    def part_masks(self, seg: np.ndarray, parts: list[PartSpec]) -> dict[str, np.ndarray]:
        geom_body = self.model.geom_bodyid
        masks = {}
        obj_ids, obj_types = seg[..., 0], seg[..., 1]
        is_geom = obj_types == mujoco.mjtObj.mjOBJ_GEOM
        for p in parts:
            bid = self.model.body(p.body_name).id
            gids = np.where(geom_body == bid)[0]
            masks[p.body_name] = is_geom & np.isin(obj_ids, gids)
        return masks

    def project(self, data: mujoco.MjData, p_world: np.ndarray) -> Optional[tuple[float, float]]:
        pos = data.cam_xpos[self.cam_id]
        R = data.cam_xmat[self.cam_id].reshape(3, 3)
        pc = R.T @ (p_world - pos)  # MuJoCo camera frame (looks along -z)
        if pc[2] >= -1e-6:
            return None
        u = self.cx + self.fx * (pc[0] / -pc[2])
        v = self.cy - self.fy * (pc[1] / -pc[2])
        return u, v

    def roi_px(self):
        return (int(C.ROI["x_min"] * self.sx), int(C.ROI["y_min"] * self.sy),
                int(C.ROI["x_max"] * self.sx), int(C.ROI["y_max"] * self.sy))

    def annotate(self, rgb: np.ndarray, masks: dict[str, np.ndarray], detections: dict,
                 title: str = "DETECTION (digital twin)") -> np.ndarray:
        """Overlay in the style of the real perception UI (yellow ROI, green part contours)."""
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        x0, y0, x1, y1 = self.roi_px()
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 255), 2)
        s = self.height / 720
        by_body = {d["_body"]: d for d in detections.values()}
        for body, mask in masks.items():
            if mask.sum() < 50:
                continue
            det = by_body.get(body)
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            colour = (0, 220, 0) if det is None or not det["IsAnomaly"] else (0, 0, 255)
            cv2.drawContours(img, contours, -1, colour, max(1, int(3 * s)))
            if det is not None:
                ys, xs = np.nonzero(mask)
                label = f"{det['Name']} {'DEFECT' if det['IsAnomaly'] else 'GOOD'}"
                cv2.putText(img, label, (int(xs.min()), max(15, int(ys.min()) - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7 * s, colour, max(1, int(2 * s)), cv2.LINE_AA)
        cv2.putText(img, title, (int(10 * s), int(32 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s,
                    (255, 255, 255), max(1, int(2 * s)), cv2.LINE_AA)
        cv2.putText(img, f"{len(detections)} object(s) in ROI", (int(10 * s), int(62 * s)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (0, 255, 0), max(1, int(1.5 * s)), cv2.LINE_AA)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def close(self):
        for r in (self._rgb, self._depth, self._seg):
            r.close()


def _reported_pose(data: mujoco.MjData, body_id: int, offset: np.ndarray):
    """Pose perception would publish: body pose x offset (mesh frame -> oriented-bbox centre)."""
    T = np.eye(4)
    T[:3, :3] = data.xmat[body_id].reshape(3, 3)
    T[:3, 3] = data.xpos[body_id]
    T = T @ offset
    R = T[:3, :3]
    pitch = math.asin(-max(-1.0, min(1.0, R[2, 0])))
    roll = math.atan2(R[2, 1], R[2, 2])
    yaw = math.atan2(R[1, 0], R[0, 0])
    return T[:3, 3].copy(), math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def detect_objects(model: mujoco.MjModel, data: mujoco.MjData, camera: SimWristCamera,
                   parts: list[PartSpec], rng: Optional[random.Random] = None,
                   pose_noise_mm: float = 0.0, flip_label_prob: float = 0.0,
                   min_pixels: int = 400):
    """Return (detections, rgb, depth, masks); detections match /transformed_detected_objects."""
    rng = rng or random.Random(0)
    rgb, depth, seg = camera.capture(data)
    masks = camera.part_masks(seg, parts)
    x0, y0, x1, y1 = camera.roi_px()
    detections = {}
    k = 0
    for p in parts:
        mask = masks[p.body_name]
        if mask.sum() < min_pixels * camera.sx * camera.sy:
            continue
        ys, xs = np.nonzero(mask)
        cu, cv = xs.mean(), ys.mean()
        if not (x0 <= cu <= x1 and y0 <= cv <= y1):   # ROI gating, as in the real node
            continue
        bid = model.body(p.body_name).id
        pos, roll, pitch, yaw = _reported_pose(data, bid, p.detection_frame())
        if pose_noise_mm > 0:
            pos[:2] += np.array([rng.gauss(0, pose_noise_mm), rng.gauss(0, pose_noise_mm)]) / 1000.0
        grasp, adj_roll, adj_yaw = check_grasp_feasibility(roll, pitch, yaw)
        is_defect = p.label.upper() == "DEFECT"
        if flip_label_prob > 0 and rng.random() < flip_label_prob:
            is_defect = not is_defect
        k += 1
        detections[f"Object_{k}"] = {
            "Name": p.kind, "X": float(pos[0]), "Y": float(pos[1]), "Z": float(pos[2]),
            "Roll": adj_roll, "Pitch": pitch, "Yaw": adj_yaw, "Grasp": grasp,
            "IsAnomaly": is_defect, "AnomalyScore": 0.3 if is_defect else 1.0,
            "_body": p.body_name,  # twin-only field (stripped before JSON export)
        }
    return detections, rgb, depth, masks
