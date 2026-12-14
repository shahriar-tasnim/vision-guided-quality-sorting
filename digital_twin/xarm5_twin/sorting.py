"""The pick-and-sort cycle, ported line-for-line from the real grasp node.

Source: src/foundationpose_bridge/foundationpose_bridge/fp_grasp_xarm_api.py
(``transformed_callback`` -> ``_run_grasp_sequence`` -> ``_grasp_single_object``
-> ``_grasp_with_c31_retry``). ROS service calls are replaced by ``VirtualXArm`` calls
with identical arguments.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Optional

import mujoco
import numpy as np

from . import cell_config as C
from .perception import SimWristCamera, detect_objects
from .robot import RET_OK, VirtualXArm
from .scene import PartSpec, bin_of_point


def validate_position(x_mm: float, y_mm: float, z_mm: float) -> tuple[bool, str]:
    L = C.WORKSPACE_LIMITS
    radius = math.sqrt(x_mm ** 2 + y_mm ** 2)
    if radius > L["radius_max"]:
        return False, f"radius {radius:.0f}mm > {L['radius_max']}mm"
    if radius < L["radius_min"]:
        return False, f"radius {radius:.0f}mm < {L['radius_min']}mm"
    if z_mm < L["z_min"]:
        return False, f"Z={z_mm:.0f}mm < {L['z_min']}mm"
    if z_mm > L["z_max"]:
        return False, f"Z={z_mm:.0f}mm > {L['z_max']}mm"
    return True, "OK"


def parse_detections(data: dict, log) -> list[dict]:
    """Port of transformed_callback: filter + convert to mm."""
    objs = []
    for obj_key, obj in data.items():
        if not obj.get("Grasp", False):
            log(f"{obj_key}: Not graspable")
            continue
        x_mm, y_mm, z_mm = obj["X"] * 1000, obj["Y"] * 1000, obj["Z"] * 1000
        valid, reason = validate_position(x_mm, y_mm, z_mm)
        if not valid:
            log(f"{obj_key}: Out of reach - {reason}")
            continue
        if z_mm < 20:
            z_mm = 30.0
        objs.append({
            "Name": obj.get("Name", "unknown"), "X": x_mm, "Y": y_mm, "Z": z_mm,
            "Yaw_deg": obj.get("Yaw", 0.0), "IsDefect": obj.get("IsAnomaly", False),
            "_body": obj.get("_body"),
        })
    return objs


@dataclass
class PartOutcome:
    body: str
    kind: str
    label: str
    predicted: str
    target_bin: str
    final_bin: str
    grasp_ok: bool
    motion_time_s: float
    pos_err_mm: Optional[float] = None   # pose-estimation error at detection time
    rot_err_deg: Optional[float] = None

    @property
    def sorted_correctly(self) -> bool:
        return self.final_bin == self.label


@dataclass
class CycleReport:
    outcomes: list[PartOutcome] = field(default_factory=list)
    cycle_time_s: float = 0.0
    wall_time_s: float = 0.0
    log: list[str] = field(default_factory=list)


class SortingCell:
    """Runs inspection -> detection -> pick -> place, exactly like the real robot."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, robot: VirtualXArm,
                 camera: SimWristCamera, parts: list[PartSpec], estimator=None):
        self.model, self.data, self.robot, self.camera, self.parts = model, data, robot, camera, parts
        self.estimator = estimator  # ModelPoseEstimator, or None to use the true poses
        self.ghosts: dict[str, tuple] = {}  # body -> (T_center, extents, is_defect) still to be picked
        self.report = CycleReport()
        self.last_detections: dict = {}
        self.last_annotated = None
        self.on_detection = None  # optional callback(annotated_rgb, detections)
        self.status = "Inspection"  # human-readable phase, used by the video HUD
        self.counts = {"GOOD": 0, "DEFECT": 0}

    def log(self, msg: str) -> None:
        self.report.log.append(f"[t={self.data.time:7.2f}s] {msg}")

    # ------------------------------------------------------------------ grasp node port
    def _move(self, pos, velo=100.0, acc=200.0, motion_type=1) -> bool:
        ret = self.robot.set_position(pos, speed=velo, acc=acc, motion_type=motion_type)
        if ret != RET_OK:
            self.log(f"Move failed (ret={ret}) to {np.round(pos[:3], 1).tolist()}")
        return ret == RET_OK

    def _gripper(self, pos: float) -> bool:
        return self.robot.set_gripper_position(pos) == RET_OK

    def _grasp(self, obj: dict) -> bool:
        is_defect = obj["IsDefect"]
        if is_defect:
            bin_high, bin_low, bin_name = C.BIN_DEFECT_HIGH, C.BIN_DEFECT_LOW, "DEFECT"
        else:
            bin_high, bin_low, bin_name = C.BIN_GOOD_HIGH, C.BIN_GOOD_LOW, "GOOD"
        config = C.GRASP_CONFIGS.get((obj["Name"] or "").lower())
        if config is None:  # same fallback as the real node
            config = C.DEFAULT_GRASP_CONFIG
            self.log(f"No GRASP_CONFIGS entry for '{obj['Name']}', using DEFAULT_GRASP_CONFIG")
        yaw_override = config.get("yaw_override")
        base_yaw_deg = yaw_override if yaw_override is not None else obj["Yaw_deg"]
        self.log(f"Grasping {obj['Name']} [{bin_name}] at [{obj['X']:.0f}, {obj['Y']:.0f}] mm, "
                 f"yaw={base_yaw_deg:.0f} deg, z_grasp={config['z_grasp']} mm, gripper={config['gripper_pos']}")

        x = obj["X"] + config["x_offset"]
        y = obj["Y"] + config["y_offset"]
        z = config["z_grasp"]
        yaw = math.radians(base_yaw_deg)
        approach = [x, y, z + config["z_approach_offset"], math.radians(180), 0.0, yaw]
        grasp = [x, y, z, math.radians(180), 0.0, yaw]

        name = obj["Name"]
        self.status = f"Approach {name}"
        if not self._move(approach, velo=200.0, acc=2000.0):
            return False
        self._gripper(C.GRIPPER_OPEN)
        self.status = f"Grasp {name} (z={z:.0f} mm, gripper={config['gripper_pos']:.0f})"
        self.robot.set_collision_sensitivity(0)
        if not self._move(grasp, velo=80.0, acc=500.0):
            self.robot.set_collision_sensitivity(3)
            return False
        self._gripper(config["gripper_pos"])
        self.robot.wait(0.15)
        self.status = f"Lift {name}"
        self.ghosts.pop(obj.get("_body"), None)  # perception's box goes once the part is in the gripper
        if not self._move(approach, velo=200.0, acc=2500.0):
            self._gripper(C.GRIPPER_OPEN)
            return False
        self.robot.set_collision_sensitivity(3)
        self.status = f"Place {name} -> {bin_name} bin"
        if not self._move(bin_high, velo=250.0, acc=3000.0):
            self._gripper(C.GRIPPER_OPEN)
            return False
        self.robot.set_collision_sensitivity(0)
        if not self._move(bin_low, velo=100.0, acc=800.0):
            self._gripper(C.GRIPPER_OPEN)
            return False
        self._gripper(C.GRIPPER_OPEN)
        self.status = f"Released {name} in {bin_name} bin"
        self.robot.wait(0.2)
        self.robot.set_collision_sensitivity(3)
        if not self._move(bin_high, velo=200.0, acc=2000.0):
            return False
        return True

    # ------------------------------------------------------------------ evaluation
    def _bin_of(self, body: str) -> str:
        """Where a part ended up: inside a bin, on the table, or still held / stuck on a rim."""
        p = self.data.xpos[self.model.body(body).id]
        found = bin_of_point(p)
        if found:
            return found
        return "TABLE" if p[2] < 0.15 else "IN_GRIPPER"

    # ------------------------------------------------------------------ full cycle
    def go_home(self) -> None:
        """Start-up sequence of the real node: PARALLEL_POSITION, then INSPECTION_POSITION."""
        self._move(C.PARALLEL_POSITION, velo=100.0, acc=1200.0, motion_type=0)
        self._move(C.INSPECTION_POSITION, velo=100.0, acc=1200.0, motion_type=0)

    def run_cycle(self, rng=None, pose_noise_mm: float = 0.0, flip_label_prob: float = 0.0) -> CycleReport:
        wall0, t0 = time.time(), self.data.time
        self.status = "Inspect: wrist RGB-D -> detections"
        self.robot.wait(0.5)  # let parts settle, camera "observation delay"
        detections, rgb, _depth, masks = detect_objects(
            self.model, self.data, self.camera, self.parts, rng=rng,
            pose_noise_mm=pose_noise_mm, flip_label_prob=flip_label_prob, estimator=self.estimator)
        self.last_detections = detections
        mode = "pose estimation" if self.estimator is not None else "ground truth"
        self.last_annotated = self.camera.annotate(rgb, masks, detections, data=self.data,
                                                   title=f"DETECTION (digital twin, {mode})")
        self.ghosts = {d["_body"]: (d["_T_center"], d["_extents"], d["IsAnomaly"]) for d in detections.values()}
        if self.on_detection:
            self.on_detection(self.last_annotated, detections)
        self.log(f"Perception ({mode}): {len(detections)} object(s) in ROI")
        for d in detections.values():
            est = d.get("_estimate")
            if est is not None:
                self.log(f"  {d['Name']}: pose error {est.pos_err_mm:.1f} mm, {est.rot_err_deg:.1f} deg "
                         f"(fit {est.fitness:.0%}, {est.n_points} pts)")
        errors = {d["_body"]: d.get("_estimate") for d in detections.values()}

        objs = parse_detections(detections, self.log)
        for obj in objs:
            self.status = f"Approach {obj['Name']}"
            t_obj = self.data.time
            ok = self._grasp(obj)
            if not ok:
                self.log(f"Retry for {obj['Name']} after recovery")
                self._gripper(C.GRIPPER_OPEN)
                self._move(C.INSPECTION_POSITION, velo=100.0, acc=1200.0, motion_type=1)
                ok = self._grasp(obj)
            self.robot.wait(0.3)
            part = next(p for p in self.parts if p.body_name == obj["_body"])
            outcome = PartOutcome(
                body=part.body_name, kind=part.kind, label=part.label.upper(),
                predicted="DEFECT" if obj["IsDefect"] else "GOOD",
                target_bin="DEFECT" if obj["IsDefect"] else "GOOD",
                final_bin=self._bin_of(part.body_name), grasp_ok=ok,
                motion_time_s=self.data.time - t_obj,
                pos_err_mm=getattr(errors.get(part.body_name), "pos_err_mm", None),
                rot_err_deg=getattr(errors.get(part.body_name), "rot_err_deg", None))
            self.ghosts.pop(part.body_name, None)
            self.log(f"{part.kind}: target={outcome.target_bin} final={outcome.final_bin} "
                     f"({outcome.motion_time_s:.1f}s)")
            self.report.outcomes.append(outcome)
            if outcome.final_bin in self.counts:
                self.counts[outcome.final_bin] += 1

        self.status = "Return to inspection pose"
        self._move(C.PARALLEL_POSITION, velo=100.0, acc=1200.0, motion_type=0)
        self.robot.wait(0.3)
        self._move(C.INSPECTION_POSITION, velo=100.0, acc=1200.0, motion_type=0)
        self.status = "Cycle complete"
        self.report.cycle_time_s = self.data.time - t0
        self.report.wall_time_s = time.time() - wall0
        return self.report
