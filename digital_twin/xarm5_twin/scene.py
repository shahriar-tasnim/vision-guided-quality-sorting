"""Build the sorting-cell model: robot + table + bins + inspection ROI + parts."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from . import cell_config as C
from .kinematics import XArm5IK

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
SCENE_XML = MODELS_DIR / "scene.xml"

HOME_Q_GUESS = np.array([0.0, -0.3, -1.2, 1.5, 0.0])


@dataclass
class PartSpec:
    """One part on the table. Positions are in the robot base frame, millimetres."""

    kind: str  # "cube" | "rectangle" | "cylinder"
    x_mm: float
    y_mm: float
    yaw_deg: float = 0.0
    label: str = "GOOD"  # ground truth: "GOOD" | "DEFECT"

    @property
    def body_name(self) -> str:
        return f"part_{self.kind}_{int(round(self.x_mm))}_{int(round(self.y_mm))}"

    @property
    def height(self) -> float:
        p = C.PARTS[self.kind]
        return p["size"][2] if p["shape"] == "box" else p["size"][1]


def _quat_z(yaw_rad: float) -> list[float]:
    return [math.cos(yaw_rad / 2), 0.0, 0.0, math.sin(yaw_rad / 2)]


def roi_on_table(model: mujoco.MjModel) -> np.ndarray:
    """Project the perception ROI (image pixels) onto the table plane at INSPECTION_POSITION.

    Returns the 4 ROI corners (metres, base frame) in image order
    top-left, top-right, bottom-right, bottom-left.
    """
    data = mujoco.MjData(model)
    ik = XArm5IK(model)
    q = ik.solve(C.INSPECTION_POSITION, HOME_Q_GUESS).q
    data.qpos[ik.qadr] = q
    mujoco.mj_forward(model, data)  # also updates camera poses
    cam = model.camera("wrist_d435i").id
    pos = data.cam_xpos[cam]
    R = data.cam_xmat[cam].reshape(3, 3)
    f = 0.5 * C.IMAGE_HEIGHT / math.tan(math.radians(model.cam_fovy[cam]) / 2)
    cx, cy = C.IMAGE_WIDTH / 2, C.IMAGE_HEIGHT / 2
    corners = []
    for u, v in [(C.ROI["x_min"], C.ROI["y_min"]), (C.ROI["x_max"], C.ROI["y_min"]),
                 (C.ROI["x_max"], C.ROI["y_max"]), (C.ROI["x_min"], C.ROI["y_max"])]:
        ray = R @ np.array([(u - cx) / f, -(v - cy) / f, -1.0])
        t = -pos[2] / ray[2]
        corners.append(pos + t * ray)
    return np.array(corners)


def _add_part(spec: mujoco.MjSpec, part: PartSpec) -> None:
    p = C.PARTS[part.kind]
    h = part.height
    body = spec.worldbody.add_body(name=part.body_name,
                                   pos=[part.x_mm / 1000, part.y_mm / 1000, h / 2 + 0.0005],
                                   quat=_quat_z(math.radians(part.yaw_deg)))
    body.add_freejoint()
    common = dict(rgba=list(p["rgba"]), mass=p["mass"], friction=[1.0, 0.02, 0.001], condim=4,
                  solref=[0.004, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2])
    if p["shape"] == "box":
        sx, sy, sz = p["size"]
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx / 2, sy / 2, sz / 2], **common)
    else:
        d, hh = p["size"]
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[d / 2, hh / 2, 0], **common)

    if part.label.upper() == "DEFECT":
        # Visual-only defect: a through-hole on the top face plus a chipped edge marker.
        dark = [0.05, 0.05, 0.05, 1.0]
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.009, 0.0008, 0],
                      pos=[0.008, -0.006, h / 2], rgba=dark, contype=0, conaffinity=0, density=0, group=1)
        if p["shape"] == "box":
            sx, sy, _ = p["size"]
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.008, 0.008, 0.0008],
                          pos=[sx / 2 - 0.008, sy / 2 - 0.008, h / 2], rgba=dark,
                          contype=0, conaffinity=0, density=0, group=1)


def build_cell(parts: list[PartSpec], show_roi: bool = True) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(SCENE_XML))
    if show_roi:
        base_model = spec.compile()
        corners = roi_on_table(base_model)
        for i in range(4):
            a, b = corners[i], corners[(i + 1) % 4]
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                                    fromto=[a[0], a[1], 0.0008, b[0], b[1], 0.0008],
                                    size=[0.0018, 0, 0], rgba=[0.98, 0.85, 0.1, 1],
                                    contype=0, conaffinity=0, group=1)
    for part in parts:
        _add_part(spec, part)
    return spec.compile()


def default_parts() -> list[PartSpec]:
    """The three thesis parts laid out inside the inspection ROI: two GOOD, one DEFECT."""
    return [
        PartSpec("cube", 235.0, 70.0, 0.0, "GOOD"),
        PartSpec("rectangle", 330.0, -50.0, 0.0, "DEFECT"),
        PartSpec("cylinder", 340.0, 120.0, 0.0, "GOOD"),
    ]


def random_parts(rng: random.Random, n: int = 3, defect_rate: float = 0.5,
                 yaw_jitter_deg: float = 3.0, min_gap_mm: float = 110.0) -> list[PartSpec]:
    """Random, non-overlapping placements inside a reachable sub-region of the ROI.

    Yaw jitter is small because the real grasp table uses a fixed yaw per part
    (``yaw_override``), i.e. parts are expected to be placed roughly square to the robot.
    """
    kinds = ["cube", "rectangle", "cylinder"]
    rng.shuffle(kinds)
    placed: list[PartSpec] = []
    tries = 0
    while len(placed) < n and tries < 2000:
        tries += 1
        x = rng.uniform(220.0, 370.0)
        y = rng.uniform(-90.0, 150.0)
        if any(math.hypot(x - p.x_mm, y - p.y_mm) < min_gap_mm for p in placed):
            continue
        kind = kinds[len(placed) % len(kinds)]
        label = "DEFECT" if rng.random() < defect_rate else "GOOD"
        placed.append(PartSpec(kind, x, y, rng.uniform(-yaw_jitter_deg, yaw_jitter_deg), label))
    return placed
