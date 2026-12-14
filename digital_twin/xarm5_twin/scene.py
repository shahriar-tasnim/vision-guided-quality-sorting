"""Build the sorting-cell model: robot + table + bins + inspection ROI + parts.

Parts come from two places:

* ``cell_config.PARTS``: the three thesis parts as exact primitives (box / cylinder).
* Any mesh in ``perception/demo_data/<name>/<name>.obj|.stl``, which is the same folder
  FoundationPose loads. To add a new object to the real system *and* the twin, drop its
  mesh there.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

import mujoco
import numpy as np

from . import cell_config as C
from .kinematics import XArm5IK

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
SCENE_XML = MODELS_DIR / "scene.xml"
DEFAULT_MESH_DIR = Path(__file__).resolve().parents[2] / "perception" / "demo_data"

HOME_Q_GUESS = np.array([0.0, -0.3, -1.2, 1.5, 0.0])

_MESH_COLOURS = [(0.85, 0.55, 0.10, 1.0), (0.55, 0.25, 0.65, 1.0), (0.10, 0.60, 0.65, 1.0),
                 (0.75, 0.70, 0.15, 1.0), (0.45, 0.45, 0.50, 1.0)]


# ------------------------------------------------------------------------------------------
# Mesh-based parts
# ------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MeshPart:
    name: str
    path: Path
    vertices: np.ndarray        # (N, 3) in the mesh frame, metres
    to_origin: np.ndarray       # 4x4, same as FoundationPose: mesh frame -> oriented-bbox frame
    extents: np.ndarray         # oriented-bbox size (m)

    @property
    def center_in_mesh(self) -> np.ndarray:
        """Pose of the oriented-bbox centre in the mesh frame (what perception publishes)."""
        return np.linalg.inv(self.to_origin)


def find_meshes(mesh_dir: Optional[Path] = None) -> dict[str, Path]:
    """Same discovery rule as perception/foundationpose_ros_multi.py: demo_data/**/*.obj|stl."""
    mesh_dir = Path(mesh_dir) if mesh_dir else DEFAULT_MESH_DIR
    if not mesh_dir.is_dir():
        return {}
    found = {}
    for pattern in ("**/*.obj", "**/*.stl", "**/*.STL"):
        for p in sorted(mesh_dir.glob(pattern)):
            found.setdefault(p.stem, p)
    return found


@lru_cache(maxsize=None)
def load_mesh_part(path: str) -> MeshPart:
    import trimesh  # only needed for mesh parts

    mesh = trimesh.load(path, force="mesh")
    to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
    if float(np.max(extents)) > 1.0:
        raise ValueError(f"{path}: mesh looks like it is in millimetres (extent {np.max(extents):.1f}). "
                         "FoundationPose and the twin expect metres.")
    return MeshPart(Path(path).stem, Path(path), np.asarray(mesh.vertices, dtype=float),
                    np.asarray(to_origin, dtype=float), np.asarray(extents, dtype=float))


def available_kinds(mesh_dir: Optional[Path] = None) -> list[str]:
    return sorted(set(C.PARTS) | set(find_meshes(mesh_dir)))


# ------------------------------------------------------------------------------------------
# Part placement
# ------------------------------------------------------------------------------------------
@dataclass
class PartSpec:
    """One part on the table. Positions are in the robot base frame, millimetres."""

    kind: str  # "cube" | "rectangle" | "cylinder" | any mesh name in perception/demo_data
    x_mm: float
    y_mm: float
    yaw_deg: float = 0.0
    label: str = "GOOD"  # ground truth: "GOOD" | "DEFECT"
    mesh: Optional[MeshPart] = None  # filled in by build_cell for mesh parts

    @property
    def body_name(self) -> str:
        return f"part_{self.kind}_{int(round(self.x_mm))}_{int(round(self.y_mm))}"

    @property
    def height(self) -> float:
        if self.mesh is not None:
            return float(np.ptp(self.mesh.vertices[:, 2]))
        p = C.PARTS[self.kind]
        return p["size"][2] if p["shape"] == "box" else p["size"][1]

    def detection_frame(self) -> np.ndarray:
        """4x4 offset from the body frame to the point/axes that perception reports."""
        return self.mesh.center_in_mesh if self.mesh is not None else np.eye(4)


def parse_parts(items: list[str]) -> list[PartSpec]:
    """``name@x,y[,yaw][:GOOD|DEFECT]``, e.g. ``hexnut@300,120,15:DEFECT``."""
    parts = []
    for item in items:
        spec, _, label = item.partition(":")
        name, _, coords = spec.partition("@")
        vals = [float(v) for v in coords.split(",")] if coords else []
        if len(vals) not in (2, 3):
            raise ValueError(f"bad part '{item}', expected name@x,y[,yaw][:LABEL]")
        parts.append(PartSpec(name, vals[0], vals[1], vals[2] if len(vals) == 3 else 0.0,
                              (label or "GOOD").upper()))
    return parts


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


_COMMON_CONTACT = dict(friction=[1.0, 0.02, 0.001], condim=4, solref=[0.004, 1],
                       solimp=[0.95, 0.99, 0.001, 0.5, 2])


def _add_defect_markers(body, h_top: float, top_xy=(0.0, 0.0), corner_xy=None) -> None:
    """Visual-only defect: a through-hole on the top face plus a chipped-corner marker."""
    dark = [0.05, 0.05, 0.05, 1.0]
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.009, 0.0008, 0],
                  pos=[top_xy[0] + 0.008, top_xy[1] - 0.006, h_top], rgba=dark,
                  contype=0, conaffinity=0, density=0, group=1)
    if corner_xy is not None:
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.008, 0.008, 0.0008],
                      pos=[corner_xy[0], corner_xy[1], h_top], rgba=dark,
                      contype=0, conaffinity=0, density=0, group=1)


def spawn_pose(part: PartSpec, x_mm: float, y_mm: float, yaw_deg: float):
    """Free-joint pose (pos, quat) that puts the part's footprint centre at (x, y) on the table."""
    yaw = math.radians(yaw_deg)
    if part.mesh is None:
        return [x_mm / 1000, y_mm / 1000, part.height / 2 + 0.0005], _quat_z(yaw)
    V = part.mesh.vertices
    c, s = math.cos(yaw), math.sin(yaw)
    cxy = (V[:, :2].min(0) + V[:, :2].max(0)) / 2
    rot = np.array([c * cxy[0] - s * cxy[1], s * cxy[0] + c * cxy[1]])
    return [x_mm / 1000 - rot[0], y_mm / 1000 - rot[1], -V[:, 2].min() + 0.002], _quat_z(yaw)


# Six-slot grid inside the inspection ROI (mm). Rows are 110 mm apart in Y; columns are 125 mm
# apart in X, so open fingers (89 mm) on one part clear the 115 mm rectangle next to it.
GRID_SLOTS = [(x, y) for y in (-75.0, 35.0, 145.0) for x in (225.0, 350.0)]


def sample_layout(n: int, rng: random.Random, min_gap_mm: float = 110.0) -> list[tuple[float, float]]:
    """n non-overlapping (x, y) spots in the ROI: free placement for <= 3 parts, jittered grid above."""
    if n > 3:
        if n > len(GRID_SLOTS):
            raise ValueError(f"at most {len(GRID_SLOTS)} parts fit in the inspection ROI")
        slots = rng.sample(GRID_SLOTS, n)
        return [(x + rng.uniform(-8, 8), y + rng.uniform(-8, 8)) for x, y in slots]
    placed: list[tuple[float, float]] = []
    for _ in range(5000):
        if len(placed) == n:
            break
        x, y = rng.uniform(220.0, 370.0), rng.uniform(-90.0, 150.0)
        if all(math.hypot(x - px, y - py) >= min_gap_mm for px, py in placed):
            placed.append((x, y))
    return placed


def relocate_parts(model: mujoco.MjModel, data: mujoco.MjData, parts: list[PartSpec],
                   rng: random.Random, yaw_jitter_deg: float = 3.0) -> None:
    """Put every part back on the table at a new random spot in the ROI (for repeated cycles)."""
    for part, (x, y) in zip(parts, sample_layout(len(parts), rng)):
        pos, quat = spawn_pose(part, x, y, rng.uniform(-yaw_jitter_deg, yaw_jitter_deg))
        jnt = model.body(part.body_name).jntadr[0]
        qa, da = model.jnt_qposadr[jnt], model.jnt_dofadr[jnt]
        data.qpos[qa:qa + 3] = pos
        data.qpos[qa + 3:qa + 7] = quat
        data.qvel[da:da + 6] = 0.0
    mujoco.mj_forward(model, data)


def _add_primitive_part(spec: mujoco.MjSpec, part: PartSpec) -> None:
    p = C.PARTS[part.kind]
    h = part.height
    pos, quat = spawn_pose(part, part.x_mm, part.y_mm, part.yaw_deg)
    body = spec.worldbody.add_body(name=part.body_name, pos=pos, quat=quat)
    body.add_freejoint()
    common = dict(rgba=list(p["rgba"]), mass=p["mass"], **_COMMON_CONTACT)
    if p["shape"] == "box":
        sx, sy, sz = p["size"]
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx / 2, sy / 2, sz / 2], **common)
    else:
        d, hh = p["size"]
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[d / 2, hh / 2, 0], **common)
    if part.label.upper() == "DEFECT":
        corner = (p["size"][0] / 2 - 0.008, p["size"][1] / 2 - 0.008) if p["shape"] == "box" else None
        _add_defect_markers(body, h / 2, corner_xy=corner)


def _add_mesh_part(spec: mujoco.MjSpec, part: PartSpec, colour) -> None:
    """Mesh part, body frame == mesh frame (like FoundationPose). Rests on its lowest face."""
    mp = part.mesh
    V = mp.vertices
    centre_xy = (V[:, :2].min(0) + V[:, :2].max(0)) / 2
    pos, quat = spawn_pose(part, part.x_mm, part.y_mm, part.yaw_deg)
    mesh_name = f"mesh_{part.kind}"
    if mesh_name not in {m.name for m in spec.meshes}:
        # convex-hull inertia: scanned / CAD meshes are often not watertight
        spec.add_mesh(name=mesh_name, file=str(mp.path.resolve()),
                      inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX)
    body = spec.worldbody.add_body(name=part.body_name, pos=pos, quat=quat)
    body.add_freejoint()
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh_name, rgba=list(colour), mass=0.08,
                  **_COMMON_CONTACT)
    if part.label.upper() == "DEFECT":
        _add_defect_markers(body, V[:, 2].max() + 0.0002, top_xy=tuple(centre_xy))


def _add_bins(spec: mujoco.MjSpec) -> None:
    sx, sy, h = C.BIN_OUTER_SIZE
    t = C.BIN_WALL
    for name, cfg in C.BINS.items():
        body = spec.worldbody.add_body(name=f"bin_{name.lower()}", pos=[*cfg["center"], 0.0])
        wall = dict(type=mujoco.mjtGeom.mjGEOM_BOX, material=cfg["material"],
                    friction=[0.8, 0.02, 0.001], condim=4)
        body.add_geom(size=[sx / 2, sy / 2, t / 2], pos=[0, 0, t / 2], **wall)                       # floor
        for s_ in (-1, 1):
            body.add_geom(size=[sx / 2, t / 2, h / 2], pos=[0, s_ * (sy - t) / 2, h / 2], **wall)       # +-y
            body.add_geom(size=[t / 2, sy / 2 - t, h / 2], pos=[s_ * (sx - t) / 2, 0, h / 2], **wall)   # +-x
    # dovetail slide-lock tabs on the shared wall (visual only)
    joint_x = (C.BINS["GOOD"]["center"][0] + C.BINS["DEFECT"]["center"][0]) / 2
    for z in (0.060, 0.105, 0.150):
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.004, 0.012, 0.014],
                                pos=[joint_x, C.BINS["GOOD"]["center"][1] + sy / 2 + 0.002, z],
                                rgba=[0.15, 0.45, 0.25, 1], contype=0, conaffinity=0, group=1)


def bin_of_point(p) -> Optional[str]:
    """Which bin (if any) contains point p (m)."""
    sx, sy, h = C.BIN_OUTER_SIZE
    t = C.BIN_WALL
    for name, cfg in C.BINS.items():
        cx, cy = cfg["center"]
        # a part resting on a pile that rises above the rim is still in that bin
        if abs(p[0] - cx) < sx / 2 - t and abs(p[1] - cy) < sy / 2 - t and p[2] < h + 0.15:
            return name
    return None


def build_cell(parts: list[PartSpec], show_roi: bool = True,
               mesh_dir: Optional[Path] = None) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(SCENE_XML))
    _add_bins(spec)
    if show_roi:
        base_model = spec.compile()
        corners = roi_on_table(base_model)
        for i in range(4):
            a, b = corners[i], corners[(i + 1) % 4]
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                                    fromto=[a[0], a[1], 0.0008, b[0], b[1], 0.0008],
                                    size=[0.0018, 0, 0], rgba=[0.98, 0.85, 0.1, 1],
                                    contype=0, conaffinity=0, group=1)
    meshes = find_meshes(mesh_dir)
    mesh_kinds = sorted({p.kind for p in parts if p.kind not in C.PARTS})
    for part in parts:
        if part.kind in C.PARTS:
            _add_primitive_part(spec, part)
        elif part.kind in meshes:
            part.mesh = load_mesh_part(str(meshes[part.kind]))
            _add_mesh_part(spec, part, _MESH_COLOURS[mesh_kinds.index(part.kind) % len(_MESH_COLOURS)])
        else:
            raise ValueError(f"unknown part '{part.kind}'. Known: {available_kinds(mesh_dir)} "
                             f"(meshes are read from {mesh_dir or DEFAULT_MESH_DIR})")
    return spec.compile()


def default_parts() -> list[PartSpec]:
    """The three thesis parts laid out inside the inspection ROI: two GOOD, one DEFECT."""
    return [
        PartSpec("cube", 235.0, 70.0, 0.0, "GOOD"),
        PartSpec("rectangle", 330.0, -50.0, 0.0, "DEFECT"),
        PartSpec("cylinder", 340.0, 120.0, 0.0, "GOOD"),
    ]


def full_parts() -> list[PartSpec]:
    """Every part in both conditions: GOOD and DEFECT cube, rectangle and cylinder."""
    layout = {
        ("cube", "GOOD"): GRID_SLOTS[0], ("rectangle", "DEFECT"): GRID_SLOTS[1],
        ("cylinder", "DEFECT"): GRID_SLOTS[2], ("cube", "DEFECT"): GRID_SLOTS[3],
        ("rectangle", "GOOD"): GRID_SLOTS[4], ("cylinder", "GOOD"): GRID_SLOTS[5],
    }
    return [PartSpec(kind, x, y, 0.0, label) for (kind, label), (x, y) in layout.items()]


def random_parts(rng: random.Random, n: int = 3, defect_rate: float = 0.5,
                 yaw_jitter_deg: float = 3.0, kinds: Optional[list[str]] = None) -> list[PartSpec]:
    """Random, non-overlapping placements inside a reachable sub-region of the ROI.

    Yaw jitter is small because the real grasp table uses a fixed yaw per part
    (``yaw_override``), i.e. parts are expected to be placed roughly square to the robot.
    """
    kinds = list(kinds) if kinds else ["cube", "rectangle", "cylinder"]
    rng.shuffle(kinds)
    placed = []
    for i, (x, y) in enumerate(sample_layout(n, rng)):
        label = "DEFECT" if rng.random() < defect_rate else "GOOD"
        placed.append(PartSpec(kinds[i % len(kinds)], x, y, rng.uniform(-yaw_jitter_deg, yaw_jitter_deg), label))
    return placed
