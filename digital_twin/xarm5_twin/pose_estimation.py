"""Model-based 6-DoF pose estimation from the simulated wrist depth image (CPU only).

The real cell uses FoundationPose: SAM mask + depth + the part's mesh -> pose hypotheses ->
refinement -> scoring. This module follows the same recipe with classical tools so it runs
on any computer:

1. Depth from the simulated D435i, with D435-style noise (error grows with distance^2,
   random dropouts, invalid pixels at depth edges).
2. The part's mask (standing in for SAM) is eroded and back-projected to a point cloud in
   the robot base frame using the camera pose.
3. Pose hypotheses (upright, yaw every 30 deg) are refined with point-to-point ICP against
   points sampled from the part's model (its mesh, or the box/cylinder primitive).
4. The hypothesis with the best inlier fit wins.

The estimate never looks at the simulator's true pose. The true pose is only used afterwards
to report the error (symmetry-aware: a cube rotated 90 deg is the same pose).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional

import cv2
import mujoco
import numpy as np
from scipy.spatial import cKDTree

from . import cell_config as C


@dataclass
class DepthNoise:
    """Rough Intel RealSense D435 depth error model."""

    sigma_at_half_m: float = 0.0012   # 1.2 mm std at 0.5 m, grows with z^2
    dropout: float = 0.01             # random invalid pixels
    edge_jump_m: float = 0.015        # pixels next to depth jumps become invalid

    def apply(self, depth: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        d = depth.astype(np.float32).copy()
        d += rng.normal(0.0, 1.0, d.shape).astype(np.float32) * self.sigma_at_half_m * (d / 0.5) ** 2
        gx = np.abs(np.diff(depth, axis=1, append=depth[:, -1:]))
        gy = np.abs(np.diff(depth, axis=0, append=depth[-1:, :]))
        edges = cv2.dilate(((gx > self.edge_jump_m) | (gy > self.edge_jump_m)).astype(np.uint8), np.ones((3, 3)))
        d[edges > 0] = 0.0
        d[rng.random(d.shape) < self.dropout] = 0.0
        return d


@dataclass
class PoseEstimate:
    T_body: np.ndarray            # 4x4 estimated body pose in link_base
    fitness: float                # share of cloud points within 3 mm of the model
    rmse_mm: float
    n_points: int
    pos_err_mm: Optional[float] = None
    rot_err_deg: Optional[float] = None
    hypotheses: int = 0
    extra: dict = field(default_factory=dict)


# ------------------------------------------------------------------------------------------
# Part models (points sampled on the surface, in the body frame)
# ------------------------------------------------------------------------------------------
def _grid(a: float, b: float, step: float):
    na, nb = max(2, int(round(a / step)) + 1), max(2, int(round(b / step)) + 1)
    u, v = np.meshgrid(np.linspace(-a / 2, a / 2, na), np.linspace(-b / 2, b / 2, nb))
    return u.ravel(), v.ravel()


def box_points(sx: float, sy: float, sz: float, step: float = 0.003) -> np.ndarray:
    pts = []
    for sign in (-1, 1):
        u, v = _grid(sx, sy, step)
        pts.append(np.stack([u, v, np.full_like(u, sign * sz / 2)], 1))
        u, v = _grid(sx, sz, step)
        pts.append(np.stack([u, np.full_like(u, sign * sy / 2), v], 1))
        u, v = _grid(sy, sz, step)
        pts.append(np.stack([np.full_like(u, sign * sx / 2), u, v], 1))
    return np.unique(np.round(np.concatenate(pts), 6), axis=0)


def cylinder_points(d: float, h: float, step: float = 0.003) -> np.ndarray:
    r = d / 2
    n_ang = max(12, int(math.pi * d / step))
    ang = np.linspace(0, 2 * math.pi, n_ang, endpoint=False)
    zs = np.linspace(-h / 2, h / 2, max(2, int(h / step) + 1))
    A, Z = np.meshgrid(ang, zs)
    side = np.stack([r * np.cos(A).ravel(), r * np.sin(A).ravel(), Z.ravel()], 1)
    caps = []
    for rr in np.arange(step, r, step):
        n = max(6, int(2 * math.pi * rr / step))
        a = np.linspace(0, 2 * math.pi, n, endpoint=False)
        for zc in (-h / 2, h / 2):
            caps.append(np.stack([rr * np.cos(a), rr * np.sin(a), np.full_like(a, zc)], 1))
    caps.append(np.array([[0, 0, -h / 2], [0, 0, h / 2]]))
    return np.concatenate([side, *caps])


@lru_cache(maxsize=None)
def _mesh_points(path: str, n: int = 4000) -> np.ndarray:
    import trimesh

    mesh = trimesh.load(path, force="mesh")
    pts, _ = trimesh.sample.sample_surface_even(mesh, n, seed=0)
    return np.asarray(pts, dtype=float)


def model_points(part) -> np.ndarray:
    if part.mesh is not None:
        return _mesh_points(str(part.mesh.path))
    p = C.PARTS[part.kind]
    if p["shape"] == "box":
        return box_points(*p["size"])
    return cylinder_points(*p["size"])


def part_symmetry(part) -> str:
    if part.mesh is not None:
        return "none"
    p = C.PARTS[part.kind]
    if p["shape"] == "cylinder":
        return "cylinder"
    sx, sy, sz = p["size"]
    return "cube" if abs(sx - sy) < 1e-6 and abs(sy - sz) < 1e-6 else "box"


# ------------------------------------------------------------------------------------------
# Geometry helpers
# ------------------------------------------------------------------------------------------
def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _kabsch(src: np.ndarray, dst: np.ndarray):
    """R, t minimising |R src + t - dst|."""
    cs, cd = src.mean(0), dst.mean(0)
    H = (src - cs).T @ (dst - cd)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cd - R @ cs


def _angle(R: np.ndarray) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


@lru_cache(maxsize=None)
def _box_group(kind: str):
    """Rotation matrices that map a box (or a cube) onto itself."""
    mats = []
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        for signs in np.ndindex(2, 2, 2):
            M = np.zeros((3, 3))
            for i, j in enumerate(perm):
                M[i, j] = 1 if signs[i] else -1
            if np.linalg.det(M) > 0:
                mats.append(M)
    if kind == "box":  # distinct sides: only 180 deg flips about the axes
        mats = [M for M in mats if np.allclose(np.abs(M), np.eye(3))]
    return tuple(mats)


def rotation_error_deg(R_true: np.ndarray, R_est: np.ndarray, symmetry: str) -> float:
    if symmetry == "cylinder":
        cosang = abs(float(np.dot(R_true[:, 2], R_est[:, 2])))
        return math.degrees(math.acos(min(1.0, cosang)))
    if symmetry in ("box", "cube"):
        return min(_angle(R_true.T @ R_est @ S) for S in _box_group(symmetry))
    return _angle(R_true.T @ R_est)


# ------------------------------------------------------------------------------------------
# Estimator
# ------------------------------------------------------------------------------------------
class ModelPoseEstimator:
    def __init__(self, camera, noise: Optional[DepthNoise] = DepthNoise(), seed: int = 0,
                 max_points: int = 2500, yaw_step_deg: float = 30.0):
        self.camera = camera
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.max_points = max_points
        self.yaw_step = math.radians(yaw_step_deg)
        self._trees: dict[str, tuple[np.ndarray, cKDTree]] = {}

    def noisy_depth(self, depth: np.ndarray) -> np.ndarray:
        return self.noise.apply(depth, self.rng) if self.noise is not None else depth

    def cloud(self, data: mujoco.MjData, depth: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Masked depth pixels -> points in link_base (metres)."""
        m = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        m &= depth > 0.05
        v, u = np.nonzero(m)
        if len(u) > self.max_points:
            keep = self.rng.choice(len(u), self.max_points, replace=False)
            u, v = u[keep], v[keep]
        z = depth[v, u].astype(float)
        cam = self.camera
        pc = np.stack([(u - cam.cx) / cam.fx * z, -(v - cam.cy) / cam.fy * z, -z], 1)
        R = data.cam_xmat[cam.cam_id].reshape(3, 3)
        return pc @ R.T + data.cam_xpos[cam.cam_id]

    def _model(self, part):
        if part.kind not in self._trees:
            pts = model_points(part)
            self._trees[part.kind] = (pts, cKDTree(pts))
        return self._trees[part.kind]

    def _icp(self, cloud, R, t, pts, tree, iters=30):
        for k in range(iters):
            thr = 0.015 if k < 10 else (0.008 if k < 20 else 0.004)
            local = (cloud - t) @ R                   # cloud in the model frame
            d, idx = tree.query(local)
            inl = d < thr
            if inl.sum() < 10:
                break
            R, t = _kabsch(pts[idx[inl]], cloud[inl])  # model -> world
        local = (cloud - t) @ R
        d, _ = tree.query(local)
        inl = d < 0.003
        rmse = float(np.sqrt(np.mean(d[inl] ** 2))) if inl.any() else 1.0
        return R, t, float(inl.mean()), rmse

    def estimate(self, part, data: mujoco.MjData, depth: np.ndarray, mask: np.ndarray,
                 T_true: Optional[np.ndarray] = None) -> Optional[PoseEstimate]:
        cloud = self.cloud(data, depth, mask)
        if len(cloud) < 60:
            return None
        pts, tree = self._model(part)
        best = None
        n_hyp = 0
        top = np.percentile(cloud[:, 2], 97)
        cxy = np.median(cloud[:, :2], axis=0)
        for yaw in np.arange(0.0, 2 * math.pi, self.yaw_step):
            R0 = _rz(yaw)
            mp = pts @ R0.T
            t0 = np.array([cxy[0] - mp[:, 0].mean(), cxy[1] - mp[:, 1].mean(), top - mp[:, 2].max()])
            R, t, fit, rmse = self._icp(cloud, R0, t0, pts, tree)
            n_hyp += 1
            score = fit - 5.0 * rmse
            if best is None or score > best[0]:
                best = (score, R, t, fit, rmse)
        _, R, t, fit, rmse = best
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, t
        est = PoseEstimate(T, fit, rmse * 1000, len(cloud), hypotheses=n_hyp)
        if T_true is not None:
            off = part.detection_frame()
            c_true, c_est = (T_true @ off)[:3, 3], (T @ off)[:3, 3]
            est.pos_err_mm = float(np.linalg.norm(c_true - c_est) * 1000)
            est.rot_err_deg = rotation_error_deg(T_true[:3, :3], T[:3, :3], part_symmetry(part))
        return est


def body_T(data: mujoco.MjData, body_id: int) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = data.xmat[body_id].reshape(3, 3)
    T[:3, 3] = data.xpos[body_id]
    return T
