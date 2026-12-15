"""Pose-normalised ("canonical") views of a part for learned inspection.

For each frame, the part is resampled into a top-down, orthographic, metric image in its own
frame. The inputs are an RGB-D frame, the SAM mask and the FoundationPose pose. Wherever the
part sits in the image, however it is rotated and however the wrist camera is tilted, the same
point on the part lands on the same pixel. A learned model then only has to learn what GOOD
looks like, not every pose a GOOD part can be in.

How it works
------------
* The CAD mesh is moved into FoundationPose's oriented-bounding-box (OBB) frame, which is
  the frame of ``pose @ inv(to_origin)`` in ``foundationpose_ros_multi.py``.
* The face the camera sees best is taken as "up". The longer of the two remaining OBB axes
  is the image's horizontal (u) axis.
* A grid of cells (``res_mm`` per pixel) is laid over that face. Each cell holds a 3-D point:
  the CAD top surface where the part has material, or the resting plane (the table) where it
  has none.
* Every cell point is projected into the camera image to sample colour, the SAM mask and the
  measured depth. The *residual* is measured depth minus the depth the CAD model predicts
  there: about 0 on a GOOD part, positive where material is missing (chip, dent, hole) and
  negative where there is extra material.

Outputs (``CanonicalView``)
---------------------------
``rgb``   colour, with background and hidden table cells set to 0
``geom``  3-channel uint8 geometry image for a 2-D backbone:
          ch0 = depth residual (128 = 0 mm, +-``residual_range_mm`` saturates)
          ch1 = occupancy vs CAD (255 = material missing, 0 = extra material, 128 = as expected)
          ch2 = measured height above the resting plane (0..part height)
``region`` cells worth analysing (CAD footprint or observed part, slightly dilated)
plus the float residual and the boolean masks, for the weight-free ``blob_score``.

Nothing here needs a GPU or a deep-learning framework (numpy, OpenCV, trimesh).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

DEFAULT_RES_MM = 0.5          # canonical pixel size
DEFAULT_MARGIN_MM = 6.0       # border around the part's footprint
RESIDUAL_RANGE_MM = 8.0       # ch0 saturates at +-8 mm
EDGE_BAND_MM = 1.0            # +- band around the CAD outline where mask edges are not trusted


# ------------------------------------------------------------------------------------------
# Reference (CAD) side
# ------------------------------------------------------------------------------------------
@dataclass
class FaceReference:
    """The CAD model seen from one face (up axis ``k``, sign ``s``), sampled on the grid."""

    k: int
    s: int
    u_axis: int
    v_axis: int
    B: np.ndarray                 # 3x3, rows = (e_u, e_v, e_w) in the OBB frame
    res_mm: float
    shape: Tuple[int, int]        # (H, W)
    expected: np.ndarray          # (H, W) bool: CAD has material under this cell
    w_cell: np.ndarray            # (H, W) metres: CAD top surface, or the resting plane
    w_floor: float                # resting plane (metres, along e_w)
    height_m: float               # part height in this orientation
    cell_points: np.ndarray       # (H*W, 3) cell points in the OBB frame
    square: bool                  # in-plane extents (nearly) equal -> 90 deg symmetric view


class PartReference:
    """CAD model of one part in FoundationPose's OBB frame, with cached face grids.

    ``mesh`` is a trimesh.Trimesh in the *mesh* frame and ``to_origin`` the 4x4 transform that
    FoundationPose uses (``trimesh.bounds.oriented_bounds``). Passing ``to_origin=None``
    computes it, which is what the perception node does at start-up.
    """

    def __init__(self, name: str, mesh, to_origin: Optional[np.ndarray] = None,
                 res_mm: float = DEFAULT_RES_MM, margin_mm: float = DEFAULT_MARGIN_MM,
                 n_samples: Optional[int] = None, seed: int = 0):
        import trimesh

        self.name = name
        if to_origin is None:
            to_origin, _ = trimesh.bounds.oriented_bounds(mesh)
        self.to_origin = np.asarray(to_origin, dtype=float)
        m = mesh.copy()
        m.apply_transform(self.to_origin)
        lo, hi = m.bounds
        # OBB frame is centred on the box; recentre anyway in case to_origin came from elsewhere
        self.center_offset = (lo + hi) / 2.0
        self.extents = (hi - lo).astype(float)
        self.res_mm = float(res_mm)
        self.margin_mm = float(margin_mm)
        area_mm2 = float(m.area) * 1e6
        if n_samples is None:
            n_samples = int(min(2_000_000, max(200_000, 8 * area_mm2 / self.res_mm ** 2)))
        try:
            pts, _ = trimesh.sample.sample_surface(m, n_samples, seed=seed)
        except TypeError:          # trimesh < 3.21 has no seed argument
            np.random.seed(seed)
            pts, _ = trimesh.sample.sample_surface(m, n_samples)
        self.surface = np.asarray(pts, dtype=float) - self.center_offset   # (N, 3) OBB frame
        rng = np.random.default_rng(seed)
        keep = rng.choice(len(self.surface), size=min(25_000, len(self.surface)), replace=False)
        self.surface_sparse = self.surface[keep]
        self._faces: Dict[Tuple[int, int], FaceReference] = {}
        self.hash = hashlib.md5(np.round(self.extents, 5).tobytes() + self.to_origin.tobytes()).hexdigest()[:8]

    # -- face selection ---------------------------------------------------------------------
    def face_areas(self) -> np.ndarray:
        e = self.extents
        return np.array([e[1] * e[2], e[0] * e[2], e[0] * e[1]])

    def choose_face(self, dir_obj: np.ndarray) -> Tuple[int, int]:
        """Face whose outward normal is best seen along ``dir_obj`` (object -> camera, or "up")."""
        d = np.asarray(dir_obj, dtype=float)
        d = d / (np.linalg.norm(d) + 1e-12)
        vis = np.abs(d) * self.face_areas()
        k = int(np.argmax(vis))
        s = 1 if d[k] >= 0 else -1
        return k, s

    def key_for(self, k: int) -> str:
        """Model key: part name + its height (mm) in this resting orientation."""
        return f"{self.name}_h{int(round(self.extents[k] * 1000))}"

    # -- grid -------------------------------------------------------------------------------
    def face(self, k: int, s: int) -> FaceReference:
        if (k, s) in self._faces:
            return self._faces[(k, s)]
        e = self.extents
        others = [a for a in range(3) if a != k]
        # u = longer in-plane axis (ties -> lower index), v completes a right-handed frame
        u_axis = max(others, key=lambda a: (e[a], -a))
        v_axis = [a for a in others if a != u_axis][0]
        e_w = np.zeros(3)
        e_w[k] = s
        e_u = np.zeros(3)
        e_u[u_axis] = 1.0
        e_v = np.cross(e_w, e_u)
        B = np.stack([e_u, e_v, e_w])            # obj -> (u, v, w)

        res = self.res_mm / 1000.0
        mrg = self.margin_mm / 1000.0
        Eu, Ev = e[u_axis], e[v_axis]
        W = int(math.ceil((Eu + 2 * mrg) / res))
        H = int(math.ceil((Ev + 2 * mrg) / res))
        u0 = -(W * res) / 2.0
        v0 = (H * res) / 2.0

        uvw = self.surface @ B.T
        j = np.floor((uvw[:, 0] - u0) / res).astype(int)
        i = np.floor((v0 - uvw[:, 1]) / res).astype(int)
        ok = (i >= 0) & (i < H) & (j >= 0) & (j < W)
        top = np.full((H, W), -np.inf)
        np.maximum.at(top, (i[ok], j[ok]), uvw[ok, 2])
        occ = np.isfinite(top)
        # close sampling gaps inside the footprint (one cell)
        occ_closed = cv2.morphologyEx(occ.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
        if (occ_closed & ~occ).any():
            filled = cv2.dilate(np.where(occ, top, -1e3).astype(np.float32), np.ones((3, 3), np.uint8))
            top = np.where(occ_closed & ~occ, filled, top)
        expected = occ_closed
        w_floor = -e[k] / 2.0
        w_cell = np.where(expected, top, w_floor)

        jj, ii = np.meshgrid(np.arange(W), np.arange(H))
        u = u0 + (jj + 0.5) * res
        v = v0 - (ii + 0.5) * res
        uvw_cells = np.stack([u, v, w_cell], -1).reshape(-1, 3)
        cell_points = uvw_cells @ B          # back to the OBB frame (B is orthonormal)
        square = abs(Eu - Ev) <= 0.03 * max(Eu, Ev)
        ref = FaceReference(k, s, u_axis, v_axis, B, self.res_mm, (H, W), expected,
                            w_cell.astype(np.float64), w_floor, float(e[k]), cell_points, square)
        self._faces[(k, s)] = ref
        return ref


# ------------------------------------------------------------------------------------------
# Per-frame view
# ------------------------------------------------------------------------------------------
@dataclass
class CanonicalView:
    key: str
    rgb: np.ndarray               # (H, W, 3) uint8
    geom: np.ndarray              # (H, W, 3) uint8
    region: np.ndarray            # (H, W) bool
    residual_mm: np.ndarray       # (H, W) float32, NaN where unknown
    expected: np.ndarray          # (H, W) bool
    observed: np.ndarray          # (H, W) bool
    occluded: np.ndarray          # (H, W) bool (table cells hidden behind the part)
    depth_valid: np.ndarray       # (H, W) bool
    res_mm: float
    face: Tuple[int, int]
    square: bool
    info: dict = field(default_factory=dict)

    def arrays(self) -> dict:
        """Compact arrays for saving (np.savez_compressed)."""
        return dict(residual_mm=self.residual_mm.astype(np.float16), expected=self.expected,
                    observed=self.observed, occluded=self.occluded, depth_valid=self.depth_valid,
                    region=self.region)


def _project(P_cam: np.ndarray, K: np.ndarray):
    Z = P_cam[:, 2]
    Zs = np.where(Z > 1e-4, Z, np.nan)
    x = K[0, 0] * P_cam[:, 0] / Zs + K[0, 2]
    y = K[1, 1] * P_cam[:, 1] / Zs + K[1, 2]
    return x, y, Z


def _sample(color, depth, mask, K, T, face: FaceReference, ref: PartReference) -> dict:
    """Project every cell of ``face`` into the image with pose ``T`` and sample it."""
    H, W = face.shape
    Rm, t = T[:3, :3], T[:3, 3]
    P_cam = face.cell_points @ Rm.T + t
    x, y, Z = _project(P_cam, K)
    map_x = np.nan_to_num(x, nan=-1.0).reshape(H, W).astype(np.float32)
    map_y = np.nan_to_num(y, nan=-1.0).reshape(H, W).astype(np.float32)
    border = dict(borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    m8 = (np.asarray(mask) > 0).astype(np.uint8)
    observed = cv2.remap(m8, map_x, map_y, cv2.INTER_NEAREST, **border) > 0
    d = cv2.remap(np.ascontiguousarray(depth, dtype=np.float32), map_x, map_y, cv2.INTER_NEAREST, **border)

    # table cells hidden behind the part (the wrist camera looks down at an angle)
    occluded = np.zeros((H, W), bool)
    empty = ~face.expected
    if empty.any():
        S = ref.surface_sparse @ Rm.T + t
        sx, sy, _ = _project(S, K)
        good = np.isfinite(sx) & np.isfinite(sy)
        sx, sy = sx[good], sy[good]
        if len(sx):
            x0, y0 = int(np.floor(sx.min())) - 3, int(np.floor(sy.min())) - 3
            w_, h_ = int(np.ceil(sx.max())) - x0 + 4, int(np.ceil(sy.max())) - y0 + 4
            if 0 < w_ < 8000 and 0 < h_ < 8000:
                sil = np.zeros((h_, w_), np.uint8)
                sil[(sy - y0).astype(int), (sx - x0).astype(int)] = 1
                sil = cv2.morphologyEx(sil, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
                xi = np.round(map_x - x0).astype(int)
                yi = np.round(map_y - y0).astype(int)
                inside = (xi >= 0) & (xi < w_) & (yi >= 0) & (yi < h_)
                hit = np.zeros((H, W), bool)
                hit[inside] = sil[yi[inside], xi[inside]] > 0
                occluded = empty & hit
    return dict(map_x=map_x, map_y=map_y, Z=Z.reshape(H, W), observed=observed, d=d, occluded=occluded)


def _uv_grid(face: FaceReference) -> Tuple[np.ndarray, np.ndarray]:
    H, W = face.shape
    res = face.res_mm / 1000.0
    jj, ii = np.meshgrid(np.arange(W), np.arange(H))
    return -(W * res) / 2 + (jj + 0.5) * res, (H * res) / 2 - (ii + 0.5) * res


def _align_inplane(face: FaceReference, observed: np.ndarray, max_shift_mm: float = 15.0,
                   max_rot_deg: float = 20.0) -> Optional[np.ndarray]:
    """2-D rigid correction (u, v plane) that moves the CAD footprint onto ``observed``.

    Returns a 4x4 ``M`` in (u, v, w) coordinates with p_seen = M @ p_cad, or None. ECC
    (an intensity-based registration) on blurred masks is used: area-based, so a small defect
    barely moves it, and sub-pixel accurate.
    """
    H, W = face.shape
    if observed.sum() < 0.3 * face.expected.sum():
        return None
    sig = max(1.0, 1.0 / face.res_mm)
    tmpl = cv2.GaussianBlur(face.expected.astype(np.float32), (0, 0), sig)
    inp = cv2.GaussianBlur(observed.astype(np.float32), (0, 0), sig)
    # coarse start from image moments: centroid shift (+ principal-axis angle for elongated parts)

    def mom(m):
        ys, xs = np.nonzero(m)
        c = np.array([xs.mean(), ys.mean()])
        cov = np.cov(np.stack([xs - c[0], ys - c[1]]))
        ev, evec = np.linalg.eigh(cov)
        return c, ev, evec[:, 1]
    ce, eve, ae = mom(face.expected)
    co, _, ao = mom(observed)
    th = 0.0
    if eve[1] > 1.3 * eve[0]:
        th = math.atan2(ao[1], ao[0]) - math.atan2(ae[1], ae[0])
        th = (th + math.pi / 2) % math.pi - math.pi / 2         # axis, not direction
        if abs(math.degrees(th)) > max_rot_deg:
            th = 0.0
    c_, s_ = math.cos(th), math.sin(th)
    Rp = np.array([[c_, -s_], [s_, c_]])
    W0 = np.hstack([Rp, (co - Rp @ ce)[:, None]]).astype(np.float32)
    try:
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
        _, Wm = cv2.findTransformECC(tmpl, inp, W0, cv2.MOTION_EUCLIDEAN, crit, None, 5)
    except cv2.error:
        Wm = W0
    # pixel warp -> metric rigid transform via three reference points
    r = face.res_mm / 1000.0
    u0, v0 = -(W * r) / 2, (H * r) / 2
    P = np.array([[0.0, 0.0], [0.02, 0.0], [0.0, 0.02]])
    pix = np.stack([(P[:, 0] - u0) / r - 0.5, (v0 - P[:, 1]) / r - 0.5], 1)
    pw = pix @ Wm[:, :2].T + Wm[:, 2]
    Q = np.stack([u0 + (pw[:, 0] + 0.5) * r, v0 - (pw[:, 1] + 0.5) * r], 1)
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    R2 = Vt.T @ U.T
    if np.linalg.det(R2) < 0:
        return None
    t2 = qc - R2 @ pc
    if np.linalg.norm(t2) * 1000 > max_shift_mm or abs(math.degrees(math.atan2(R2[1, 0], R2[0, 0]))) > max_rot_deg:
        return None
    M = np.eye(4)
    M[:2, :2], M[:2, 3] = R2, t2
    return M


def _refine_pose(depth, mask, K, T, face: FaceReference, max_pts: int = 40000,
                 tol_mm: float = 2.5) -> Tuple[Optional[np.ndarray], dict]:
    """Height and tilt correction from the measured surface (4x4 in (u, v, w), p_assumed = C @ p_true).

    Depth pixels inside the mask are back-projected into the part's (u, v, w) frame. Points
    that sit on the CAD surface (within a few mm of a robust height offset) are kept. That drops
    the side walls the tilted camera sees, the table and most of any defect. A trimmed plane
    fit of their height error gives the z offset and the tilt.
    """
    ys, xs = np.nonzero((np.asarray(mask) > 0) & (depth > 0))
    if len(xs) < 200:
        return None, {}
    if len(xs) > max_pts:
        sel = np.random.default_rng(0).choice(len(xs), max_pts, replace=False)
        xs, ys = xs[sel], ys[sel]
    z = depth[ys, xs].astype(float)
    Pc = np.stack([(xs - K[0, 2]) / K[0, 0] * z, (ys - K[1, 2]) / K[1, 1] * z, z], 1)
    P = (Pc - T[:3, 3]) @ T[:3, :3] @ face.B.T          # (u, v, w) in the assumed part frame
    H, W = face.shape
    r = face.res_mm / 1000.0
    j = np.floor((P[:, 0] + W * r / 2) / r).astype(int)
    i = np.floor((H * r / 2 - P[:, 1]) / r).astype(int)
    ok = (i >= 0) & (i < H) & (j >= 0) & (j < W)
    P, i, j = P[ok], i[ok], j[ok]
    inside = face.expected[i, j]
    if inside.sum() < 100:
        return None, {}
    dw = P[:, 2] - face.w_cell[i, j]                      # height error vs CAD surface (m)
    upper = inside & (P[:, 2] > face.w_floor + 0.5 * face.height_m)
    if upper.sum() < 100:
        return None, {}
    off = float(np.median(dw[upper]))
    on = inside & (np.abs(dw - off) < 3 * tol_mm / 1000.0)
    A = np.stack([np.ones(on.sum()), P[on, 0], P[on, 1]], 1)
    y = dw[on]
    keep = np.ones(len(y), bool)
    coef = np.array([off, 0.0, 0.0])
    for _ in range(3):
        coef, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
        dev = np.abs(y - A @ coef)
        keep = dev <= max(np.quantile(dev, 0.8), 1e-4)
    a, b, c = (float(x) for x in coef)
    # small rotation: w' = w + wu*v - wv*u  ->  wu = c, wv = -b
    Rc, _ = cv2.Rodrigues(np.array([c, -b, 0.0]))
    C_tilt = np.eye(4)
    C_tilt[:3, :3], C_tilt[2, 3] = Rc, a
    diag = dict(z_offset_mm=a * 1000, tilt_deg=float(np.degrees(np.arctan(np.hypot(b, c)))),
                n_surface_pts=int(keep.sum()))
    return C_tilt, diag


def _smooth_residual(residual: np.ndarray, valid_region: np.ndarray, k: int = 5) -> Tuple[np.ndarray, float]:
    """Median-filtered residual (NaN kept) and its robust noise level (mm) inside ``valid_region``."""
    r = np.nan_to_num(residual, nan=0.0).astype(np.float32)
    rs = cv2.medianBlur(r, k)
    rs[~np.isfinite(residual)] = np.nan
    sel = valid_region & np.isfinite(rs)
    sigma = float(1.4826 * np.median(np.abs(rs[sel] - np.median(rs[sel])))) if sel.sum() > 50 else 0.5
    return rs, sigma


def _align_image(mask, K, T, face: FaceReference, ref: PartReference, pad: int = 24,
                 max_shift_mm: float = 15.0, max_rot_deg: float = 20.0) -> Optional[np.ndarray]:
    """In-plane (x, y, yaw) correction by matching the projected CAD silhouette to the mask.

    Matching happens in the camera image, where the whole silhouette (top face plus the side
    walls the camera sees) moves with any in-plane pose error. In canonical space a shift
    towards the camera hides behind the wall. The image warp (ECC, Euclidean) is mapped back
    onto the part's top plane. Returns 4x4 M in (u, v, w) with p_seen = M @ p_cad, or None.
    """
    m8 = np.asarray(mask) > 0
    ys, xs = np.nonzero(m8)
    if len(xs) < 200:
        return None
    Rm, t = T[:3, :3], T[:3, 3]
    sx, sy, _ = _project(ref.surface @ Rm.T + t if len(ref.surface) < 300_000 else ref.surface_sparse @ Rm.T + t, K)
    ok = np.isfinite(sx) & np.isfinite(sy)
    sx, sy = sx[ok], sy[ok]
    x0 = int(min(xs.min(), sx.min())) - pad
    y0 = int(min(ys.min(), sy.min())) - pad
    x1 = int(max(xs.max(), sx.max())) + pad
    y1 = int(max(ys.max(), sy.max())) + pad
    Hm, Wm_ = m8.shape
    if x1 - x0 > 4000 or y1 - y0 > 4000:
        return None
    sil = np.zeros((y1 - y0, x1 - x0), np.uint8)
    sil[(sy - y0).astype(int), (sx - x0).astype(int)] = 1
    sil = cv2.morphologyEx(sil, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    crop = np.zeros_like(sil)
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(Wm_, x1), min(Hm, y1)
    crop[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0] = m8[cy0:cy1, cx0:cx1]
    tmpl = cv2.GaussianBlur(sil.astype(np.float32), (0, 0), 1.5)
    inp = cv2.GaussianBlur(crop.astype(np.float32), (0, 0), 1.5)
    try:
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
        _, W = cv2.findTransformECC(tmpl, inp, np.eye(2, 3, dtype=np.float32), cv2.MOTION_EUCLIDEAN, crit, None, 5)
    except cv2.error:
        return None
    # three points on the top plane -> pixels -> warp -> rays -> back onto the top plane
    w_top = float(np.max(face.w_cell[face.expected])) if face.expected.any() else 0.0
    P_uvw = np.array([[0.0, 0.0, w_top], [0.03, 0.0, w_top], [0.0, 0.03, w_top]])
    Pc = (P_uvw @ face.B) @ Rm.T + t
    px = np.stack([K[0, 0] * Pc[:, 0] / Pc[:, 2] + K[0, 2] - x0, K[1, 1] * Pc[:, 1] / Pc[:, 2] + K[1, 2] - y0], 1)
    pw = px @ W[:, :2].T + W[:, 2]
    rays = np.stack([(pw[:, 0] + x0 - K[0, 2]) / K[0, 0], (pw[:, 1] + y0 - K[1, 2]) / K[1, 1], np.ones(3)], 1)
    o = face.B @ (Rm.T @ -t)
    d = (rays @ Rm) @ face.B.T
    lam = (w_top - o[2]) / d[:, 2]
    Q = o[None, :2] + lam[:, None] * d[:, :2]
    P2 = P_uvw[:, :2]
    pc, qc = P2.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P2 - pc).T @ (Q - qc))
    R2 = Vt.T @ U.T
    if np.linalg.det(R2) < 0:
        return None
    t2 = qc - R2 @ pc
    if np.linalg.norm(t2) * 1000 > max_shift_mm or abs(math.degrees(math.atan2(R2[1, 0], R2[0, 0]))) > max_rot_deg:
        return None
    M = np.eye(4)
    M[:2, :2], M[:2, 3] = R2, t2
    return M


def _fit_plane(residual: np.ndarray, cells: np.ndarray, u: np.ndarray, v: np.ndarray, iters: int = 3,
               keep: float = 0.8) -> Optional[np.ndarray]:
    """Trimmed least-squares plane a + b*u + c*v through the residual (pose z/tilt error, depth bias)."""
    sel = cells & np.isfinite(residual)
    if sel.sum() < 50:
        return None
    A = np.stack([np.ones(sel.sum()), u[sel], v[sel]], 1)
    r = residual[sel].astype(float)
    w = np.ones(len(r), bool)
    coef = np.zeros(3)
    for _ in range(iters):
        coef, *_ = np.linalg.lstsq(A[w], r[w], rcond=None)
        dev = np.abs(r - A @ coef)
        w = dev <= np.quantile(dev, keep)
    return coef


def canonicalize(color: np.ndarray, depth: np.ndarray, mask: np.ndarray, K: np.ndarray,
                 T_cam_obj: np.ndarray, ref: PartReference, up_hint_cam: Optional[np.ndarray] = None,
                 residual_range_mm: float = RESIDUAL_RANGE_MM, refine: bool = True,
                 edge_band_mm: float = EDGE_BAND_MM) -> CanonicalView:
    """Resample one frame into the part's canonical top view.

    color      (H, W, 3) uint8 (RGB or BGR, passed through unchanged)
    depth      (H, W) float metres, 0 = invalid (aligned to colour)
    mask       (H, W) bool/uint8 SAM mask of the part
    K          3x3 colour intrinsics
    T_cam_obj  4x4 pose of the OBB-centre frame in the OpenCV camera frame
               (``pose @ inv(to_origin)`` in foundationpose_ros_multi.py)
    up_hint_cam optional "up" direction (table normal) in the camera frame; without it the
               face best seen by the camera is used.
    refine     correct small pose errors before sampling: z and tilt from the measured top
               surface, x, y and yaw by matching the projected CAD silhouette to the mask in
               the image (both iterated), then remove any remaining depth bias with a trimmed
               plane fit to the residual.
    edge_band_mm  within this distance of the CAD outline the mask edge is not trusted
               (SAM masks are off by a pixel or two, poses by a fraction of a mm): the colour
               image shows the CAD outline there and the occupancy channel is neutral.
    """
    T = np.asarray(T_cam_obj, dtype=float).copy()
    K = np.asarray(K, dtype=float)
    Rm, t = T[:3, :3], T[:3, 3]
    if up_hint_cam is not None:
        d_obj = Rm.T @ np.asarray(up_hint_cam, dtype=float)
    else:
        d_obj = -Rm.T @ t                     # object -> camera, in the object frame
    k, s = ref.choose_face(d_obj)
    face = ref.face(k, s)
    H, W = face.shape
    info = dict(face_k=k, face_s=s, cam_dist_m=float(np.linalg.norm(t)),
                view_angle_deg=float(np.degrees(np.arccos(np.clip(abs(d_obj[k]) / (np.linalg.norm(d_obj) + 1e-12), 0, 1)))))

    if refine:
        Bh = np.eye(4)
        Bh[:3, :3] = face.B
        Ctot = np.eye(4)
        dg = {}
        dep = np.asarray(depth, dtype=np.float32)
        for _ in range(4):
            # (a) height + tilt from points on the measured top surface
            C, dg = _refine_pose(dep, mask, K, T, face)
            if C is not None:
                T = T @ (Bh.T @ C @ Bh)
                Ctot = Ctot @ C
            # (b) x, y, yaw: match the projected CAD silhouette to the mask in the image
            M = _align_image(mask, K, T, face, ref)
            if M is None:
                break
            T = T @ (Bh.T @ M @ Bh)
            Ctot = Ctot @ M
            if np.linalg.norm(M[:2, 3]) < 1e-4 and abs(M[1, 0]) < 2e-3:
                break
        info.update(refine_shift_mm=float(np.linalg.norm(Ctot[:3, 3]) * 1000),
                    refine_rot_deg=float(np.degrees(np.arccos(np.clip((np.trace(Ctot[:3, :3]) - 1) / 2, -1, 1)))),
                    refine_last_tilt_deg=float(dg.get("tilt_deg", np.nan)),
                    refine_surface_pts=int(dg.get("n_surface_pts", 0)))
    S = _sample(color, depth, mask, K, T, face, ref)

    observed, occluded, d, Zg = S["observed"], S["occluded"], S["d"], S["Z"]
    b = max(1, int(round(edge_band_mm / face.res_mm)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * b + 1, 2 * b + 1))
    if occluded.any():   # the edge of the hidden table region is as uncertain as the part outline
        occluded = ~face.expected & (cv2.dilate(occluded.astype(np.uint8), ker) > 0)
    border = dict(borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    rgb = cv2.remap(np.ascontiguousarray(color), S["map_x"], S["map_y"], cv2.INTER_LINEAR, **border)
    depth_valid = d > 0
    residual = np.where(depth_valid, (d - Zg) * 1000.0, np.nan).astype(np.float32)
    residual[occluded] = np.nan
    if refine:
        u, v = _uv_grid(face)
        m = max(1, int(round(3.0 / face.res_mm)))
        interior = cv2.erode(face.expected.astype(np.uint8), np.ones((2 * m + 1, 2 * m + 1), np.uint8)) > 0
        coef = _fit_plane(residual, interior & observed & depth_valid, u, v)
        if coef is not None:
            residual = (residual - (coef[0] + coef[1] * u + coef[2] * v)).astype(np.float32)
            info.update(plane_offset_mm=float(coef[0]),
                        plane_tilt_deg=float(np.degrees(np.arctan(np.hypot(coef[1], coef[2]) / 1000.0))))
    # Depth overrules the SAM mask wherever it is valid: material at the CAD surface counts as
    # part even if the mask missed it, and table depth counts as background even if the mask
    # spilled over. The mask only decides where depth is missing (dropouts, depth edges).
    rs, sig = _smooth_residual(residual, face.expected & observed)
    tol = max(3.0, 4.0 * sig)
    fin = np.isfinite(rs)
    on_surface = face.expected & fin & (np.abs(rs) < tol)
    on_table = ~face.expected & fin & (rs > -tol)
    observed = (observed | on_surface) & ~on_table
    info["mask_depth_disagree"] = float(((S["observed"] != observed) & face.expected).sum() / max(1, face.expected.sum()))

    exp8 = face.expected.astype(np.uint8)
    inner_band = face.expected & ~(cv2.erode(exp8, ker) > 0)
    outer_band = ~face.expected & (cv2.dilate(exp8, ker) > 0)
    band = inner_band | outer_band
    show = (observed & ~occluded & ~band) | inner_band
    rgb[~show] = 0

    # geometry image
    rr = float(residual_range_mm)
    res0 = np.nan_to_num(residual, nan=0.0)
    ch0 = np.clip(128.0 + res0 * (127.0 / rr), 0, 255)
    ch1 = np.full((H, W), 128.0)
    ch1[face.expected & ~observed] = 255.0
    ch1[~face.expected & observed & ~occluded] = 0.0
    ch1[band] = 128.0
    h_part_mm = face.height_m * 1000.0
    h_meas = (face.w_cell - face.w_floor) * 1000.0 - res0
    ch2 = np.where(np.isfinite(residual), np.clip(h_meas / max(h_part_mm, 1e-6), 0, 1) * 255.0, 0.0)
    geom = np.stack([ch0, ch1, ch2], -1).astype(np.uint8)

    r = max(1, int(round(1.5 / face.res_mm)))
    region = cv2.dilate((face.expected | (observed & ~occluded)).astype(np.uint8),
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0

    mx, my = S["map_x"], S["map_y"]
    in_view = np.isfinite(Zg) & (mx >= 0) & (my >= 0) & (mx < color.shape[1] - 1) & (my < color.shape[0] - 1)
    n_exp = max(1, face.expected.sum())
    info.update(coverage=float((in_view & face.expected).sum() / n_exp),
                observed_ratio=float((observed & face.expected).sum() / n_exp),
                depth_valid_ratio=float((depth_valid & face.expected).sum() / n_exp))
    view = CanonicalView(ref.key_for(k), rgb, geom, region, residual, face.expected.copy(), observed,
                         occluded, depth_valid, face.res_mm, (k, s), face.square, info)
    view.T_used = T
    return view


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max(1, (a | b).sum()))


# ------------------------------------------------------------------------------------------
# Weight-free geometric score (interpretable guard / baseline)
# ------------------------------------------------------------------------------------------
def defect_mask(view: CanonicalView, depth_tol_mm: float = 1.5, margin_mm: float = 1.5) -> np.ndarray:
    """Cells that disagree with the CAD model by more than the tolerances.

    Depth tolerance = max(``depth_tol_mm``, 4 x the frame's own residual noise), so a noisier
    camera or a farther part does not light up the whole surface.
    """
    m = max(1, int(round(margin_mm / view.res_mm)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * m + 1, 2 * m + 1))
    exp8 = view.expected.astype(np.uint8)
    interior = cv2.erode(exp8, ker) > 0
    outside = cv2.dilate(exp8, ker) == 0
    res_f, sig = _smooth_residual(view.residual_mm.astype(np.float32), interior & view.observed)
    tol = max(depth_tol_mm, 4.0 * sig)
    deep = interior & view.observed & view.depth_valid & (np.abs(np.nan_to_num(res_f, nan=0.0)) > tol)
    missing = interior & ~view.observed
    extra = outside & view.observed & ~view.occluded
    bad = (deep | missing | extra).astype(np.uint8)
    bad = cv2.morphologyEx(bad, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return bad > 0


def blob_score(view: CanonicalView, **kw) -> float:
    """Area (mm^2) of the largest connected region that disagrees with the CAD model."""
    bad = defect_mask(view, **kw).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(bad, connectivity=8)
    if n <= 1:
        return 0.0
    return float(stats[1:, cv2.CC_STAT_AREA].max() * view.res_mm ** 2)


def rotations_for(view_square: bool, rot180: bool = True) -> Tuple[int, ...]:
    """Training-time rotations (multiples of 90 deg) that leave a GOOD part GOOD.

    180 deg covers the pose ambiguity of symmetric parts (FoundationPose may flip yaw by 180);
    square faces (cube, upright cylinder) also get 90 / 270.
    """
    if view_square:
        return (0, 1, 2, 3)
    return (0, 2) if rot180 else (0,)
