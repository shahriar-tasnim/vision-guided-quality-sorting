"""Synthetic GOOD / DEFECT inspection data from the MuJoCo digital twin.

The twin's own DEFECT parts carry only painted markers. Here defects are real geometry, cut
out of the part with mesh booleans (trimesh + manifold3d):

    box parts (cube, rectangle):  corner_chip, edge_notch, top_dent, through_hole
    cylinder:                     rim_chip, top_dent, through_hole

with three severities (subtle / medium / large). Each part is placed at a random spot and yaw
inside the inspection ROI and seen by the calibrated wrist D435i at INSPECTION_POSITION. Every
frame gets fresh D435-style depth noise, a jittered "SAM" mask and a pose from the twin's
model-based estimator (ICP on the noisy depth, about 1-2 mm error). Each frame goes through
``NodeHooks``, the code path the real perception node uses, so the output folder has the same
layout as a real logging session.

    python -m learned_inspection.twin_synth --out ~/li_twin/train --parts rectangle --n-good 40
    python -m learned_inspection.twin_synth --out ~/li_twin/test  --parts rectangle --n-good 30 --n-defect 30 --seed 1

Use it to test the pipeline end to end without the robot, and to see which defect sizes the
camera can resolve at all. It is not a replacement for real GOOD images (see README).
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "digital_twin"))
os.environ.setdefault("MUJOCO_GL", "egl")

SEVERITY_MM = {"subtle": (3.0, 5.0), "medium": (5.0, 9.0), "large": (9.0, 14.0)}
DENT_DEPTH_MM = {"subtle": (1.5, 2.5), "medium": (2.5, 4.0), "large": (4.0, 7.0)}
BOX_DEFECTS = ("corner_chip", "edge_notch", "top_dent", "through_hole")
CYL_DEFECTS = ("rim_chip", "top_dent", "through_hole")


# ------------------------------------------------------------------------------------------
# Geometry
# ------------------------------------------------------------------------------------------
def good_mesh(kind: str):
    import trimesh
    from xarm5_twin import cell_config as C
    p = C.PARTS[kind]
    if p["shape"] == "box":
        return trimesh.creation.box(p["size"])
    d, h = p["size"]
    return trimesh.creation.cylinder(radius=d / 2, height=h, sections=96)


def defect_mesh(kind: str, defect: str, severity: str, rng: np.random.Generator):
    """GOOD mesh minus a cutter. Returns (mesh, description)."""
    import trimesh
    from trimesh.transformations import rotation_matrix, translation_matrix
    from xarm5_twin import cell_config as C
    p = C.PARTS[kind]
    g = good_mesh(kind)
    s = rng.uniform(*SEVERITY_MM[severity]) / 1000.0
    if p["shape"] == "box":
        ex, ey, ez = p["size"]
    else:
        ex = ey = p["size"][0]
        ez = p["size"][1]
    top = ez / 2

    def box_cut(size, center, yaw=0.0):
        T = translation_matrix(center) @ rotation_matrix(yaw, [0, 0, 1])
        return trimesh.creation.box(size, transform=T)

    if defect == "corner_chip":
        sx, sy = rng.choice([-1, 1]), rng.choice([-1, 1])
        a, b = s * rng.uniform(0.8, 1.2), s * rng.uniform(0.8, 1.2)
        c = ez * rng.uniform(0.35, 1.0)
        yaw = rng.choice([0.0, math.pi / 4])
        cut = box_cut((2 * a, 2 * b, 2 * c), (sx * ex / 2, sy * ey / 2, top), yaw)
        desc = dict(size_mm=round(s * 1000, 1), depth_mm=round(c * 1000, 1))
    elif defect == "edge_notch":
        if rng.random() < 0.5:   # long edge (y = +-ey/2)
            x = rng.uniform(-0.35, 0.35) * ex
            center = (x, rng.choice([-1, 1]) * ey / 2, top)
            size = (s, 2 * s * rng.uniform(0.5, 0.9), 2 * ez * rng.uniform(0.35, 1.0))
        else:                    # short edge (x = +-ex/2)
            y = rng.uniform(-0.35, 0.35) * ey
            center = (rng.choice([-1, 1]) * ex / 2, y, top)
            size = (2 * s * rng.uniform(0.5, 0.9), s, 2 * ez * rng.uniform(0.35, 1.0))
        cut = box_cut(size, center)
        desc = dict(size_mm=round(s * 1000, 1))
    elif defect == "rim_chip":
        R = ex / 2
        th = rng.uniform(0, 2 * math.pi)
        c = ez * rng.uniform(0.1, 0.3)
        cut = box_cut((2 * s * 0.8, s, 2 * c), (R * math.cos(th), R * math.sin(th), top), th)
        desc = dict(size_mm=round(s * 1000, 1), depth_mm=round(c * 1000, 1))
    elif defect in ("top_dent", "through_hole"):
        r = s / 2 * rng.uniform(0.9, 1.3)
        lim_x, lim_y = ex / 2 - r - 0.004, ey / 2 - r - 0.004
        for _ in range(100):
            x, y = rng.uniform(-lim_x, lim_x), rng.uniform(-lim_y, lim_y)
            if p["shape"] == "box" or math.hypot(x, y) < ex / 2 - r - 0.004:
                break
        if defect == "top_dent":
            dd = rng.uniform(*DENT_DEPTH_MM[severity]) / 1000.0
            cut = trimesh.creation.cylinder(radius=r, height=2 * dd, sections=48, transform=translation_matrix((x, y, top)))
            desc = dict(diameter_mm=round(2 * r * 1000, 1), depth_mm=round(dd * 1000, 1))
        else:
            cut = trimesh.creation.cylinder(radius=r, height=2 * ez, sections=48, transform=translation_matrix((x, y, 0)))
            desc = dict(diameter_mm=round(2 * r * 1000, 1))
    else:
        raise ValueError(defect)
    m = g.difference(cut, engine="manifold")
    return m, desc


# ------------------------------------------------------------------------------------------
# Scene
# ------------------------------------------------------------------------------------------
class TwinInspector:
    """One part in the cell, the robot at the inspection pose, the wrist camera rendering."""

    def __init__(self, kind: str, mesh, x_mm: float, y_mm: float, yaw_deg: float, rgba, depth_sigma: float, seed: int):
        import mujoco
        from xarm5_twin import cell_config as C
        from xarm5_twin.kinematics import XArm5IK
        from xarm5_twin.perception import SimWristCamera
        from xarm5_twin.pose_estimation import DepthNoise, ModelPoseEstimator
        from xarm5_twin.scene import HOME_Q_GUESS, SCENE_XML, PartSpec, _add_bins

        self.mujoco = mujoco
        self.part = PartSpec(kind, x_mm, y_mm, yaw_deg)
        spec = mujoco.MjSpec.from_file(str(SCENE_XML))
        _add_bins(spec)
        spec.add_mesh(name="part_mesh", uservert=np.asarray(mesh.vertices).ravel().tolist(),
                      userface=np.asarray(mesh.faces).ravel().tolist())
        z_rest = -float(mesh.bounds[0][2]) + 0.0002          # bottom face on the table
        yaw = math.radians(yaw_deg)
        body = spec.worldbody.add_body(name=self.part.body_name, pos=[x_mm / 1000, y_mm / 1000, z_rest],
                                       quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="part_mesh", rgba=list(rgba), contype=0, conaffinity=0)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        ik = XArm5IK(self.model)
        self.data.qpos[ik.qadr] = ik.solve(C.INSPECTION_POSITION, HOME_Q_GUESS).q
        mujoco.mj_forward(self.model, self.data)
        self.cam = SimWristCamera(self.model)
        self.est = ModelPoseEstimator(self.cam, noise=DepthNoise(sigma_at_half_m=depth_sigma), seed=seed)
        self.rgb, self.depth, seg = self.cam.capture(self.data)
        self.mask = self.cam.part_masks(seg, [self.part])[self.part.body_name]

    def T_cv_world(self) -> np.ndarray:
        cid = self.cam.cam_id
        R = self.data.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, self.data.cam_xpos[cid]
        return np.linalg.inv(T)

    def frame(self, rng: np.random.Generator):
        """(color, noisy depth, jittered mask, K, T_cam_obj estimated, pose error dict) or None."""
        import cv2
        from xarm5_twin.pose_estimation import body_T
        depth = self.est.noisy_depth(self.depth)
        m = self.mask.astype(np.uint8)
        r = int(rng.integers(0, 3))
        if r:
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
            m = cv2.erode(m, ker) if rng.random() < 0.5 else cv2.dilate(m, ker)
        bid = self.model.body(self.part.body_name).id
        T_true = body_T(self.data, bid)
        est = self.est.estimate(self.part, self.data, depth, m > 0, T_true=T_true)
        if est is None:
            return None
        T_cam_obj = self.T_cv_world() @ est.T_body
        return self.rgb, depth, m > 0, self.cam.K, T_cam_obj, dict(pos_err_mm=est.pos_err_mm, rot_err_deg=est.rot_err_deg)

    def close(self):
        self.cam.close()


# ------------------------------------------------------------------------------------------
def generate(out: str, parts, n_good: int, n_defect: int, frames: int, seed: int, yaw_range: float,
             depth_sigma: float, severities=("subtle", "medium", "large"), defects: Optional[Tuple[str, ...]] = None) -> None:
    from xarm5_twin import cell_config as C
    from xarm5_twin.scene import sample_layout
    from .node_hooks import NodeHooks

    rng = np.random.default_rng(seed)
    prng = random.Random(seed)
    hooks = NodeHooks(log_dir=out, log_label="ask", log_every=1, save_raw=False, log=lambda s: None)
    jobs = [("GOOD", None, None)] * n_good
    for i in range(n_defect):
        jobs.append(("DEFECT", None, severities[i % len(severities)]))
    order = rng.permutation(len(jobs))
    t0 = time.time()
    for n, j in enumerate(order):
        label, _, sev = jobs[j]
        kind = parts[n % len(parts)]
        if label == "GOOD":
            mesh, dtype, desc = good_mesh(kind), None, {}
        else:
            pool = defects or (BOX_DEFECTS if C.PARTS[kind]["shape"] == "box" else CYL_DEFECTS)
            dtype = str(pool[int(rng.integers(len(pool)))])
            mesh, desc = defect_mesh(kind, dtype, sev, rng)
        (x, y), = sample_layout(1, prng)
        yaw = float(rng.uniform(-yaw_range, yaw_range))
        rgba = np.clip(np.array(C.PARTS[kind]["rgba"]) * np.array([*([rng.uniform(0.9, 1.1)] * 3), 1.0]), 0, 1)
        scene = TwinInspector(kind, mesh, x, y, yaw, rgba, depth_sigma, seed=int(rng.integers(1 << 30)))
        hooks.begin()
        errs = []
        ref_mesh = good_mesh(kind)
        for f in range(frames):
            fr = scene.frame(rng)
            if fr is None:
                continue
            color, depth, mask, K, T, err = fr
            errs.append(err)
            hooks.on_frame(color, depth, mask, K, T, kind, ref_mesh, np.eye(4), extra=dict(pose_err=err))
        scene.close()
        info = dict(source="twin_synth", defect_type=dtype, severity=sev, defect=desc,
                    placement=dict(x_mm=x, y_mm=y, yaw_deg=yaw),
                    pose_err_mm=float(np.mean([e["pos_err_mm"] for e in errs])) if errs else None)
        hooks.finish(label, info)
        if (n + 1) % 10 == 0 or n + 1 == len(order):
            print(f"  {n + 1}/{len(order)} parts ({time.time() - t0:.0f}s)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", nargs="+", default=["rectangle"], choices=["rectangle", "cube", "cylinder"])
    ap.add_argument("--n-good", type=int, default=30)
    ap.add_argument("--n-defect", type=int, default=0)
    ap.add_argument("--frames", type=int, default=3, help="frames per part (fresh noise / mask / pose each)")
    ap.add_argument("--severities", nargs="+", default=["subtle", "medium", "large"], choices=list(SEVERITY_MM))
    ap.add_argument("--defects", nargs="*", help="restrict defect types")
    ap.add_argument("--yaw-range", type=float, default=20.0, help="random yaw +- deg")
    ap.add_argument("--depth-sigma", type=float, default=0.0025,
                    help="depth noise std at 0.5 m (m); grows with z^2. Twin default is 0.0012")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    generate(a.out, a.parts, a.n_good, a.n_defect, a.frames, a.seed, a.yaw_range, a.depth_sigma,
             tuple(a.severities), tuple(a.defects) if a.defects else None)


if __name__ == "__main__":
    main()
