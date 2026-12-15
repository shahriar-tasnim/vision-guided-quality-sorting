"""Tests for learned_inspection, using the MuJoCo twin as the camera.

    cd <repo> && MUJOCO_GL=egl python -m pytest -q learned_inspection/tests      (osmesa in CI)
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

ts = pytest.importorskip("learned_inspection.twin_synth")
from learned_inspection.canonical import PartReference, blob_score, canonicalize  # noqa: E402
from learned_inspection.dataset import load_samples, read_frame  # noqa: E402
from learned_inspection.node_hooks import NodeHooks  # noqa: E402


def _true_pose(sc):
    from xarm5_twin.pose_estimation import body_T
    return sc.T_cv_world() @ body_T(sc.data, sc.model.body(sc.part.body_name).id)


@pytest.fixture(scope="module")
def rect_ref():
    return PartReference("rectangle", ts.good_mesh("rectangle"), np.eye(4))


def test_true_pose_gives_aligned_view(rect_ref):
    sc = ts.TwinInspector("rectangle", ts.good_mesh("rectangle"), 300, 40, 10.0, (0.6, 0.1, 0.1, 1), 0.0025, 0)
    v = canonicalize(sc.rgb, sc.depth, sc.mask, sc.cam.K, _true_pose(sc), rect_ref, refine=False)
    sc.close()
    e, o = v.expected, v.observed & ~v.occluded
    assert v.key == "rectangle_h30"
    assert (e & o).sum() / (e | o).sum() > 0.97
    assert abs(np.nanmedian(v.residual_mm[e & v.depth_valid])) < 0.5


def test_view_is_pose_invariant(rect_ref):
    views = []
    for x, y, yaw in ((260, -60, -15.0), (340, 120, 15.0)):
        sc = ts.TwinInspector("rectangle", ts.good_mesh("rectangle"), x, y, yaw, (0.6, 0.1, 0.1, 1), 0.0025, 0)
        views.append(canonicalize(sc.rgb, sc.depth, sc.mask, sc.cam.K, _true_pose(sc), rect_ref, refine=False))
        sc.close()
    a, b = (v.observed & ~v.occluded for v in views)
    assert views[0].rgb.shape == views[1].rgb.shape
    assert (a & b).sum() / (a | b).sum() > 0.97


def test_refinement_recovers_pose_error(rect_ref):
    sc = ts.TwinInspector("rectangle", ts.good_mesh("rectangle"), 300, 40, 0.0, (0.6, 0.1, 0.1, 1), 0.0025, 0)
    T = _true_pose(sc).copy()
    Rz = np.array([[np.cos(0.08), -np.sin(0.08), 0], [np.sin(0.08), np.cos(0.08), 0], [0, 0, 1]])  # ~4.6 deg
    T[:3, :3] = T[:3, :3] @ Rz
    T[:3, 3] += T[:3, :3] @ np.array([0.003, -0.002, 0.002])
    raw = canonicalize(sc.rgb, sc.depth, sc.mask, sc.cam.K, T, rect_ref, refine=False)
    ref = canonicalize(sc.rgb, sc.depth, sc.mask, sc.cam.K, T, rect_ref, refine=True)
    sc.close()

    def iou(v):
        e, o = v.expected, v.observed & ~v.occluded
        return (e & o).sum() / (e | o).sum()
    assert iou(ref) > 0.97 > iou(raw)


def test_blob_score_separates_a_chip(rect_ref):
    rng = np.random.default_rng(0)
    scores = {}
    for name, mesh in (("good", ts.good_mesh("rectangle")),
                       ("chip", ts.defect_mesh("rectangle", "corner_chip", "large", rng)[0])):
        sc = ts.TwinInspector("rectangle", mesh, 300, 40, 5.0, (0.6, 0.1, 0.1, 1), 0.0025, 0)
        scores[name] = blob_score(canonicalize(sc.rgb, sc.depth, sc.mask, sc.cam.K, _true_pose(sc), rect_ref))
        sc.close()
    assert scores["good"] < 10.0 < scores["chip"]


def test_hooks_logger_roundtrip(tmp_path):
    hooks = NodeHooks(log_dir=str(tmp_path), log_label="ask", log_every=1, log=lambda s: None)
    sc = ts.TwinInspector("rectangle", ts.good_mesh("rectangle"), 300, 40, 0.0, (0.6, 0.1, 0.1, 1), 0.0025, 0)
    hooks.begin()
    for _ in range(2):
        hooks.on_frame(sc.rgb, sc.depth, sc.mask, sc.cam.K, _true_pose(sc), "rectangle", ts.good_mesh("rectangle"), np.eye(4))
    sc.close()
    is_good, info = hooks.decide(True, 1.0, "GOOD", {})
    assert is_good and info["decision_mode"] == "rules"           # no model -> rules decide
    assert hooks.finish("GOOD") is not None
    samples = load_samples(tmp_path, "rectangle_h30", ["good"])
    assert len(samples) == 1 and len(samples[0].frames) == 2
    rgb, geom, region, view = read_frame(samples[0].frames[0])
    assert rgb.shape == geom.shape and region.shape == rgb.shape[:2] and region.any()
    assert samples[0].meta["rules"]["is_good"] is True


def test_patch_knn_scores_defect_higher():
    torch = pytest.importorskip("torch")  # noqa: F841
    from learned_inspection.detector import PatchKNN
    rng = np.random.default_rng(0)
    base = np.full((120, 200, 3), 128, np.uint8)
    region = np.ones((120, 200), bool)
    goods = [(np.clip(base + rng.normal(0, 4, base.shape), 0, 255).astype(np.uint8), region) for _ in range(6)]
    det = PatchKNN("raw", image_size=200, device="cpu").fit(goods)
    bad = goods[0][0].copy()
    bad[40:60, 80:100] = 20
    s_good, _ = det.score(goods[1][0], region)
    s_bad, amap = det.score(bad, region)
    assert s_bad > 2 * s_good
    assert np.nanargmax(amap) in np.flatnonzero(np.isfinite(amap))
