"""Behavioural tests for the MuJoCo twin (headless, ~10 s)."""

import math
import os
import random

if not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from xarm5_twin import cell_config as C  # noqa: E402
from xarm5_twin.kinematics import XArm5IK, rpy_to_mat, mat_to_rpy  # noqa: E402
from xarm5_twin.mirror import TwinMirror  # noqa: E402
from xarm5_twin.perception import SimWristCamera, detect_objects  # noqa: E402
from xarm5_twin.robot import VirtualXArm  # noqa: E402
from xarm5_twin.scene import build_cell, default_parts  # noqa: E402
from xarm5_twin.sorting import SortingCell  # noqa: E402


@pytest.fixture(scope="module")
def model():
    return build_cell(default_parts())


def test_zero_pose_matches_xarm5_spec(model):
    # xArm5 at all-zero joints: flange at (207, 0, 112) mm; TCP is 172 mm further down.
    pose = XArm5IK(model).tcp_pose(np.zeros(5))
    assert pose[:3] == pytest.approx([207.0, 0.0, 112.0 - 172.0], abs=0.5)
    assert abs(abs(pose[3]) - math.pi) < 1e-6


@pytest.mark.parametrize("name", ["INSPECTION_POSITION", "PARALLEL_POSITION", "BIN_GOOD_HIGH",
                                  "BIN_GOOD_LOW", "BIN_DEFECT_HIGH", "BIN_DEFECT_LOW"])
def test_cell_poses_reachable(model, name):
    r = XArm5IK(model).solve(getattr(C, name), np.array([0.0, -0.3, -1.2, 1.5, 0.0]))
    assert r.pos_err_mm < 1.0 and r.rot_err_deg < 1.0


def test_rpy_roundtrip():
    for rpy in [(math.pi, 0.0, 0.3), (math.pi, -0.28, -0.03), (0.2, 0.1, -1.2)]:
        R = rpy_to_mat(*rpy)
        assert np.allclose(rpy_to_mat(*mat_to_rpy(R)), R, atol=1e-9)


def test_gripper_units_mapping():
    assert VirtualXArm.gripper_units_to_ctrl(850) == 0.0
    assert VirtualXArm.gripper_units_to_ctrl(0) == 255.0


def test_wrist_camera_sees_all_parts_in_roi(model):
    data = mujoco.MjData(model)
    robot = VirtualXArm(model, data)
    robot.reset_to(C.INSPECTION_POSITION)
    robot.wait(0.3)
    cam = SimWristCamera(model, 640, 360)
    dets, rgb, depth, _ = detect_objects(model, data, cam, default_parts())  # ground-truth mode
    assert len(dets) == 3
    assert rgb.shape == (360, 640, 3) and np.isfinite(depth).all()
    for d in dets.values():
        assert d["Grasp"] is True
    cam.close()


def _tuned():
    """The changes the twin recommends (cell_config.TUNED_OVERRIDES); returns an undo function."""
    old_z, old_high = C.GRASP_CONFIGS["rectangle"]["z_grasp"], list(C.BIN_DEFECT_HIGH)
    C.GRASP_CONFIGS["rectangle"]["z_grasp"] = 20.0
    C.BIN_DEFECT_HIGH = [*C.BIN_DEFECT_HIGH[:2], 400.0, *C.BIN_DEFECT_HIGH[3:]]

    def undo():
        C.GRASP_CONFIGS["rectangle"]["z_grasp"] = old_z
        C.BIN_DEFECT_HIGH = old_high
    return undo


def test_full_cycle_sorts_parts():
    undo = _tuned()
    try:
        parts = default_parts()
        model = build_cell(parts)
        data = mujoco.MjData(model)
        robot = VirtualXArm(model, data)
        robot.reset_to(C.INSPECTION_POSITION)
        robot.set_gripper_position(C.GRIPPER_OPEN)
        cell = SortingCell(model, data, robot, SimWristCamera(model, 320, 180), parts)
        report = cell.run_cycle(random.Random(0))
        assert len(report.outcomes) == 3
        assert all(o.sorted_correctly for o in report.outcomes), report.log
    finally:
        undo()


def test_mirror_fk_matches_ik():
    twin = TwinMirror(show_roi=False)
    ik = XArm5IK(twin.model)
    q = ik.solve(C.BIN_GOOD_HIGH, np.array([0.0, -0.3, -1.2, 1.5, 0.0])).q
    twin.set_arm(q)
    twin.set_gripper(0.4)
    dp, dyaw = twin.pose_error(twin.tcp_pose(), C.BIN_GOOD_HIGH)
    assert dp < 1.0 and dyaw < 1.0
    twin.set_detections('{"Object_1": {"Name": "cube", "X": 0.3, "Y": 0.0, "Z": 0.03, "Yaw": 10, "IsAnomaly": false}}')
    scn = mujoco.MjvScene(twin.model, maxgeom=10)
    twin.draw_detections(scn)
    assert scn.ngeom == 1


def _write_hex_prism(path, across_corners=0.050, height=0.035, offset=(0.01, -0.02, -0.005)):
    """A hexagonal 'nut' with an off-centre origin, like an arbitrary CAD/scan export."""
    R = across_corners / 2
    ring = [(R * math.cos(k * math.pi / 3), R * math.sin(k * math.pi / 3)) for k in range(6)]
    V = [(x + offset[0], y + offset[1], z + offset[2]) for z in (0.0, height) for x, y in ring]
    F = []
    for k in range(6):
        a, b = k + 1, (k + 1) % 6 + 1
        F += [(a, b, b + 6), (a, b + 6, a + 6)]
    for k in range(1, 5):
        F += [(1, k + 2, k + 1), (7, k + 7, k + 8)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in V) +
                    "".join(f"f {a} {b} {c}\n" for a, b, c in F))


def test_new_object_from_mesh_folder(tmp_path):
    """Dropping <name>/<name>.obj into the mesh folder is enough to simulate a new part."""
    from xarm5_twin.scene import PartSpec, available_kinds

    _write_hex_prism(tmp_path / "hexnut" / "hexnut.obj")
    assert "hexnut" in available_kinds(tmp_path)

    parts = [PartSpec("hexnut", 260.0, 60.0, 0.0, "DEFECT")]
    model = build_cell(parts, mesh_dir=tmp_path)
    data = mujoco.MjData(model)
    robot = VirtualXArm(model, data)
    robot.reset_to(C.INSPECTION_POSITION)
    robot.set_gripper_position(C.GRIPPER_OPEN)
    cam = SimWristCamera(model, 320, 180)

    # perception reports the oriented-bbox centre, like FoundationPose (pose @ inv(to_origin))
    dets, *_ = detect_objects(model, data, cam, parts)
    det = dets["Object_1"]
    assert [det["X"] * 1000, det["Y"] * 1000, det["Z"] * 1000] == pytest.approx([260, 60, 17.5], abs=1.5)
    assert det["Grasp"] is True

    C.GRASP_CONFIGS["hexnut"] = dict(C.DEFAULT_GRASP_CONFIG, z_grasp=15.0, gripper_pos=320.0)
    try:
        report = SortingCell(model, data, robot, cam, parts).run_cycle(random.Random(0))
        assert report.outcomes[0].final_bin == "DEFECT", report.log
    finally:
        del C.GRASP_CONFIGS["hexnut"]


def test_pose_estimation_accuracy_with_depth_noise():
    """Mesh/primitive fit to noisy simulated depth: a few mm and a few degrees, no ground truth used."""
    from xarm5_twin.pose_estimation import DepthNoise, ModelPoseEstimator

    parts = default_parts()
    model = build_cell(parts)
    data = mujoco.MjData(model)
    robot = VirtualXArm(model, data)
    robot.reset_to(C.INSPECTION_POSITION)
    robot.wait(0.3)
    cam = SimWristCamera(model, 1280, 720)
    est = ModelPoseEstimator(cam, noise=DepthNoise(), seed=0)
    dets, *_ = detect_objects(model, data, cam, parts, estimator=est)
    assert len(dets) == 3
    for d in dets.values():
        e = d["_estimate"]
        assert e is not None and e.fitness > 0.8
        assert e.pos_err_mm < 5.0 and e.rot_err_deg < 5.0, (d["Name"], e.pos_err_mm, e.rot_err_deg)
    cam.close()


def test_rotation_error_respects_symmetry():
    from xarm5_twin.pose_estimation import rotation_error_deg

    def rz(deg):
        a = math.radians(deg)
        return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])

    assert rotation_error_deg(np.eye(3), rz(90), "cube") == pytest.approx(0, abs=1e-6)
    assert rotation_error_deg(np.eye(3), rz(180), "box") == pytest.approx(0, abs=1e-6)
    assert rotation_error_deg(np.eye(3), rz(90), "box") == pytest.approx(90, abs=1e-6)
    assert rotation_error_deg(np.eye(3), rz(57), "cylinder") == pytest.approx(0, abs=1e-6)
    assert rotation_error_deg(np.eye(3), rz(30), "none") == pytest.approx(30, abs=1e-6)


def test_full_cycle_with_pose_estimation():
    from xarm5_twin.pose_estimation import DepthNoise, ModelPoseEstimator

    undo = _tuned()
    try:
        parts = default_parts()
        model = build_cell(parts)
        data = mujoco.MjData(model)
        robot = VirtualXArm(model, data)
        robot.reset_to(C.INSPECTION_POSITION)
        robot.set_gripper_position(C.GRIPPER_OPEN)
        cam = SimWristCamera(model, 1280, 720)
        cell = SortingCell(model, data, robot, cam, parts,
                           estimator=ModelPoseEstimator(cam, noise=DepthNoise(), seed=1))
        report = cell.run_cycle(random.Random(0))
        assert all(o.sorted_correctly for o in report.outcomes), report.log
        assert all(o.pos_err_mm is not None and o.pos_err_mm < 5.0 for o in report.outcomes)
    finally:
        undo()


def test_full_scenario_sorts_good_and_defect_of_every_part():
    """GOOD + DEFECT cube, rectangle and cylinder; estimated poses; every part ends in its bin."""
    from xarm5_twin.pose_estimation import DepthNoise, ModelPoseEstimator
    from xarm5_twin.scene import full_parts

    parts = full_parts()
    assert {(p.kind, p.label) for p in parts} == {(k, lab) for k in ("cube", "rectangle", "cylinder")
                                                  for lab in ("GOOD", "DEFECT")}
    undo = _tuned()
    try:
        model = build_cell(parts)
        data = mujoco.MjData(model)
        robot = VirtualXArm(model, data)
        robot.reset_to(C.INSPECTION_POSITION)
        robot.set_gripper_position(C.GRIPPER_OPEN)
        cam = SimWristCamera(model, 1280, 720)
        cell = SortingCell(model, data, robot, cam, parts,
                           estimator=ModelPoseEstimator(cam, noise=DepthNoise(), seed=2))
        report = cell.run_cycle(random.Random(0))
        assert len(report.outcomes) == 6
        assert all(o.sorted_correctly for o in report.outcomes), report.log
    finally:
        undo()


def test_tuned_overrides_parse():
    import importlib.util
    import pathlib
    spec = importlib.util.spec_from_file_location("run_twin", pathlib.Path(__file__).parents[1] / "run_twin.py")
    rt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rt)
    old_z, old_high = C.GRASP_CONFIGS["rectangle"]["z_grasp"], list(C.BIN_DEFECT_HIGH)
    try:
        rt.apply_overrides(C.TUNED_OVERRIDES, ["cube", "rectangle", "cylinder"])
        assert C.GRASP_CONFIGS["rectangle"]["z_grasp"] == 20.0 and C.BIN_DEFECT_HIGH[2] == 400.0
    finally:
        C.GRASP_CONFIGS["rectangle"]["z_grasp"] = old_z
        C.BIN_DEFECT_HIGH = old_high
