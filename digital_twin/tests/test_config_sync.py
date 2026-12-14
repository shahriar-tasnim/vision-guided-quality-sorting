"""The twin must run the same numbers as the real robot.

Parses the real ROS 2 nodes (without importing rclpy) and compares every shared
constant and the grasp-feasibility rule with digital_twin/xarm5_twin.
"""

import ast
import math
from pathlib import Path

import pytest

from xarm5_twin import cell_config as C
from xarm5_twin.perception import check_grasp_feasibility

REPO = Path(__file__).resolve().parents[2]
GRASP_NODE = REPO / "src/foundationpose_bridge/foundationpose_bridge/fp_grasp_xarm_api.py"
TF_NODE = REPO / "src/foundationpose_bridge/foundationpose_bridge/fp_publish_detObjects_to_base_rpy.py"
PERCEPTION = REPO / "perception/foundationpose_ros_multi.py"


def _self_assignments(path: Path) -> dict:
    """Evaluate `self.NAME = <literal or math expr>` assignments in a node's __init__."""
    src = path.read_text()
    out = {}
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t = node.targets[0]
            if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self" \
                    and t.attr.isupper():
                try:
                    out[t.attr] = eval(compile(ast.Expression(node.value), str(path), "eval"), {"math": math})
                except Exception:
                    pass
    return out


@pytest.fixture(scope="module")
def real():
    return _self_assignments(GRASP_NODE)


@pytest.mark.parametrize("name", [
    "INSPECTION_POSITION", "PARALLEL_POSITION",
    "BIN_GOOD_HIGH", "BIN_GOOD_LOW", "BIN_DEFECT_HIGH", "BIN_DEFECT_LOW",
])
def test_poses_match(real, name):
    assert real[name] == pytest.approx(getattr(C, name))


@pytest.mark.parametrize("name", ["GRASP_CONFIGS", "DEFAULT_GRASP_CONFIG", "WORKSPACE_LIMITS", "GRIPPER_OPEN"])
def test_grasp_tables_match(real, name):
    assert real[name] == getattr(C, name)


def test_perception_roi_matches():
    tree = ast.parse(PERCEPTION.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "ROI":
            roi = ast.literal_eval(node.value)
            assert {k: roi[k] for k in C.ROI} == C.ROI
            return
    pytest.fail("ROI not found in perception script")


def test_feasibility_rule_matches_transform_node():
    src = TF_NODE.read_text()
    fn = next(n for n in ast.walk(ast.parse(src))
              if isinstance(n, ast.FunctionDef) and n.name == "_check_grasp_feasibility")
    ns: dict = {}
    exec(compile(ast.Module([fn], type_ignores=[]), str(TF_NODE), "exec"), ns)
    original = ns["_check_grasp_feasibility"]
    for roll in range(-180, 181, 15):
        for pitch in (-80, -40, 0, 40, 80):
            for yaw in (-170, -45, 0, 45, 170):
                assert check_grasp_feasibility(roll, pitch, yaw) == original(None, roll, pitch, yaw)
