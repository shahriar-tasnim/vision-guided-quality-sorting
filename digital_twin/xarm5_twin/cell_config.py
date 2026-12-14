"""Work-cell constants shared by the real robot and the digital twin.

Every value below is copied from the real grasp node
(``src/foundationpose_bridge/foundationpose_bridge/fp_grasp_xarm_api.py``)
so that the twin runs exactly the motion sequence the real xArm5 runs.
``tests/test_config_sync.py`` parses that file and fails if the two drift apart.

Units follow the xArm API: positions in millimetres, angles in radians
unless the name says ``_deg``. Poses are ``[x, y, z, roll, pitch, yaw]``.
"""

import math

# ----------------------------------------------------------------------------
# Robot poses (TCP in link_base frame)
# ----------------------------------------------------------------------------
INSPECTION_POSITION = [124.2, -4.8, 312.7, math.radians(180), math.radians(-16.4), math.radians(-1.7)]
PARALLEL_POSITION = [431.0, 19.0, 329.0, math.radians(-180), math.radians(-4.6), math.radians(2.3)]

# GOOD bin (right side, Y negative)
BIN_GOOD_HIGH = [100.0, -300.0, 400.0, math.radians(180), 0.0, math.radians(-90)]
BIN_GOOD_LOW = [100.0, -300.0, 200.0, math.radians(180), 0.0, math.radians(-90)]

# DEFECT bin
BIN_DEFECT_HIGH = [335.0, -320.0, 310.0, math.radians(-180), 0.0, math.radians(-90)]
BIN_DEFECT_LOW = [360.0, -355.0, 185.0, math.radians(-180), 0.0, math.radians(-90)]

# ----------------------------------------------------------------------------
# Per-object grasp configuration
# ----------------------------------------------------------------------------
GRASP_CONFIGS = {
    "rectangle": {
        "x_offset": 0.0,
        "y_offset": 10.0,
        "z_grasp": 25.0,
        "z_approach_offset": 100.0,
        "gripper_pos": 450.0,
        "yaw_override": 0.0,
    },
    "cylinder": {
        "x_offset": 0.0,
        "y_offset": 10.0,
        "z_grasp": 50.0,
        "z_approach_offset": 100.0,
        "gripper_pos": 500.0,
        "yaw_override": 90.0,
    },
    "cube": {
        "x_offset": 5.0,
        "y_offset": 0.0,
        "z_grasp": 35.0,
        "z_approach_offset": 100.0,
        "gripper_pos": 549.0,
        "yaw_override": 90.0,
    },
}

DEFAULT_GRASP_CONFIG = {
    "x_offset": 0.0,
    "y_offset": 0.0,
    "z_grasp": 25.0,
    "z_approach_offset": 100.0,
    "gripper_pos": 550.0,
    "yaw_override": 0.0,
}

# ----------------------------------------------------------------------------
# Limits and gripper
# ----------------------------------------------------------------------------
WORKSPACE_LIMITS = {
    "x_min": 100.0, "x_max": 650.0,
    "y_min": -400.0, "y_max": 400.0,
    "z_min": 10.0, "z_max": 500.0,
    "radius_min": 100.0, "radius_max": 650.0,
}

GRIPPER_OPEN = 850.0

# ----------------------------------------------------------------------------
# Perception ROI (pixels in the 1280x720 colour image), from foundationpose_ros_multi.py
# ----------------------------------------------------------------------------
ROI = {"x_min": 503, "y_min": 128, "x_max": 1048, "y_max": 557}
IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 720

# ----------------------------------------------------------------------------
# Physical parts (measured from perception/demo_data/*/*.obj, metres)
# Each part rests on the table; "size" is the full extent (x, y, z) for boxes,
# (diameter, height) for the cylinder.
# ----------------------------------------------------------------------------
PARTS = {
    "cube": {"shape": "box", "size": (0.065, 0.065, 0.065), "rgba": (0.13, 0.45, 0.22, 1.0), "mass": 0.08},
    "rectangle": {"shape": "box", "size": (0.115, 0.060, 0.030), "rgba": (0.62, 0.10, 0.08, 1.0), "mass": 0.07},
    "cylinder": {"shape": "cylinder", "size": (0.060, 0.0886), "rgba": (0.16, 0.32, 0.70, 1.0), "mass": 0.09},
}

# ----------------------------------------------------------------------------
# Bins: the real 3-D printed dovetail slide-lock pair (each 200 x 170 x 200 mm, 3.5 mm walls),
# joined along their 200 mm side. Placement is not measured: the pair is centred so that both
# BIN_*_LOW drop points fall inside (GOOD drop 30 mm left of its bin centre, DEFECT 30 mm right).
# ----------------------------------------------------------------------------
BIN_OUTER_SIZE = (0.200, 0.170, 0.200)   # x (joined side), y, height  [m]
BIN_WALL = 0.0035
BINS = {
    "GOOD": {"center": (0.130, -0.3275), "material": "bin_good"},
    "DEFECT": {"center": (0.330, -0.3275), "material": "bin_defect"},
}

# ----------------------------------------------------------------------------
# Changes the twin recommends testing on the real cell (applied with run_twin.py --tuned):
# - rectangle z_grasp 25 -> 20 mm: at 25 mm only ~4 mm of finger pad touches the 30 mm part
# - BIN_DEFECT_HIGH z 310 -> 400 mm: with the 200 mm tall bins, the straight move from a part
#   to the DEFECT bin passes the near rim with ~0 mm clearance once the rectangle turns lengthwise
# ----------------------------------------------------------------------------
TUNED_OVERRIDES = ["rectangle.z_grasp=20", "BIN_DEFECT_HIGH.z=400"]
