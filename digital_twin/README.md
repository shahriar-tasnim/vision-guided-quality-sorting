# MuJoCo digital twin of the xArm5 sorting cell

![Digital twin sorting cycle](../docs/images/twin_demo.gif)

A physics twin of the real cell: the uFactory xArm5 with its xArm Gripper, the wrist-mounted
RealSense D435i, the inspection area, the three thesis parts and the GOOD and DEFECT bins.
It runs the **same pick-and-sort sequence as the real robot**, with the same poses, the same
grasp table and the same detection-message schema. You can test a change here before trying it on
hardware.

| | Real cell | Twin |
|---|---|---|
| Arm | xArm5 | MJCF from `xarm_description` kinematics, meshes and inertia. Zero pose matches the xArm5 spec (flange at 207, 0, 112 mm) |
| Gripper | xArm Gripper G1, 0–850 units | 4-bar linkage and finger pads adapted from MuJoCo Menagerie. 850 units = 88 mm opening |
| Camera | D435i, eye-in-hand | Placed at the hand-eye calibration in `src/foundationpose_bridge/config/*.calib`, about 42° vertical FOV, RGB + depth + masks |
| Perception | FoundationPose + SAM + defect checks | 6-DoF pose **estimated** from the simulated depth image: mesh fit with ICP over several pose hypotheses, plus D435-style depth noise. GOOD/DEFECT labels come from the simulator. It publishes the same JSON as `/transformed_detected_objects` |
| Motion | `/xarm/set_position`, `/xarm/set_gripper_position` | `VirtualXArm.set_position()` / `set_gripper_position()`: same units and return codes. Linear Cartesian moves use IK every 10 ms |
| Sequence | `fp_grasp_xarm_api.py` | `xarm5_twin/sorting.py`, a line-by-line port |
| Bins | 3-D printed dovetail slide-lock pair, 200 × 170 × 200 mm, 3.5 mm walls | Same size and wall thickness, joined on the 200 mm side (placement assumed, see notes) |

`tests/test_config_sync.py` parses the real ROS 2 nodes and fails CI if any pose, grasp parameter,
workspace limit, ROI or the grasp-feasibility rule differs between the robot code and the twin.

![Real wrist camera vs twin wrist camera](../docs/images/real_vs_twin.jpg)

*The ROI in the twin lines up with the real one, and the gripper fingers appear at the top edge of
both images. This suggests the hand-eye calibration and camera model are consistent.*

## Quick start

```bash
pip install -r digital_twin/requirements.txt
cd digital_twin

python run_twin.py                                   # one cycle with all 6 parts, prints a report
python run_twin.py --scenario default                # the 3-part thesis demo instead
python run_twin.py --viewer                          # 3-D window; keeps sorting new layouts until closed
python run_twin.py --viewer --tuned                  # same, with the two recommended changes (below)
python run_twin.py --viewer --speed 2 --cycles 3     # twice real time, 3 cycles (macOS: use mjpython)
python run_twin.py --record twin.mp4                 # video with wrist-camera picture-in-picture
python run_twin.py --save-wrist wrist.png --json detections.json
python run_twin.py --trials 40 --scenario random                     # Monte-Carlo
python -m pytest                                     # 30 tests, about 20 s
```

Headless machines render through EGL automatically. No ROS installation is needed.

## New objects

The twin reads meshes from `perception/demo_data/<name>/<name>.obj|stl`, the same folder FoundationPose
uses. Any part you add for the real robot can therefore be simulated without extra steps. In this
example, `hexnut` stands for your new part's mesh name:

```bash
python run_twin.py --list-objects                     # what the twin knows + which have a grasp config
python run_twin.py --parts hexnut@280,60:DEFECT cube@330,-40 \
    --set hexnut.z_grasp=15 --set hexnut.gripper_pos=320   # --set creates the entry for a new part
python run_twin.py --kinds hexnut,cube,cylinder --trials 20 \
    --set hexnut.z_grasp=15 --set hexnut.gripper_pos=320
```

Mesh parts are reported at the centre of their oriented bounding box, the same way
`foundationpose_ros_multi.py` reports them (`pose @ inv(to_origin)`). The grasp-feasibility check
therefore behaves as it would on the robot. The full checklist for adding a part to both the robot
and the twin is in [docs/RUNNING.md](../docs/RUNNING.md#6-adding-a-new-object).

## Parts and scenarios

The bins match your real dovetail slide-lock pair: 200 × 170 × 200 mm, 3.5 mm walls, joined along
the 200 mm side, GOOD (green) and DEFECT (red). A part counts as sorted when it ends up inside the
right bin's outline, including on top of a pile that has grown above the rim.

The default scenario (`--scenario full`) puts **every part in both conditions** on the table:
GOOD and DEFECT cube, rectangle and cylinder, on a six-slot grid inside the inspection ROI.
DEFECT parts carry visible damage markers: a through-hole on the top face, plus a chipped corner on
the cube and the rectangle. Between cycles the six parts are shuffled into new grid slots.
`--scenario default` gives the original 3-part demo (good cube, defective rectangle, good cylinder),
and `--scenario random` gives random parts and labels.

## Pose estimation

By default the twin does not tell the robot where the parts are. It estimates each pose from
the wrist camera, the same way your FoundationPose pipeline does (mesh + depth → pose
hypotheses → refinement → best score), using classical methods that run on any CPU:

1. The simulated D435i depth image gets realistic noise: error grows with distance², about 1.2 mm
   at 0.5 m, with random dropouts and invalid pixels at depth edges.
2. The part's mask (standing in for SAM) is eroded and turned into a 3-D point cloud in the robot
   base frame.
3. Twelve upright hypotheses (yaw every 30°) are refined with ICP against points sampled from the
   part's mesh or shape, and the best fit wins.
4. The robot grasps using that estimate. The true pose is only used afterwards to report the error,
   taking symmetry into account (a cube turned 90° counts as the same pose).

In the 3-D window, translucent boxes show where perception *thinks* each part is (cyan = GOOD,
red = DEFECT). The bottom-right corner shows the camera view with FoundationPose-style 3-D boxes,
axes and the error for each part. With full-resolution depth and noise, the typical error is about
1–2 mm and 1°, and the worst case so far is about 5 mm.

```bash
python run_twin.py --viewer                    # pose estimation (default)
python run_twin.py --perception truth          # skip estimation, use the simulator's exact poses
python run_twin.py --no-depth-noise            # perfect depth
```

This is not FoundationPose. It is a CPU stand-in that shows what estimated-pose grasping does in
the simulator. To test your actual FoundationPose node, the twin needs the ROS bridge that publishes
its camera images (see the main README).

## What-if analysis: grasp height and bin clearance

A twin lets you ask questions that would be slow or risky to answer on hardware. Each row below is
40 random layouts of six parts (240 picks). Poses were estimated from noisy simulated depth (mean
error 1.3 mm, 95 % under 3.6 mm), and the parts were dropped into the real-size bins. The command
was `--trials 40 --scenario random --n-parts 6 --seed 11`, plus the setting shown.

| Setting | Cube | Cylinder | Rectangle | All parts in the right bin |
|---|---|---|---|---|
| **Robot as configured today** | 80/80 | 80/80 | 0/80 | 66.7 % |
| `--set rectangle.z_grasp=20` | 80/80 | 80/80 | 73/80 | 97.1 % |
| `--tuned` (z_grasp 20 + `BIN_DEFECT_HIGH.z=400`) | 79/80 | 79/80 | 79/80 | **98.8 %** |

The twin points to two things worth checking on the real cell:

1. **Rectangle grasp height.** The rectangle is 30 mm tall lying flat. With the gripper at 450
   units, the finger pads start about 1 mm above the TCP. A 25 mm grasp therefore leaves only
   about 4–5 mm of pad on the part, and it slips. At 20 mm the contact is about 9 mm.
2. **Clearance over the DEFECT bin.** The bins are 200 mm tall. The straight move from a part to
   `BIN_DEFECT_HIGH` (z = 310 mm) passes the near rim with almost no clearance once the rectangle
   has turned lengthwise, so the rectangle catches the rim and is knocked out. Raising that pose to
   400 mm, the same height as `BIN_GOOD_HIGH`, clears it.

Both results depend on assumptions that should be checked: the table is at the robot base plane,
the TCP offset is the stock 172 mm, and the bins sit where the notes below say. If the real robot
already handles these cases, calibrate those values in the twin instead. The remaining 1.2 % with
`--tuned` are parts that bounced off a pile that had grown above the rim at the drop point.
`--tuned` applies `cell_config.TUNED_OVERRIDES`; the robot's own settings are never changed.

The demo GIF above was recorded with `--scenario full --tuned --record demo.mp4`.

## Live mirror of the real robot (ROS 2)

`ros2_mirror.py` turns the twin into a live shadow of the real cell:

```bash
source /opt/ros/humble/setup.bash && source ~/xarm_ros2_ws/install/setup.bash
python3 digital_twin/ros2_mirror.py                   # viewer follows /xarm/joint_states
python3 digital_twin/ros2_mirror.py --publish-camera  # + /twin/camera/... RGB-D for side-by-side view
```

* Copies joint angles and the gripper's `drive_joint` from `/xarm/joint_states` into the model.
* Draws the latest `/transformed_detected_objects` as translucent GOOD (green) or DEFECT (red)
  markers, so you can see where perception thinks each part is.
* Every 5 s it logs the twin's forward-kinematics TCP against the controller's reported pose
  (`/xarm/robot_states`), which is a running check that the model matches the arm.
* `--publish-camera` publishes the twin's wrist RGB-D and `CameraInfo` under `/twin/camera/...`, so
  you can compare them with the real D435i in rqt or RViz.

> The mirror node uses only standard `sensor_msgs` / `std_msgs` plus `xarm_msgs/RobotMsg`. Its
> ROS-independent core (`xarm5_twin/mirror.py`) is unit-tested here. The ROS wrapper itself still
> needs a first run against the real robot.

## Layout

```
digital_twin/
├── models/
│   ├── xarm5.xml          # arm + gripper + wrist D435i (MJCF)
│   ├── scene.xml          # table, bins, lights, scene cameras
│   └── assets/            # xArm5 + gripper STL meshes (from xarm_description, BSD-3)
├── xarm5_twin/
│   ├── cell_config.py     # poses, grasp table, ROI, part sizes (mirrors the real node)
│   ├── kinematics.py      # xArm RPY convention + 5-DOF damped-least-squares IK
│   ├── robot.py           # VirtualXArm: set_position / set_gripper_position
│   ├── scene.py           # builds the cell, projects the image ROI onto the table, spawns parts
│   ├── perception.py      # wrist RGB-D + masks, detections in /transformed_detected_objects format
│   ├── pose_estimation.py # depth noise, point cloud, multi-hypothesis ICP, symmetry-aware errors
│   ├── sorting.py         # port of the grasp node's sequence + outcome checks
│   └── mirror.py          # ROS-free core of the live mirror
├── run_twin.py            # CLI: single run, video, viewer, Monte-Carlo, --set overrides
├── ros2_mirror.py         # ROS 2 live mirror node
└── tests/                 # config-sync + behaviour tests
```

## Modelling notes and limits

* **Bin placement is assumed, not measured.** The joined pair is centred at x = 130 / 330 mm and
  y = −327.5 mm, so both `BIN_*_LOW` drop points fall inside (`cell_config.BINS`). Put your measured
  positions there for exact clearance results.

* Arm link meshes are visual only. Collisions come from the finger pads, the base, the table,
  the bins and the parts. Arm-to-environment contact (the real robot's C31 collision stop) is
  therefore not simulated.
* Joint servos are stiff position controllers with gravity compensation, so the twin tracks the
  planned path closely. It does not reproduce the xArm controller's exact velocity profile, and
  cycle times are indicative only (about 18 s of motion per part at the real node's speeds).
* Defects are drawn as markers on the parts (a hole and a chipped corner) for the camera view only.
  The twin estimates pose but takes GOOD/DEFECT labels from the simulator. Use `--flip-label-prob`
  to inject classifier errors (a random GOOD/DEFECT flip applied to any part) and see how they affect
  the sorting result.
* Pose estimation assumes parts rest upright on the table (yaw hypotheses only, then full 6-DoF
  refinement). Parts with rotational symmetry, such as a hex nut, report the raw rotation error.
