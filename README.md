# Vision-Guided Quality Sorting with a uFactory xArm5

**ROS 2 Humble · FoundationPose 6-DoF pose estimation · RGB-D defect detection · MuJoCo digital twin**

[![CI](https://github.com/shahriar-tasnim/vision-guided-quality-sorting/actions/workflows/ci.yml/badge.svg)](https://github.com/shahriar-tasnim/vision-guided-quality-sorting/actions/workflows/ci.yml)
![ROS 2 Humble](https://img.shields.io/badge/ROS%202-Humble-22314E?logo=ros)
![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![MuJoCo](https://img.shields.io/badge/MuJoCo-digital%20twin-0A7BBB)
![License](https://img.shields.io/badge/license-BSD--3--Clause-blue)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FINTCEC70253.2026.11764902-blue)](https://doi.org/10.1109/INTCEC70253.2026.11764902)

An xArm5 inspects parts with a wrist-mounted Intel RealSense D435i. For each part it
estimates the 6-DoF pose with FoundationPose + SAM and checks the part for defects against a
calibrated depth and shape baseline. It then picks the part and drops it in a **GOOD** or a
**DEFECT** bin. The repository also contains a **MuJoCo digital twin** of the cell that runs the
same grasp logic, so changes can be tested in simulation first.

> 📄 **Published at IEEE INTCEC 2026:** *[Foundation Models Meet Quality Control: Pose Estimation and Depth Anomaly Detection for Robotic Sorting](https://doi.org/10.1109/INTCEC70253.2026.11764902)*
> DOI: [10.1109/INTCEC70253.2026.11764902](https://doi.org/10.1109/INTCEC70253.2026.11764902) · [How to cite](#citation)

<p align="center">
  <img src="docs/images/twin_demo.gif" width="85%" alt="Digital twin sorting GOOD and DEFECT parts with estimated poses"/>
  <br/><sub>Digital twin: six parts, poses estimated from simulated depth (boxes = where perception thinks each part is), real-size bins.</sub>
</p>

<p align="center">
  <img src="docs/images/calibration_rectangle.png" width="42%" alt="Real perception UI: rectangle"/>
  <img src="docs/images/calibration_cube.png" width="42%" alt="Real perception UI: cube"/>
  <br/><sub>Real wrist-camera view during calibration: SAM mask (green) inside the inspection ROI (yellow).</sub>
</p>

---

## Results

**Defect detection on the real cell.** There were 45 detections over 4 sessions, and each one was
labelled by hand when it happened. DEFECT is the positive class. To reproduce the table, run
`python3 results/summarize_metrics.py`.

| Object | Samples (good / defect) | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Cylinder | 20 (10 / 10) | 100 % | 100 % | 100 % | 100 % |
| Rectangle | 25 (10 / 15) | 88.0 % | 100 % | 80.0 % | 88.9 % |
| **All** | **45 (20 / 25)** | **93.3 %** | **100 %** | **88.0 %** | **93.6 %** |

No good part was rejected (0 false positives). Three defective rectangles were missed.

**Full system (thesis evaluation)**[^thesis]: **96.7 %** grasp-and-sort success. Average cycle time
dropped from **63 s to 41.2 s** after the motion sequence, waits and detection flow were reworked.

**Digital twin.** The twin uses the same poses and grasp table as the robot (CI checks that they
stay in sync), estimates every pose from simulated depth (1.3 mm mean error), and drops parts into
bins the size of the real ones. Over 40 random six-part layouts:

| Twin setting | Parts sorted into the right bin |
|---|---|
| Robot as configured today | 66.7 % (rectangle never picked) |
| Recommended changes (`--tuned`) | **98.8 %** |

The two recommended changes are a lower rectangle grasp and more clearance over the DEFECT bin. The
reasons are in the [what-if analysis](digital_twin/README.md#what-if-analysis-grasp-height-and-bin-clearance).
These are simulation results and need checking on the real cell.

[^thesis]: Reported from the thesis experiments. The raw logs for these two numbers are not part of this repository.

---

## How it works

```mermaid
flowchart LR
    CAM["RealSense D435i<br/>(eye-in-hand)<br/>RGB + aligned depth"] --> PER

    subgraph PER["perception/foundationpose_ros_multi.py"]
        direction TB
        S["SAM segmentation<br/>inside image ROI"] --> M["Mesh matching<br/>(cube / rectangle / cylinder)"]
        M --> FP["FoundationPose<br/>6-DoF register + track"]
        M --> AD["Defect checks vs.<br/>calibrated baseline"]
    end

    PER -- "/pose_estimation/detected_objects<br/>Detection3DArray" --> TF
    PER -- "/anomaly_detection/result" --> TF
    TF["fp_publish_detObjects_to_base_rpy<br/>25-sample averaging · TF to link_base<br/>grasp feasibility"] -- "/transformed_detected_objects<br/>(JSON)" --> GR
    GR["fp_grasp_xarm_api<br/>per-object grasp table · retries"] -- "/xarm/set_position<br/>/xarm/set_gripper_position" --> ARM["xArm5 + gripper"]
    GR -- "/robot/ready_for_detection" --> PER
    GR -. same sequence .-> DT["MuJoCo digital twin"]
```

### 1. Perception and defect detection

`perception/foundationpose_ros_multi.py` extends the multi-object node from
[FoundationPoseROS2](https://github.com/ammar-n-abbas/FoundationPoseROS2):

* **Attention gating.** Only masks whose centroid falls inside a fixed image ROI are processed, so
  the bins and the fixtures around the work area are never treated as parts.
* **Calibration, not training.** For each part type, the operator clicks one known-GOOD sample. The
  node captures it from 5 views, moving the robot through small wrist offsets, and stores the median
  and range of every statistic in `fp_calibration.json`.
* **Six independent checks.** If any check fails, the part is a DEFECT:

  | Check | Catches | Signal |
  |---|---|---|
  | Void ratio | through-holes | share of mask pixels ≥ 4 cm deeper than the top surface (seeing through the part) |
  | Solidity | notches, bites, chipped edges | contour area / convex-hull area |
  | Depth IQR / std | gouges, surface damage | spread of depth values on the part |
  | Centre-edge depth | dents, material removal | depth profile from centre to edge |
  | Convexity defects | corner cut-outs | depth of contour defects vs. hull |
  | Inner holes | through-holes | holes in the contour hierarchy |

  Each threshold adapts to that part's own baseline, with an absolute floor and cap. For example,
  the void-ratio limit is set relative to the baseline because the cylinder's normal void ratio
  (15.6 %) was higher than the old fixed limit (12 %).

### 2. Transform node

`src/foundationpose_bridge/foundationpose_bridge/fp_publish_detObjects_to_base_rpy.py`

* Combines 25 detections per part. Positions and the quality score use the median, and
  orientations use the **Markley quaternion average** (eigenvector method).
* Transforms the pose from `camera_color_optical_frame` to `link_base` through the easy_handeye2
  eye-in-hand calibration.
* Accepts an anomaly decision only if it arrived *after* the observation window opened. A long fixed
  delay used to cause a race with the perception node's 25-frame decision.
* Checks whether the part can be gripped from roll and pitch, and remaps the yaw for parts lying on
  their side.

### 3. Grasp node

`src/foundationpose_bridge/foundationpose_bridge/fp_grasp_xarm_api.py`

* Uses a per-object grasp table: grasp height, XY offset, gripper width and fixed yaw for the cube,
  rectangle and cylinder.
* Runs approach → descend → close → lift → bin high → bin low → release → retreat, with collision
  sensitivity switched off near the table and bins.
* Retries once after error recovery. On a **C31** (collision) error it rotates the yaw, lifts Z and
  tries again before resetting the cycle.
* Signals `/robot/ready_for_detection` once it is back at the inspection pose, which closes the loop.

### 4. Digital twin (`digital_twin/`)

This is a MuJoCo model of the whole cell. It includes the xArm5 kinematics and meshes from
`xarm_description`, the xArm gripper linkage, and the D435i placed at the **calibrated** hand-eye
pose. The cell also has the inspection ROI projected onto the table, the three parts built from
their measured meshes, and both bins. Its `VirtualXArm` takes the same commands as
`/xarm/set_position` and `/xarm/set_gripper_position`, and `sorting.py` ports the grasp node line by
line. The twin also covers:

* **Pose estimation from simulated depth**: the robot grasps where perception *thinks* each part is.
  Each part's mesh is fitted to a noisy D435-style depth image (ICP over several pose guesses), with
  FoundationPose-style 3-D boxes drawn on the camera view. The typical error is 1–2 mm.
* **Video and viewer**: `run_twin.py --record demo.mp4` or `--viewer`.
* **Monte-Carlo and what-if runs**: `--trials 40 --scenario random --n-parts 6 --tuned`.
* **Live mirror** of the real robot over ROS 2: `ros2_mirror.py`.
* **The real cell**: GOOD and DEFECT versions of the cube, rectangle and cylinder, and the real
  200 × 170 × 200 mm dovetail bins. `--tuned` tries the twin's recommended changes without touching
  the robot's settings.
* **New parts**: any mesh added to `perception/demo_data/` for FoundationPose can also be simulated,
  so grasp settings can be tuned before the robot touches the part
  ([how to add an object](docs/RUNNING.md#6-adding-a-new-object)).

See [digital_twin/README.md](digital_twin/README.md).

<p align="center">
  <img src="docs/images/real_vs_twin.jpg" width="90%" alt="Real camera vs twin camera"/>
  <br/><sub>Real wrist camera (left) and twin wrist camera (right): the same ROI and the same
  gripper-finger edges at the top suggest the calibrated camera model matches the hardware.</sub>
</p>

---

## Repository layout

```
vision-guided-quality-sorting/      # cloned as the ROS 2 workspace ~/xarm_ros2_ws
├── perception/                     # FoundationPose + SAM node with defect detection
│   ├── foundationpose_ros_multi.py
│   ├── roi_select.py               # pick the inspection ROI on a live RealSense frame
│   ├── cam_2_base_transform.py     # TF / quaternion helpers
│   ├── demo_data/                  # cube, rectangle, cylinder meshes (.obj)
│   └── config/fp_calibration.json  # example calibration baseline
├── src/
│   ├── foundationpose_bridge/      # ROS 2 package (this project)
│   │   ├── foundationpose_bridge/  # transform node + grasp node
│   │   ├── launch/                 # robot + camera + TF launch, grasp launch
│   │   └── config/                 # hand-eye calibration result
│   └── third_party/                # xarm_ros2, realsense-ros, aruco_ros, easy_handeye2 (vendored)
├── digital_twin/                   # MuJoCo twin, CLI, ROS 2 mirror, tests
├── learned_inspection/             # GOOD-only learned defect detection (logging, training, twin data)
├── docker/                         # Dockerfiles (twin, ros, perception) + helper scripts
├── compose.yaml                    # docker compose services and profiles
├── results/
│   ├── metrics/                    # labelled detection sessions (JSON)
│   └── summarize_metrics.py
└── docs/
    ├── RUNNING.md                  # full real-robot run guide
    ├── DOCKER.md                   # Docker quick start and real-cell setup
    └── images/
```

## Getting started

### Quick start with Docker (recommended)

The only thing you need to install is [Docker](https://docs.docker.com/get-docker/). This runs the
digital twin on any computer, with no robot, GPU or ROS:

```bash
git clone https://github.com/shahriar-tasnim/vision-guided-quality-sorting.git
cd vision-guided-quality-sorting
cp .env.example .env
docker compose run --rm twin        # one sorting cycle; picture saved to output/wrist_camera.png
```

The same setup runs the real cell with no conda or colcon steps on your machine. There is one
image with the robot and camera drivers (ROS 2 Humble) and one GPU image with FoundationPose:

```bash
docker compose --profile robot up robot               # driver, camera, TF, RViz
docker compose --profile robot run --rm grasp         # grasp node (moves the arm)
docker compose --profile robot run --rm perception    # FoundationPose + defect detection (NVIDIA GPU)
```

Setup steps (GPU toolkit, camera permissions, weights), more twin commands and the reasons behind
the design are in **[docs/DOCKER.md](docs/DOCKER.md)**.

### Without Docker

**Simulation only (any machine, no ROS):**

```bash
pip install -r digital_twin/requirements.txt
python digital_twin/run_twin.py --viewer          # or --record demo.mp4 on a headless machine
```

**Real robot:** Ubuntu 22.04, ROS 2 Humble, an NVIDIA GPU, an xArm5 with the xArm Gripper, and a
RealSense D435i.

```bash
git clone https://github.com/shahriar-tasnim/vision-guided-quality-sorting.git ~/xarm_ros2_ws
cd ~/xarm_ros2_ws && colcon build --symlink-install && source install/setup.bash
ros2 launch foundationpose_bridge fp_detObj_to_robot_api_launch.py robot_type:=xarm dof:=5 robot_ip:=<ROBOT_IP>
ros2 launch foundationpose_bridge fp_grasp_xarm_launch.py robot_type:=xarm dof:=5
python ./foundationpose_ros_multi.py   # from the FoundationPoseROS2 checkout
```

The full walkthrough covers FoundationPose setup, hand-eye calibration, the calibration UI and
metrics collection: **[docs/RUNNING.md](docs/RUNNING.md)**.

## Tech stack

| Area | Tools |
|---|---|
| Robot | uFactory xArm5, xArm Gripper, `xarm_ros2` (xarm_api services) |
| Sensing | Intel RealSense D435i (`realsense-ros`), eye-in-hand calibration (`easy_handeye2`, `aruco_ros`) |
| Perception | FoundationPose (NVlabs), SAM (Ultralytics), OpenCV, trimesh |
| Middleware | ROS 2 Humble, TF2, vision_msgs |
| Simulation | MuJoCo 3 (MJCF, MjSpec, offscreen RGB-D and segmentation rendering) |
| Tooling | Python 3.10, pytest, GitHub Actions, Docker + Compose |

## Learned inspection (GOOD-only anomaly detection)

`learned_inspection/` adds a learned defect detector that can replace the six calibrated rule
checks or run alongside them. Each frame is resampled into a **pose-normalised, metric top
view** of the part, using the CAD mesh, the FoundationPose pose, a pose refinement step and
the depth image. Three signals are then scored against GOOD parts only: DINOv2 patch nearest
neighbours on colour (AnomalyDINO-style), the same on a CAD depth-residual image, and a
weight-free CAD-disagreement area. The perception node can log training data
(`--log_dataset`) and run the model in the loop (`--learned_model`, `--decision either`).
The `/anomaly_detection/result` interface is unchanged. A twin data generator with real
geometric defects (chips, notches, dents, holes) tests the whole pipeline without the
robot. See **[learned_inspection/README.md](learned_inspection/README.md)**.

## Limitations and next steps

* Each part type needs its own mesh and a one-time GOOD calibration. Defect checks are geometric,
  so colour or texture defects are not detected.
* A fixed yaw per part type is used for grasping, so parts are expected roughly square to the robot.
* The perception node is a single large script. Splitting it into a ROS 2 package with parameters
  instead of module constants would make it easier to reuse.
* Next for the twin: calibrate the table height and TCP offset from a few measured robot poses, and
  feed its simulated RGB-D into the real perception node for end-to-end tests in simulation.

## Citation

If you use this work, please cite the paper:

> **Foundation Models Meet Quality Control: Pose Estimation and Depth Anomaly Detection for Robotic Sorting.**
> IEEE INTCEC 2026. DOI: [10.1109/INTCEC70253.2026.11764902](https://doi.org/10.1109/INTCEC70253.2026.11764902)

The full reference (authors, pages) and BibTeX can be exported from the
[IEEE Xplore page](https://ieeexplore.ieee.org/document/11764902) via **Cite This**.

## Acknowledgements

[FoundationPose](https://github.com/NVlabs/FoundationPose) (NVlabs) ·
[FoundationPoseROS2](https://github.com/ammar-n-abbas/FoundationPoseROS2) ·
[xarm_ros2](https://github.com/xArm-Developer/xarm_ros2) (UFACTORY) ·
[realsense-ros](https://github.com/IntelRealSense/realsense-ros) ·
[easy_handeye2](https://github.com/marcoesposito1988/easy_handeye2) ·
[aruco_ros](https://github.com/pal-robotics/aruco_ros) ·
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (xArm gripper model).
Third-party packages in `src/third_party/` keep their original licenses.

## Author

**Shahriar Tasnim**. Graduate robotics project, Robotics and Intelligent Control Systems (RICS) Lab,
Lamar University.
