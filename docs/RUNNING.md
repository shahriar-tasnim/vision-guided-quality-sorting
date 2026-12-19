# Running the real system

Step-by-step guide for the physical cell: a uFactory xArm5 with the xArm Gripper, an Intel RealSense
D435i mounted on the wrist, and a GPU workstation.

Tested setup: Ubuntu 22.04, ROS 2 Humble, CUDA 12.x, Python 3.10, conda.

> Prefer not to install all of this by hand? The same three terminals run in Docker: see [DOCKER.md](DOCKER.md).

---

## 1. Build the ROS 2 workspace

```bash
git clone https://github.com/shahriar-tasnim/vision-guided-quality-sorting.git ~/xarm_ros2_ws
cd ~/xarm_ros2_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
```

`src/third_party/` holds the snapshots of `xarm_ros2`, `realsense-ros`, `aruco_ros` and
`easy_handeye2` that this project was built against, so one `colcon build` covers everything.

<details>
<summary>Build troubleshooting</summary>

* `ModuleNotFoundError` while building inside the conda env:
  `pip install catkin_pkg empy==3.3.4 lark`
* Stale build artefacts:
  `rm -rf build/ install/ log/ && colcon build`
  (or a single package: `colcon build --packages-select foundationpose_bridge`)
* Missing xArm SDK sources: `cd src/third_party/xarm_ros2 && git submodule update --init --remote`
</details>

## 2. Set up FoundationPose (perception)

The perception node runs on top of
[FoundationPoseROS2](https://github.com/ammar-n-abbas/FoundationPoseROS2), which wraps NVIDIA's
[FoundationPose](https://github.com/NVlabs/FoundationPose). Follow its README to create the
`foundationpose_ros` conda env and build the CUDA extensions (`bash build_all_conda.sh`). Then copy
this project's perception files into that checkout:

```bash
cp ~/xarm_ros2_ws/perception/foundationpose_ros_multi.py ~/FoundationPoseROS2/
cp -r ~/xarm_ros2_ws/perception/demo_data/* ~/FoundationPoseROS2/demo_data/   # cube / rectangle / cylinder meshes
cp ~/xarm_ros2_ws/perception/config/fp_calibration.json ~/fp_calibration.json # optional: reuse the saved baseline
```

## 3. Hand-eye calibration (eye-in-hand)

The camera-to-flange transform comes from `easy_handeye2` with an ArUco board. The calibrated result
used in the thesis is in `src/foundationpose_bridge/config/xarm_rs_on_hand_calibration.calib`.
The TF publisher loads it by name from `~/.ros2/easy_handeye2/calibrations/`:

```bash
mkdir -p ~/.ros2/easy_handeye2/calibrations
cp ~/xarm_ros2_ws/src/foundationpose_bridge/config/xarm_rs_on_hand_calibration.calib \
   ~/.ros2/easy_handeye2/calibrations/
```

To re-calibrate, use `d435i_xarm_setup`'s `d435i_robot_auto_calib.launch.py`
(`robot_type:=xarm dof:=5 robot_ip:=<ROBOT_IP>`).

## 4. Run

Use the same environment in every terminal:

```bash
conda activate foundationpose_ros
source /opt/ros/humble/setup.bash
source ~/FoundationPoseROS2/install/setup.bash   # if you built FoundationPoseROS2 with colcon
source ~/xarm_ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=0
# export FASTRTPS_DEFAULT_PROFILES_FILE=~/fastdds.xml   # only if you use a custom DDS profile
```

**Terminal 1: robot driver, camera, hand-eye TF and transform node**

```bash
ros2 launch foundationpose_bridge fp_detObj_to_robot_api_launch.py \
  robot_type:=xarm dof:=5 robot_ip:=<ROBOT_IP>
```

**Terminal 2: grasp node** (moves the arm to the inspection pose on start-up)

```bash
ros2 launch foundationpose_bridge fp_grasp_xarm_launch.py robot_type:=xarm dof:=5
```

**Terminal 3: perception** (from the FoundationPoseROS2 directory)

```bash
export PATH=/usr/local/cuda-12.8/bin:${PATH}   # adjust to your CUDA version
python ./foundationpose_ros_multi.py                                  # normal operation
python ./foundationpose_ros_multi.py --reset_calibration              # new baseline
python ./foundationpose_ros_multi.py --collect_metrics --calibration_views 5   # thesis metrics
```

<details>
<summary>Optional: learned inspection (GOOD-only anomaly detection)</summary>

Install once, inside the FoundationPose conda env (never with the system `pip`), pinning the
installed torch so pip cannot replace it with a new CUDA build:
`conda activate foundationpose_ros && pip freeze | grep -E '^(torch|torchvision)==' > /tmp/torch-pins.txt && pip install "timm>=0.9.16" -c /tmp/torch-pins.txt`.
The node finds `learned_inspection/` through `--learned_path`, `$LEARNED_INSPECTION_PATH`,
`~/xarm_ros2_ws` or `~/Documents/xarm_ros2_ws`. Copy the updated node again after pulling
this change.

```bash
export LEARNED_INSPECTION_PATH=~/xarm_ros2_ws          # where this repository is cloned
python ./foundationpose_ros_multi.py --log_dataset ~/li_data/train --log_label GOOD   # 1. log GOOD parts
python ./foundationpose_ros_multi.py --log_dataset ~/li_data/test                    # 2. log + label g/d
(cd $LEARNED_INSPECTION_PATH && python -m learned_inspection.train --data ~/li_data/train --out ~/li_models)
(cd $LEARNED_INSPECTION_PATH && python -m learned_inspection.evaluate --models ~/li_models --data ~/li_data/test --out ~/li_report --save-maps)
python ./foundationpose_ros_multi.py --learned_model ~/li_models --decision either   # 3. run in the loop
```

Details, flags and twin results: [learned_inspection/README.md](../learned_inspection/README.md).
</details>

<details>
<summary>Starting the camera on its own (without the launch file in Terminal 1)</summary>

```bash
ros2 launch realsense2_camera rs_launch.py enable_rgbd:=true enable_sync:=true \
  align_depth.enable:=true enable_color:=true enable_depth:=true pointcloud.enable:=true
```
</details>

## 5. Calibrate and sort

1. **Calibration screen.** Click a known-GOOD reference part inside the yellow ROI.
2. **Pick its mesh.** Use `w`/`s` (or the arrow keys) to move through the list, `Enter`/`Space` to
   confirm, and `Esc` to cancel.
3. **Multi-view capture.** The robot moves the wrist camera through 5 small offsets. In manual mode,
   reposition the part and press `Space` for each view. The median and range of every statistic are
   saved to `~/fp_calibration.json`.
4. Repeat for each part type, then press **`c`** to start detection.
5. Each part is tracked for 25 frames, classified GOOD or DEFECT, transformed to `link_base`, and
   picked into the matching bin. The grasp node then publishes `/robot/ready_for_detection` and the
   cycle repeats.
6. With `--collect_metrics`, press `g` (GOOD), `d` (DEFECT) or `s` (skip) after each decision to record
   ground truth, and `q` to save and quit. Sessions are written to `thesis_metrics/`. Copy them to
   `results/metrics/<object>/` and run `python3 results/summarize_metrics.py`.

## 6. Adding a new object

FoundationPose is model-based. It needs a mesh of the part, but no training or retraining. The
defect checks are calibrated from one GOOD sample, so a new part takes about 5 steps.

1. **Mesh.** Export or scan the part and save it as `perception/demo_data/<name>/<name>.obj` (`.stl`
   also works), then copy it into the FoundationPoseROS2 `demo_data/` folder. The file name becomes
   the object name everywhere.
   * Use **metres**. The twin refuses meshes larger than 1 m, which usually means millimetres.
   * Export the part **resting face-down along −Z**. The transform node checks roll and pitch, and a
     tilted mesh frame can make a flat part look "not graspable".
   * Avoid `cube`, `square`, `cylinder`, `sphere` and `rect` in the name unless the part really has that
     shape. The shape matcher applies extra rules to those names.
2. **Try it in the twin first.** No robot is needed, and the twin reads the same folder:
   ```bash
   python digital_twin/run_twin.py --list-objects
   python digital_twin/run_twin.py --parts <name>@280,60 cube@330,-40 \
       --set <name>.z_grasp=15 --set <name>.gripper_pos=320 --save-wrist wrist.png
   python digital_twin/run_twin.py --kinds <name>,cube,cylinder --trials 20 \
       --set <name>.z_grasp=15 --set <name>.gripper_pos=320
   ```
   Adjust `z_grasp` and `gripper_pos` until the part is picked reliably. A good starting point is a
   `z_grasp` a little below half the part height, and a `gripper_pos` that closes 5–10 mm narrower
   than the part.

   | `gripper_pos` | 850 | 750 | 650 | 550 | 450 | 350 | 250 | 150 |
   |---|---|---|---|---|---|---|---|---|
   | Finger opening (twin) | 89 mm | 80 | 71 | 61 | 50 | 40 | 29 | 18 |

   The fingers close along the tool Y axis. With `yaw_override = 0` that is world Y; with 90° it is
   world X. The gripper opens to about 86 mm, so the grip direction must be narrower than that.
3. **Grasp table.** Add the tuned entry to `GRASP_CONFIGS` in
   `src/foundationpose_bridge/foundationpose_bridge/fp_grasp_xarm_api.py`, and the same entry to
   `digital_twin/xarm5_twin/cell_config.py`. `pytest` fails until the two match. Without an entry,
   the robot falls back to `DEFAULT_GRASP_CONFIG` (z = 25 mm, gripper 550, about 61 mm).
4. **Calibrate the new part only.** Keep the existing calibration and open the calibration screen:
   ```bash
   python ./foundationpose_ros_multi.py --add_objects
   ```
   Click a GOOD sample of the new part, select its mesh, capture the views, then press `c`.
   `--reset_calibration` would erase the other parts' baselines.
5. **Validate.** Run with `--collect_metrics` on a few GOOD and DEFECT samples, then copy the session
   to `results/metrics/<name>/` and run `python3 results/summarize_metrics.py`.

## Useful checks

```bash
ros2 topic echo /transformed_detected_objects --once     # what the grasp node receives
ros2 run tf2_tools view_frames                           # link_base -> camera_color_optical_frame
ros2 topic echo /tf_static --once
ros2 daemon stop                                         # after switching workspaces / DDS profiles
```

For a live 3-D view of the arm and detections, run the
[digital twin mirror](../digital_twin/README.md#live-mirror-of-the-real-robot-ros-2):
`python3 digital_twin/ros2_mirror.py`.
