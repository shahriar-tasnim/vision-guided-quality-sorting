# Running the real system

Step-by-step guide for the physical cell: a uFactory xArm5 with the xArm Gripper, an Intel RealSense
D435i mounted on the wrist, and a GPU workstation.

Tested setup: Ubuntu 22.04, ROS 2 Humble, CUDA 12.x, Python 3.10, conda.

---

## 1. Build the ROS 2 workspace

```bash
git clone https://github.com/shahriar-tasnim/xarm_ros2_ws.git ~/xarm_ros2_ws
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
