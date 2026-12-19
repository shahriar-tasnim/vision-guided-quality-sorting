# Running with Docker

Docker packages everything this project needs (ROS 2 Humble, MuJoCo, CUDA, PyTorch,
FoundationPose, SAM2, the xArm and RealSense drivers) into images, so you do not have to install
any of it on your computer. There is no conda environment, no `PATH` editing, and no colcon
build to do yourself.

There are three images. Start with the first one: it runs on any computer.

| Image | What it runs | Needs | First build |
|---|---|---|---|
| **twin** | MuJoCo digital twin, twin dataset generator, Claude VLM inspection | Docker only (Linux, macOS, Windows) | ~3 min |
| **ros** | xArm driver, RealSense driver, hand-eye TF, transform + grasp nodes, RViz, live twin mirror | Linux | ~15 min |
| **perception** | FoundationPose + SAM2 + defect detection + learned inspection | Linux, NVIDIA GPU (8 GB+) | 30–60 min |

## 1. Install Docker

* **Linux:** [Docker Engine](https://docs.docker.com/engine/install/) and the
  [post-install step](https://docs.docker.com/engine/install/linux-postinstall/) so you can run
  `docker` without `sudo`.
* **macOS / Windows:** [Docker Desktop](https://docs.docker.com/desktop/). Only the twin image is
  supported there.

Check: `docker compose version` should print v2.20 or newer.

```bash
git clone https://github.com/shahriar-tasnim/vision-guided-quality-sorting.git
cd vision-guided-quality-sorting
cp .env.example .env        # settings (robot IP, your user id, optional API key)
```

On Linux, put the output of `id -u` and `id -g` into `HOST_UID` and `HOST_GID` in `.env` if they
are not 1000, so files the containers write belong to you.

## 2. Try it: the digital twin (no robot, no GPU, no ROS)

```bash
docker compose run --rm twin
```

The first run builds the image. You then see the twin estimate the pose of six parts from
simulated depth, and pick each one into the GOOD or DEFECT bin. A picture of the wrist camera's
detections is saved to `output/wrist_camera.png`.

More things to try (anything after `twin` is a normal command inside the container):

```bash
# Record a video of a full cycle to output/twin.mp4 (takes ~3 min on a CPU)
docker compose run --rm twin python run_twin.py --tuned --record /output/twin.mp4 --width 864 --height 480 --fps 15

# 40 random layouts, compare the robot's current settings with the recommended ones
docker compose run --rm twin python run_twin.py --trials 40 --scenario random
docker compose run --rm twin python run_twin.py --trials 40 --scenario random --tuned

# Try your own grasp settings without touching the robot
docker compose run --rm twin python run_twin.py --set rectangle.z_grasp=15 --save-wrist /output/wrist.png

# Run the test suite
docker compose run --rm twin python -m pytest -q
```

**Interactive 3-D viewer (Linux).** Allow local containers to open windows once per login, then
start the viewer:

```bash
xhost +local:
docker compose --profile gui run --rm twin-viewer
```

**Learned and VLM inspection on twin data.** Generate GOOD and defective parts with real geometric
defects, then ask Claude to inspect them (put `ANTHROPIC_API_KEY` in `.env` first; this costs API
credits):

```bash
docker compose run --rm -w /ws twin python -m learned_inspection.twin_synth --out /output/li_twin/train --parts rectangle --n-good 20
docker compose run --rm -w /ws twin python -m learned_inspection.twin_synth --out /output/li_twin/test --parts rectangle --n-good 10 --n-defect 10 --seed 1
docker compose run --rm -w /ws twin python -m learned_inspection.vlm_evaluate --data /output/li_twin/test --refs /output/li_twin/train --out /output/vlm_report --dry-run   # count requests first
docker compose run --rm -w /ws twin python -m learned_inspection.vlm_evaluate --data /output/li_twin/test --refs /output/li_twin/train --out /output/vlm_report
```

Training the DINOv2 detector needs PyTorch, which lives in the perception image (section 4).

## 3. Real robot: the ROS 2 image

You need an xArm5 with the xArm Gripper, a RealSense D435i on the wrist, and a Linux PC on the
robot's network.

**One-time host setup**

1. Put the robot's IP in `.env`: `ROBOT_IP=192.168.1.xxx`.
2. RealSense USB permissions: install Intel's udev rules on the host, then unplug and replug the camera.
   ```bash
   sudo curl -fsSL https://raw.githubusercontent.com/IntelRealSense/librealsense/master/config/99-realsense-libusb.rules \
        -o /etc/udev/rules.d/99-realsense-libusb.rules
   sudo udevadm control --reload-rules && sudo udevadm trigger
   ```
3. Allow windows (RViz, calibration UI): `xhost +local:`

**Run** (one terminal each, from the repository folder):

```bash
# Terminal 1: robot driver, camera, hand-eye TF, transform node, RViz
docker compose --profile robot up robot

# Terminal 2: grasp node. THE ARM MOVES to the inspection pose when this starts.
docker compose --profile robot run --rm grasp

# Terminal 3: perception (GPU image, see section 4)
docker compose --profile robot run --rm perception

# Optional: MuJoCo mirror that follows the real arm
docker compose --profile robot run --rm mirror
```

These are the same three terminals as in [RUNNING.md](RUNNING.md#4-run), so the rest of that
guide (calibration screen, keys, metrics) applies unchanged. Useful checks:

```bash
docker compose --profile robot run --rm grasp ros2 topic echo /transformed_detected_objects --once
docker compose --profile robot run --rm grasp ros2 run tf2_tools view_frames
```

**Own hand-eye calibration.** Copy your `.calib` file to `docker-data/calibrations/`. It replaces
the thesis calibration at start-up.

## 4. GPU perception image

**One-time host setup**

1. An NVIDIA driver that supports CUDA 12.1 or newer (`nvidia-smi` works on the host).
2. The [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
   then `sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`.
3. Optional, faster build: set `TORCH_CUDA_ARCH_LIST` in `.env` to your GPU only (for example
   `8.6` for an RTX 30xx, `8.9` for an RTX 40xx).

```bash
docker compose --profile perception build perception                 # 30-60 min, once
docker compose --profile perception run --rm perception download-weights
docker compose --profile perception run --rm perception check
```

`check` should print `OK` for the GPU, nvdiffrast, FoundationPose, ROS 2, OpenCV, the weights and
learned inspection. Then run the node with the robot profile (section 3, Terminal 3). Flags go
after the script name:

```bash
docker compose --profile robot run --rm perception python3 foundationpose_ros_multi.py --reset_calibration
docker compose --profile robot run --rm perception python3 foundationpose_ros_multi.py --collect_metrics --calibration_views 5
```

Learned inspection works the same way as in
[learned_inspection/README.md](../learned_inspection/README.md); use paths under `/data` so the
results land in `docker-data/` on the host:

```bash
docker compose --profile robot run --rm perception python3 foundationpose_ros_multi.py --log_dataset /data/li_data/train --log_label GOOD
docker compose --profile perception run --rm -w /ws perception python3 -m learned_inspection.train --data /data/li_data/train --out /data/li_models
docker compose --profile robot run --rm perception python3 foundationpose_ros_multi.py --learned_model /data/li_models --decision either
```

**Where files go**

| Host folder | Contents |
|---|---|
| `weights/` | FoundationPose and SAM2 weights, DINOv2 cache (downloaded once) |
| `docker-data/fp_calibration.json` | calibration baseline |
| `docker-data/thesis_metrics/`, `docker-data/detection_images/` | `--collect_metrics` sessions, `--save_images` output |
| `output/` | twin pictures, videos and datasets |

The repository is mounted into the perception container, so edits to
`perception/foundationpose_ros_multi.py` or `learned_inspection/` take effect on the next run
without a rebuild. The ROS image has the workspace built in, so after changing
`src/foundationpose_bridge`, rebuild it: `docker compose --profile robot build robot`.

## Design choices

* **Three images instead of one.** Most people only want to see the project work, and the twin
  image is small and runs anywhere. The robot drivers need no GPU, and the GPU image takes the
  longest to build. Keeping them apart means nobody waits for CUDA compiles to try the twin, and a
  robot PC without a big GPU can still run the drivers.
* **No conda.** ROS 2 Humble on Ubuntu 22.04 uses Python 3.10, and FoundationPose runs on
  Python 3.10, so the perception image installs everything into the one system Python. The node
  imports `rclpy` and `torch` from the same interpreter, which removes the conda/ROS `PATH` clashes.
* **Pinned versions.** FoundationPose, nvdiffrast and pytorch3d are pinned to fixed commits, and
  torch 2.1 + CUDA 12.1 matches FoundationPoseROS2, so a build next year gives the same result as
  today. FoundationPose's C++ extensions are switched to C++17, the edit FoundationPoseROS2 asks
  you to make by hand.
* **Host network and IPC** for the ROS containers. The xArm is reached by IP, and ROS 2 discovery
  works between the containers and any native ROS 2 on the same machine or network, with no DDS
  configuration.
* **`privileged` + `/dev` for the camera.** The RealSense re-enumerates on USB while it starts, which
  breaks a fixed device list.
* **Weights in a folder, not in the image.** They are large and have their own licences, so they
  are downloaded once into `weights/` and reused by every rebuild.

## Troubleshooting

| Problem | Fix |
|---|---|
| `could not select device driver "nvidia"` | Install the NVIDIA Container Toolkit and restart Docker (section 4). |
| `torch sees no GPU` in `check` | `docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi` must work first. |
| `cannot open display` / `Authorization required` | Run `xhost +local:` on the host. Over SSH, use `ssh -X` and check `echo $DISPLAY`. |
| RealSense not found | udev rules (section 3), a USB 3 port and cable; `rs-enumerate-devices` on the host should list it. |
| No topics between containers | Same `ROS_DOMAIN_ID` everywhere; `ros2 daemon stop` in any native ROS 2 shell. |
| Google Drive refuses the weight download | It rate-limits popular files. `download-weights` prints the folder links: download them by hand into `weights/foundationpose/<folder>/`. |
| Permission denied in `output/` | Set `HOST_UID`/`HOST_GID` in `.env` to `id -u`/`id -g`. |
| RTX 50xx (Blackwell) GPU | torch 2.1 does not support it. Build with a newer stack: `CUDA_IMAGE=nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04`, `TORCH_VERSION=2.7.0`, `TORCHVISION_VERSION=0.22.0`, `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128`, `TORCH_CUDA_ARCH_LIST=12.0` as build args. Untested. |
