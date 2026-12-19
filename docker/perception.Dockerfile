# syntax=docker/dockerfile:1
#
# GPU perception image: FoundationPose + SAM2 + the defect-detection node + learned inspection,
# on CUDA 12.1 + ROS 2 Humble with the system Python 3.10. No conda: ROS 2 Humble and
# FoundationPose share one interpreter, so there is no conda-vs-ROS PATH juggling.
#
#   docker compose --profile perception run --rm perception check            # is the GPU stack OK?
#   docker compose --profile perception run --rm perception download-weights # once
#   docker compose --profile robot run --rm perception                       # Terminal 3
#
# Build time is long (30-60 min): pytorch3d, nvdiffrast and FoundationPose's CUDA extensions
# are compiled from source. The result is cached, so later builds are quick.

ARG CUDA_IMAGE=nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04
FROM ${CUDA_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ROS_DISTRO=humble

SHELL ["/bin/bash", "-c"]

# ---- ROS 2 Humble (only what the perception node imports) + build tools ------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl ca-certificates gnupg lsb-release software-properties-common \
    && add-apt-repository universe \
    && curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
        -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(lsb_release -cs) main" \
        > /etc/apt/sources.list.d/ros2.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        ros-${ROS_DISTRO}-ros-base \
        ros-${ROS_DISTRO}-cv-bridge \
        ros-${ROS_DISTRO}-vision-msgs \
        ros-${ROS_DISTRO}-sensor-msgs \
        ros-${ROS_DISTRO}-rmw-cyclonedds-cpp \
        python3-pip python3-dev python3-tk \
        git wget cmake build-essential ninja-build \
        libeigen3-dev pybind11-dev libboost-system-dev libboost-program-options-dev \
        libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 libegl1 libgles2 \
        libx11-xcb1 libxkbcommon-x11-0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
        libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-xinerama0 libxcb-xfixes0 libxcb-cursor0 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/local/bin/python

# ---- PyTorch -----------------------------------------------------------------------------------
# torch 2.1.0 on PyPI is the CUDA 12.1 build, the same version FoundationPoseROS2 uses.
# Newer GPUs (RTX 50xx / Blackwell) need a newer torch + CUDA: see docs/DOCKER.md.
ARG TORCH_VERSION=2.1.0
ARG TORCHVISION_VERSION=0.16.0
ARG TORCH_INDEX_URL=https://pypi.org/simple
RUN pip install --index-url ${TORCH_INDEX_URL} \
        torch==${TORCH_VERSION} torchvision==${TORCHVISION_VERSION} \
    && pip freeze | grep -E '^(torch|torchvision)==' > /etc/torch-constraints.txt

# CUDA architectures to compile for: Turing (RTX 20xx) to Hopper, plus PTX for newer GPUs.
# Set e.g. TORCH_CUDA_ARCH_LIST=8.6 to build only for your GPU and save a lot of build time.
ARG TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0+PTX"
ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    FORCE_CUDA=1 \
    MAX_JOBS=4

# ---- Python dependencies (curated from FoundationPoseROS2's requirements.txt) -------------------
COPY docker/perception-requirements.txt /tmp/perception-requirements.txt
RUN pip install -r /tmp/perception-requirements.txt -c /etc/torch-constraints.txt
# ultralytics and albumentations pull in opencv-python(-headless). Keep exactly one OpenCV, with
# GUI support for the calibration and detection windows.
RUN pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python-headless; \
    pip install --force-reinstall --no-deps "opencv-contrib-python==4.10.0.84"

# The tag really is spelled with a capital V upstream
ARG PYTORCH3D_VERSION=V0.7.8
RUN pip install --no-build-isolation \
        "git+https://github.com/facebookresearch/pytorch3d.git@${PYTORCH3D_VERSION}"

# ---- FoundationPose (pinned) and its CUDA / C++ extensions --------------------------------------
ARG FOUNDATIONPOSE_COMMIT=a1b694b83e633c2cb6115b9063d940a687759392
ARG NVDIFFRAST_COMMIT=253ac4fcea7de5f396371124af597e6cc957bfae
WORKDIR /opt/perception
RUN git clone https://github.com/NVlabs/FoundationPose.git \
    && git -C FoundationPose checkout ${FOUNDATIONPOSE_COMMIT} \
    && git clone https://github.com/NVlabs/nvdiffrast.git FoundationPose/nvdiffrast \
    && git -C FoundationPose/nvdiffrast checkout ${NVDIFFRAST_COMMIT} \
    && pip install --no-build-isolation ./FoundationPose/nvdiffrast \
    # torch >= 2.1 needs C++17 (the FoundationPoseROS2 README asks for the same edit by hand)
    && sed -i 's/c++14/c++17/g' FoundationPose/bundlesdf/mycuda/setup.py FoundationPose/mycpp/CMakeLists.txt \
    && cd FoundationPose/mycpp && mkdir -p build && cd build \
    && cmake .. -DCMAKE_BUILD_TYPE=Release -Dpybind11_DIR=/usr/lib/cmake/pybind11 \
    && make -j"$(nproc)" \
    && cd /opt/perception/FoundationPose/bundlesdf/mycuda \
    && pip install --no-build-isolation -e .

# ---- Run-time layout ----------------------------------------------------------------------------
# The node is run from /opt/perception and expects ./FoundationPose, ./demo_data and the SAM2
# checkpoint next to it. Weights live in the /weights volume, so they are downloaded once and
# survive image rebuilds. The repository is mounted at /ws so code edits need no rebuild.
COPY . /ws
RUN ln -s /weights/foundationpose /opt/perception/FoundationPose/weights \
    && ln -s /weights/sam2.1_b.pt /opt/perception/sam2.1_b.pt \
    && ln -s /ws/perception/demo_data /opt/perception/demo_data \
    && ln -s /ws/perception/foundationpose_ros_multi.py /opt/perception/foundationpose_ros_multi.py \
    && ln -s /ws/perception/cam_2_base_transform.py /opt/perception/cam_2_base_transform.py \
    && ln -s /ws/perception/roi_select.py /opt/perception/roi_select.py \
    && mkdir -p /data /weights

ENV FP_CALIBRATION_FILE=/data/fp_calibration.json \
    LEARNED_INSPECTION_PATH=/ws \
    HF_HOME=/weights/huggingface \
    TORCH_HOME=/weights/torch \
    YOLO_CONFIG_DIR=/data/.ultralytics \
    QT_X11_NO_MITSHM=1

COPY docker/perception_entrypoint.sh /perception_entrypoint.sh
COPY docker/download_weights.sh /usr/local/bin/download-weights
COPY docker/check_perception.py /usr/local/bin/check_perception.py
RUN chmod +x /perception_entrypoint.sh /usr/local/bin/download-weights

ENTRYPOINT ["/perception_entrypoint.sh"]
CMD ["python3", "foundationpose_ros_multi.py"]
