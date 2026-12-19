# syntax=docker/dockerfile:1
#
# "Try it" image: the MuJoCo digital twin, the twin data generator and the cloud VLM inspection.
# CPU only, no ROS, no GPU. Runs on Linux, macOS and Windows (Docker Desktop).
#
#   docker compose run --rm twin                    # one sorting cycle + a wrist-camera picture in ./output/
#
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Software (CPU) offscreen rendering, the same setup as CI. The viewer service switches to glfw.
    MUJOCO_GL=osmesa \
    PYOPENGL_PLATFORM=osmesa

# Python 3.10 (same as ROS 2 Humble and CI) plus the GL libraries MuJoCo needs for
# offscreen rendering (OSMesa) and for the interactive viewer (GLFW over X11).
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev \
        libosmesa6 libgl1 libgl1-mesa-dri libegl1 libglfw3 libglew2.2 \
        libxrandr2 libxinerama1 libxcursor1 libxi6 libxkbcommon0 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/local/bin/python

COPY digital_twin/requirements.txt /tmp/twin-requirements.txt
# Twin + twin data generator (manifold3d) + VLM inspection (anthropic, pydantic).
# torch is left out on purpose: it adds several GB and is only needed to *train* the learned
# detector, which belongs on the GPU (perception) image.
RUN pip install -r /tmp/twin-requirements.txt \
        "manifold3d" "anthropic>=2.23" "pydantic>=2"

WORKDIR /ws
# Only what the twin needs. The config-sync test reads the real ROS 2 nodes in src/foundationpose_bridge.
COPY digital_twin ./digital_twin
COPY perception ./perception
COPY learned_inspection ./learned_inspection
COPY results ./results
COPY src/foundationpose_bridge ./src/foundationpose_bridge

WORKDIR /ws/digital_twin
CMD ["python", "run_twin.py", "--tuned", "--save-wrist", "/output/wrist_camera.png"]
