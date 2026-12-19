#!/bin/bash
# Entry point of the perception image.
#   check              test the GPU, CUDA extensions, ROS 2 and the weights
#   download-weights   fetch FoundationPose + SAM2 weights into the /weights volume
#   anything else      run it inside the ROS 2 environment (default: the perception node)
set -e
source /opt/ros/humble/setup.bash
cd /opt/perception

case "$1" in
    check)
        shift; exec python3 /usr/local/bin/check_perception.py "$@" ;;
    download-weights)
        shift; exec /usr/local/bin/download-weights "$@" ;;
esac

if [[ "$*" == *foundationpose_ros_multi.py* ]]; then
    if [ ! -d /weights/foundationpose/2023-10-28-18-33-37 ] || [ ! -d /weights/foundationpose/2024-01-11-20-02-45 ]; then
        echo "FoundationPose weights are missing in ./weights/foundationpose."
        echo "Run once:  docker compose --profile perception run --rm perception download-weights"
        exit 1
    fi
    if [ -z "$DISPLAY" ]; then
        echo "WARNING: DISPLAY is not set. The calibration and detection windows need X11 (see docs/DOCKER.md)."
    fi
fi

exec "$@"
