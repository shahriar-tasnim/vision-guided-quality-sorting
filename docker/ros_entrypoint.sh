#!/bin/bash
# Sources ROS 2 and the built workspace, then runs the given command.
set -e
source /opt/ros/humble/setup.bash
source /opt/xarm_ws/install/setup.bash

# A calibration file mounted at /data/calibrations wins over the one baked into the image.
if compgen -G "/data/calibrations/*.calib" > /dev/null; then
    cp /data/calibrations/*.calib /root/.ros2/easy_handeye2/calibrations/
fi

for arg in "$@"; do
    if [ "$arg" = "robot_ip:=unset" ]; then
        echo "ROBOT_IP is not set. Run: cp .env.example .env  and put your xArm's IP address in .env"
        exit 1
    fi
done

exec "$@"
