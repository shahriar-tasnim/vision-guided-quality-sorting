# syntax=docker/dockerfile:1
#
# Real-robot image: ROS 2 Humble + this repository's workspace (xArm driver, RealSense driver,
# hand-eye TF, transform node, grasp node) + RViz + the digital-twin live mirror.
# No GPU needed. Pose estimation runs in the separate "perception" image.
#
#   docker compose --profile robot up robot          # Terminal 1 (driver, camera, TF, RViz)
#   docker compose --profile robot run --rm grasp    # Terminal 2 (moves the arm!)
#
FROM osrf/ros:humble-desktop

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ROS_DISTRO=humble \
    WS=/opt/xarm_ws

SHELL ["/bin/bash", "-c"]

# The packages this project actually launches, and only those. Building all of xarm_ros2 would
# also pull in Gazebo and MoveIt, which the real-robot pipeline never uses.
ARG ROS_PACKAGES="foundationpose_bridge easy_handeye2 aruco_ros"

WORKDIR ${WS}
COPY src ./src

# rosdep resolves everything from package.xml (librealsense2, find_object_2d, tf_transformations, ...).
# Gazebo/MoveIt packages are skipped by building only the packages above and the packages they need.
RUN apt-get update \
    && rosdep update --rosdistro ${ROS_DISTRO} \
    && PKG_PATHS=$(colcon list --packages-up-to ${ROS_PACKAGES} --paths-only) \
    && rosdep install --from-paths ${PKG_PATHS} --ignore-src -r -y \
    && apt-get install -y --no-install-recommends \
        python3-pip ros-${ROS_DISTRO}-rmw-cyclonedds-cpp \
        libosmesa6 libglfw3 \
    && rm -rf /var/lib/apt/lists/*

RUN source /opt/ros/${ROS_DISTRO}/setup.bash \
    && colcon build --packages-up-to ${ROS_PACKAGES} \
        --cmake-args -DCMAKE_BUILD_TYPE=Release \
    && rm -rf build log

# Digital twin (MuJoCo) for ros2_mirror.py. numpy stays < 2 because ROS Humble's own Python
# packages (cv_bridge, tf_transformations) are built against numpy 1.x.
COPY digital_twin/requirements.txt /tmp/twin-requirements.txt
RUN pip install -r /tmp/twin-requirements.txt "numpy<2"

# Hand-eye calibration used in the thesis, where the TF publisher looks for it by name.
RUN mkdir -p /root/.ros2/easy_handeye2/calibrations \
    && cp ${WS}/src/foundationpose_bridge/config/xarm_rs_on_hand_calibration.calib \
          /root/.ros2/easy_handeye2/calibrations/

COPY digital_twin /ws/digital_twin
COPY perception /ws/perception
COPY docker/ros_entrypoint.sh /ros_entrypoint.sh
RUN chmod +x /ros_entrypoint.sh

WORKDIR /ws
ENTRYPOINT ["/ros_entrypoint.sh"]
CMD ["bash"]
