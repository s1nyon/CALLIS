FROM osrf/ros@sha256:f138c82f326f179e8510eb03f40ee7ccaf16538e5577ab8550af74c4e12616de

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    ros-noetic-husky-simulator \
    ros-noetic-mavros \
    ros-noetic-mavros-extras \
    ros-noetic-mavros-msgs \
    ros-noetic-rviz \
    python3-jinja2 \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /tmp/px4-setup/Tools/setup && \
    curl -fsSL https://raw.githubusercontent.com/PX4/PX4-Autopilot/v1.14.4/Tools/setup/ubuntu.sh \
      -o /tmp/px4-setup/Tools/setup/ubuntu.sh && \
    curl -fsSL https://raw.githubusercontent.com/PX4/PX4-Autopilot/v1.14.4/Tools/setup/requirements.txt \
      -o /tmp/px4-setup/Tools/setup/requirements.txt && \
    HOME=/tmp bash /tmp/px4-setup/Tools/setup/ubuntu.sh --no-sim-tools --no-nuttx && \
    rm -rf /tmp/px4-setup /var/lib/apt/lists/*

RUN chmod -R a+rX /tmp/.local

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgstreamer-plugins-base1.0-dev \
    && rm -rf /var/lib/apt/lists/*

RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-noetic-gazebo-plugins \
    ros-noetic-pcl-ros \
    ros-noetic-rosfmt \
    libdw-dev \
    && ln -sfn /usr/include/eigen3/Eigen /usr/include/Eigen \
    && rm -rf /var/lib/apt/lists/*

COPY docker/geoids/egm96-5.tar.bz2 /tmp/egm96-5.tar.bz2

RUN mkdir -p /usr/share/GeographicLib && \
    tar -xjf /tmp/egm96-5.tar.bz2 -C /usr/share/GeographicLib && \
    test -s /usr/share/GeographicLib/geoids/egm96-5.pgm && \
    rm -f /tmp/egm96-5.tar.bz2

RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-noetic-move-base \
    ros-noetic-costmap-2d \
    ros-noetic-global-planner \
    ros-noetic-teb-local-planner \
    ros-noetic-dwa-local-planner \
    ros-noetic-voxel-grid \
    ros-noetic-clear-costmap-recovery \
    ros-noetic-rotate-recovery \
    && rm -rf /var/lib/apt/lists/*

ENV PATH="/tmp/.local/bin:${PATH}"
ENV DISABLE_ROS1_EOL_WARNINGS=1

WORKDIR /workspace
CMD ["bash"]
