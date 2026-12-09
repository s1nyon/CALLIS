cmake_minimum_required(VERSION 3.0.2)
project(callis_sim)

find_package(catkin REQUIRED COMPONENTS gazebo_ros)
catkin_python_setup()
catkin_package()

catkin_install_python(PROGRAMS
  scripts/aerial_payload_imu_node.py
  scripts/aerial_rtk_gnss_node.py
  scripts/align_uav_odom.py
  scripts/align_ugv_odom.py
  scripts/generate_aerial_lidar_patterns.py
  scripts/generate_high_alt_corridor_world.py
  scripts/px4_uav_bridge_node.py
  scripts/render_callis_sdf.py
  scripts/rviz_robot_markers.py
  scripts/stage_h0_eval.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(PROGRAMS
  scripts/launch_rviz_after_sim.sh
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY
  config
  launch
  models
  urdf
  worlds
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
