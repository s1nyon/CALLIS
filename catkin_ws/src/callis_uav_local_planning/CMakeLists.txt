cmake_minimum_required(VERSION 3.0.2)
project(callis_uav_local_planning)

find_package(catkin REQUIRED)

catkin_python_setup()
catkin_package()

catkin_install_python(PROGRAMS
  scripts/pointcloud_odom_adapter.py
  scripts/super_px4_bridge.py
  scripts/super_waypoint_feeder.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
