cmake_minimum_required(VERSION 3.0.2)
project(callis_satellite_roads)

find_package(catkin REQUIRED)
catkin_python_setup()
catkin_package()

install(PROGRAMS
  scripts/capture_gazebo_satellite.py
  scripts/extract_road_graph.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY
  config
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
