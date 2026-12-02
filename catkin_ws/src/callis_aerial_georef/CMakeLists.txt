cmake_minimum_required(VERSION 3.0.2)
project(callis_aerial_georef)

find_package(catkin REQUIRED)

catkin_python_setup()

catkin_package()

catkin_install_python(PROGRAMS
  scripts/aerial_georef_node.py
  scripts/benchmark_stage_h1.py
  scripts/test_aerial_georef.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
