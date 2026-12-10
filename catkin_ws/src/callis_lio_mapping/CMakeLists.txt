cmake_minimum_required(VERSION 3.0.2)
project(callis_lio_mapping)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(catkin REQUIRED)
find_package(Eigen3 REQUIRED)

catkin_python_setup()
catkin_package(
  LIBRARIES callis_pose_graph_solver
)

add_library(callis_pose_graph_solver SHARED
  src/pose_graph_solver_c_api.cpp
)
target_include_directories(callis_pose_graph_solver PRIVATE ${EIGEN3_INCLUDE_DIR})
target_compile_options(callis_pose_graph_solver PRIVATE -O3 -Wall -Wextra)

install(TARGETS callis_pose_graph_solver
  ARCHIVE DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

catkin_install_python(PROGRAMS
  scripts/livox_timed_bridge.py
  scripts/lio_gnss_fusion_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
