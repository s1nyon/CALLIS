cmake_minimum_required(VERSION 3.0.2)
project(callis_semantic_fusion_3d)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  sensor_msgs
  std_msgs
  nav_msgs
  geometry_msgs
)

catkin_python_setup()

catkin_package(
  INCLUDE_DIRS include
  LIBRARIES callis_aerial_fusion_core callis_low_alt_submap_core
  CATKIN_DEPENDS roscpp sensor_msgs std_msgs nav_msgs geometry_msgs
)

include_directories(
  include
  ${catkin_INCLUDE_DIRS}
)

# Pure C++17 high-altitude sliding-window 3D semantic fusion core + C ABI (zero ROS deps)
add_library(callis_aerial_fusion_core SHARED
  src/aerial_fusion_core.cpp
  src/aerial_fusion_c_api.cpp
)
target_compile_options(callis_aerial_fusion_core PRIVATE -O3 -Wall -Wextra)

# Pure C++17 low-altitude keyframe submap reassembly core + C ABI (zero ROS deps)
find_package(OpenMP QUIET)
add_library(callis_low_alt_submap_core SHARED
  src/submap_reassemble_core.cpp
)
target_compile_options(callis_low_alt_submap_core PRIVATE -O3 -Wall -Wextra)
if(OpenMP_CXX_FOUND)
  target_link_libraries(callis_low_alt_submap_core PRIVATE OpenMP::OpenMP_CXX)
endif()

# Native C++17 real-time ROS node
add_executable(aerial_semantic_fusion_node
  src/aerial_semantic_fusion_node.cpp
)
target_compile_options(aerial_semantic_fusion_node PRIVATE -O3 -Wall -Wextra)
target_link_libraries(aerial_semantic_fusion_node
  callis_aerial_fusion_core
  ${catkin_LIBRARIES}
)

install(TARGETS callis_aerial_fusion_core callis_low_alt_submap_core aerial_semantic_fusion_node
  ARCHIVE DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY include/${PROJECT_NAME}/
  DESTINATION ${CATKIN_PACKAGE_INCLUDE_DESTINATION}
)

install(DIRECTORY launch config
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)

install(PROGRAMS
  scripts/aerial_semantic_fusion.py
  scripts/evaluate_low_alt_map.py
  scripts/fuse_road_semantics.py
  scripts/fuse_semantic_classes.py
  scripts/live_semantic_fusion.py
  scripts/merge_semantic_maps.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
# Shared pure-NumPy helper modules imported by the scripts above.
install(FILES
  scripts/cpp_low_alt_submap.py
  scripts/holo_tile_streamer.py
  scripts/holo_viz_palette.py
  scripts/keyframe_submap_store.py
  scripts/semantic_fusion_utils.py
  scripts/semantic_projection_filters.py
  scripts/ugv_coop_layer.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
