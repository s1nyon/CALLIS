cmake_minimum_required(VERSION 3.0.2)
project(callis_ugv_nav)

add_compile_options(-std=c++17 -O3 -Wall -Wextra)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  costmap_2d
  pluginlib
  nav_msgs
  sensor_msgs
  geometry_msgs
  std_msgs
  gazebo_msgs
  tf2_ros
)

find_package(Eigen3 REQUIRED)

catkin_python_setup()
catkin_package(
  INCLUDE_DIRS include
  LIBRARIES callis_semantic_costmap_layer
  CATKIN_DEPENDS roscpp costmap_2d pluginlib nav_msgs sensor_msgs geometry_msgs std_msgs gazebo_msgs tf2_ros
)

include_directories(
  include
  ${catkin_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIRS}
)

add_library(callis_semantic_costmap_layer
  src/semantic_costmap_layer.cpp
)
target_link_libraries(callis_semantic_costmap_layer
  ${catkin_LIBRARIES}
)

add_executable(ugv_lidar_obstacle_filter
  src/ugv_lidar_obstacle_filter.cpp
)
target_link_libraries(ugv_lidar_obstacle_filter
  ${catkin_LIBRARIES}
)

add_executable(ugv_map_localizer
  src/ugv_map_localizer.cpp
)
target_link_libraries(ugv_map_localizer
  ${catkin_LIBRARIES}
)

catkin_install_python(PROGRAMS
  scripts/traversability_grid.py
  scripts/semantic_planner.py
  scripts/ugv_controller.py
  scripts/air_ground_coordinator.py
  scripts/corridor_scout_planner.py
  scripts/uav_scout_executor.py
  scripts/move_base_bridge.py
  scripts/ugv_nav_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(TARGETS callis_semantic_costmap_layer ugv_lidar_obstacle_filter ugv_map_localizer
  ARCHIVE DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(FILES costmap_plugins.xml
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)

install(DIRECTORY
  config
  launch
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
