cmake_minimum_required(VERSION 3.0.2)
project(livox_laser_simulation)

add_compile_options(-std=c++17 -O3)

find_package(catkin REQUIRED COMPONENTS
  gazebo_ros
  pcl_conversions
  pcl_ros
  roscpp
  tf
)
find_package(gazebo REQUIRED)
find_package(PCL REQUIRED COMPONENTS common io)
find_library(GAZEBO_RAY_PLUGIN_LIBRARY
  NAMES RayPlugin
  HINTS ${GAZEBO_LIBRARY_DIRS}
  PATHS /usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}/gazebo-11/plugins
  PATH_SUFFIXES plugins
)
if(NOT GAZEBO_RAY_PLUGIN_LIBRARY)
  message(FATAL_ERROR "Gazebo Classic RayPlugin library was not found")
endif()

catkin_package(
  INCLUDE_DIRS include
  LIBRARIES livox_laser_simulation
  CATKIN_DEPENDS gazebo_ros pcl_conversions pcl_ros roscpp tf
  DEPENDS GAZEBO PCL
)

include_directories(
  include
  ${catkin_INCLUDE_DIRS}
  ${GAZEBO_INCLUDE_DIRS}
  ${PCL_INCLUDE_DIRS}
)
add_definitions(${GAZEBO_CXX_FLAGS})

add_library(livox_laser_simulation SHARED
  src/livox_points_plugin.cpp
  src/livox_ode_multiray_shape.cpp
)
target_link_libraries(livox_laser_simulation
  ${catkin_LIBRARIES}
  ${GAZEBO_LIBRARIES}
  ${GAZEBO_RAY_PLUGIN_LIBRARY}
  ${PCL_LIBRARIES}
)

install(TARGETS livox_laser_simulation
  LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
)
install(DIRECTORY include/${PROJECT_NAME}/
  DESTINATION ${CATKIN_PACKAGE_INCLUDE_DESTINATION}
)
