cmake_minimum_required(VERSION 3.0.2)
project(callis_rviz_plugins)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_AUTOMOC ON)

find_package(catkin REQUIRED COMPONENTS
  pluginlib
  roscpp
  roslib
  rviz
  sensor_msgs
  std_msgs
)

find_package(Qt5 REQUIRED COMPONENTS Core Widgets)
find_package(PkgConfig REQUIRED)
pkg_check_modules(OGRE REQUIRED OGRE)

catkin_package(
  LIBRARIES ${PROJECT_NAME}
  CATKIN_DEPENDS pluginlib roscpp roslib rviz sensor_msgs std_msgs
)

include_directories(
  src
  ${catkin_INCLUDE_DIRS}
  ${OGRE_INCLUDE_DIRS}
)

add_library(${PROJECT_NAME}
  src/holo_point_cloud_display.cpp
  src/holo_point_cloud_display.h
)

target_link_libraries(${PROJECT_NAME}
  ${catkin_LIBRARIES}
  ${OGRE_LIBRARIES}
  Qt5::Core
  Qt5::Widgets
)

target_compile_definitions(${PROJECT_NAME} PRIVATE QT_NO_KEYWORDS)

install(TARGETS ${PROJECT_NAME}
  ARCHIVE DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(FILES plugin_description.xml
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)

install(DIRECTORY ogre_media
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
