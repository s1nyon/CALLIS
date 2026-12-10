cmake_minimum_required(VERSION 3.0.2)
project(callis_semantic_sandbox)

find_package(catkin REQUIRED)

catkin_python_setup()
catkin_package()

install(FILES
  scripts/sandbox_query.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
