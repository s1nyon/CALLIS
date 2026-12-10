cmake_minimum_required(VERSION 3.0.2)
project(callis_active_recon)

find_package(catkin REQUIRED)
catkin_python_setup()
catkin_package()

catkin_install_python(PROGRAMS
  scripts/offline_active_recon_demo.py
  scripts/active_recon_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(FILES
  scripts/hole_extractor.py
  scripts/viewpoint_planner.py
  scripts/som_renderer.py
  scripts/recon_controller.py
  scripts/web_console.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY
  config
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
