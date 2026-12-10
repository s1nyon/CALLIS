cmake_minimum_required(VERSION 3.0.2)
project(callis_vlm)

find_package(catkin REQUIRED)
catkin_python_setup()
catkin_package()

install(FILES
  scripts/qwen_client.py
  scripts/recon_prompt.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY
  config
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
