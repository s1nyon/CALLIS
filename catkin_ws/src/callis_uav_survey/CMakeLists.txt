cmake_minimum_required(VERSION 3.0.2)
project(callis_uav_survey)

find_package(catkin REQUIRED)
catkin_python_setup()
catkin_package()

install(PROGRAMS
  scripts/collect_mapping_run.py
  scripts/collect_rgb_city_survey.py
  scripts/render_city_rgb_route_plan.py
  scripts/plan_corridor_coverage_route.py
  scripts/plan_network_survey_route.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY
  config
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
