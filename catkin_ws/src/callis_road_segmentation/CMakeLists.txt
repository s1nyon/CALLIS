cmake_minimum_required(VERSION 3.0.2)
project(callis_road_segmentation)

find_package(catkin REQUIRED)
catkin_python_setup()
catkin_package()

install(PROGRAMS
  scripts/live_semantic_segmentation.py
  scripts/live_ugv_segformer.py
  scripts/live_open_vocab_seg_node.py
  scripts/open_vocab_gpu_server.py
  scripts/build_semantic_ground_truth.py
  scripts/build_high_alt_ground_truth.py
  scripts/prepare_semantic_dataset_v2.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(FILES
  scripts/open_vocab_convnext_fpn.py
  scripts/open_vocab_encoder.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY
  config
  requirements
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
