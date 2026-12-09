cmake_minimum_required(VERSION 3.0.2)
project(callis_road_segmentation)

find_package(catkin REQUIRED)
catkin_package()

install(PROGRAMS
  scripts/live_nadir_road.py
  scripts/live_semantic_segmentation.py
  scripts/live_ugv_segformer.py
  scripts/build_semantic_ground_truth.py
  scripts/correct_visible_ocean_labels.py
  scripts/prepare_semantic_dataset.py
  scripts/prepare_semantic_dataset_v2.py
  scripts/train_semantic_unet.py
  scripts/infer_semantic_unet.py
  scripts/evaluate_semantic_models.py
  scripts/visualize_semantic_results.py
  scripts/run_segformer.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(FILES
  scripts/unet_inference.py
  scripts/uavid_model.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(FILES UAVID_LICENSE.txt DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})

install(DIRECTORY
  config
  launch
  requirements
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
