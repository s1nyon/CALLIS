# callis_lio_mapping

`callis_lio_mapping` 提供低空（4–20 m AGL）建图主线的 `FAST-LIO2` 前端桥接与异步 `LIO + GNSS` 位姿图融合后端。

## 节点与职责

- `scripts/livox_timed_bridge.py`：订阅 Gazebo `/uav/lidar/points`（`PointCloud2`），剔除 `<0.5 m` 自反射点并合成逐点 `offset_time`，发布 `/uav/lidar/points_custom`（`livox_ros_driver/CustomMsg`）供 `FAST-LIO2` 使用。
- `scripts/gnss_fusion_core.py` / `scripts/lio_gnss_fusion_node.py`：订阅原始 `/Odometry` 与 `/mavros/global_position/raw/fix`，在 `callis_map` 局部 ENU 坐标系下完成初始航向对齐与 Huber 鲁棒关键帧位姿图优化，消除长航程 XY/Z 漂移，并发布：
  - `/callis/lio_gnss/odometry`（`nav_msgs/Odometry`，`callis_map`）
  - `/callis/lio_gnss/keyframe_poses`（`std_msgs/String` JSON，供 `callis_semantic_fusion_3d` 异步重拼关键帧子图）
  - `/callis/lio_gnss/stats`（`std_msgs/String` JSON）
  - `callis_map -> camera_init` TF

## 单元测试

```bash
python3 catkin_ws/src/callis_lio_mapping/scripts/test_gnss_fusion.py
```
