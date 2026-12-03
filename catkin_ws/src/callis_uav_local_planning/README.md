# callis_uav_local_planning

`callis_uav_local_planning` 负责将 `SUPER` 三维局部避障规划器接入 CALLIS 低空（4–20 m AGL）建图与 V2 主动侦察闭环。

## 节点与接口

- `scripts/pointcloud_odom_adapter.py`：将 `/cloud_registered` 与 `/callis/lio_gnss/odometry`（或 `/Odometry`）统一转换到 `callis_map` 坐标系，输出 `/callis/super/cloud` 与 `/callis/super/odom`（`uav/base_link` 位姿）。
- `scripts/super_px4_bridge.py`：管理 PX4 解锁、OFFBOARD 起飞至巡航高度、坐标偏置标定与安全看门狗，将 `/callis/super/pos_cmd`（`quadrotor_msgs/PositionCommand`）转为 `/mavros/setpoint_raw/local`，并持续发布 `/callis/super/bridge_state` JSON 供航线喂点器与 `callis_active_recon` 协调。
- `scripts/super_waypoint_feeder.py`：顺序读取 `survey_route` JSON 航点并发布到 `/callis/super/goal`，到达终点后可选自动降落或交棒给 `callis_active_recon`。
- `config/callis_super_mapping.yaml`：面向 `callis_small_city` 街区环境调优的 `ROG-Map` 与 `SUPER` 轨迹优化参数（支持 1–22 m 垂向空域）。

## 单元测试

```bash
python3 catkin_ws/src/callis_uav_local_planning/scripts/test_super_local_planning.py
```
