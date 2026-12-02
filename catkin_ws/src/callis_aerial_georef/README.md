# `callis_aerial_georef`（Callis v2.0 Stage H1 无人机高空定位与几何映射主线）

本包替代历史 7 m 低空 `callis_lio_mapping`（`FAST-LIO`）成为 Callis v2.0 无人机端 100 m 高空测绘主线，完全基于 **GNSS/RTK + 双天线航向 + ≥200 Hz IMU**，算法端**零真值、零 `FAST-LIO`**。

## 已实现的三套候选方案

| 方案 | 源码 | 核心思路 | Stage H1 实测定位 |
| --- | --- | --- | --- |
| **Scheme A** (`scheme_a`) | `src/callis_aerial_georef/scheme_a_eskf.py` | 15 维紧耦合 ESKF（杆臂补偿、双天线航向、AHRS 辅助、卡方粗差门控、Joseph 协方差更新） | **推荐实时底座**：耗时 P95 `0.24 ms`，全部 4 工况 3.3.2.2/3.3.2.3 全过 |
| **Scheme B** (`scheme_b`) | `src/callis_aerial_georef/scheme_b_pos_refinement.py` | Scheme A POS 先验 + 纯 NumPy 严格门控局部滑窗体素平面精修（仅精修 `z/roll/pitch`，Hessian 退化门控防平直路面拉偏 XY） | **推荐高精建图模式**：点云 RMSE 降至 `0.0181 m`（降幅 30.4%），重影 P95 `0.1148 m`，耗时 P95 `26.6 ms`（≥10 Hz） |
| **Scheme C** (`scheme_c`) | `src/callis_aerial_georef/scheme_c_factor_graph.py` | 20 帧 6-DoF 固定滞后因子图平滑器（SO(3) 流形 LM 优化 + Huber 鲁棒核） | 正常 RTK-FIX 轨迹最优（XY RMSE `0.0226 m`），保留作离线/后续带零偏状态平滑对照 |

## 常用入口

### 1. 运行核心单元测试
```bash
python3 catkin_ws/src/callis_aerial_georef/scripts/test_aerial_georef.py -v
```

### 2. 启动实时高空地理参考节点（ROS 容器内）
```bash
roslaunch callis_aerial_georef aerial_georef.launch scheme:=scheme_b
```
发布话题（≥10 Hz）：`/uav/aerial_georef/odom`、`/uav/aerial_georef/pose`、`/uav/aerial_georef/cloud_world`、`/uav/aerial_georef/diagnostics`。

### 3. 运行 Stage H1 多工况 Rosbag 对比评测（ROS 容器内）
```bash
python3 /workspace/catkin_ws/src/callis_aerial_georef/scripts/benchmark_stage_h1.py \
  --bag /workspace/artifacts/sitl/stage_h0_m400_realistic_20261201/flight.bag \
  --out /workspace/artifacts/sitl/stage_h1_benchmark_20261201
```
