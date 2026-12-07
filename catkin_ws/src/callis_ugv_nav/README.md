# callis_ugv_nav

`[low-alt]` 大创低空空地协同地面无人车（Husky UGV）三维语义导航包。消费无人机 `0.08 m` 实时三维语义地图（`/callis/live/semantic_map` 或离线 `.npz`），结合 Husky 车载 SICK LMS1xx 2D 激光雷达（`/front/scan`）与 VLM 主动侦察节点（`callis_active_recon`），实现“三维语义先验全局选路 + 车端激光实时避障 + 盲区触发无人机前出补扫”的完整空地协同闭环。

## 模块划分

- `config/ugv_nav.yaml`：2.5D 代价图、语义代价表（对齐 `semantic_classes_v1.json`）、A\*、Pure Pursuit + 2D 激光护盾与空地协同参数。
- `scripts/traversability_grid.py`：纯 NumPy 3D 语义体素 → 2.5D 语义可通行代价图、坡度/净空障碍检测、倒角距离膨胀与 RGB 俯视图渲染。
- `scripts/semantic_planner.py`：8 邻域语义加权 A\*、视线剪枝与 Chaikin 安全平滑、路径未知盲区比例与中心提取。
- `scripts/ugv_controller.py`：Pure Pursuit 路径跟踪 + 2D 激光雷达局部避障护盾与紧急制动/卡滞检测。
- `scripts/air_ground_coordinator.py`：空地协同状态机（增量地图动态重规划、未知盲区自动触发 UAV 主动补扫、自然语言目的地解析）。
- `scripts/ugv_nav_node.py`：ROS 1 节点适配器，对接 `/callis/live/semantic_map`、`/callis/ugv/pose`、`/front/scan`、`/cmd_vel` 及 Web 控制台状态/目标话题。
- `scripts/test_ugv_nav.py`：全套离线单元测试与基于真实小城 `.npz` 语义地图的规划基准测试。

## 常用命令

```bash
# 离线单元测试
python3 -m unittest -v catkin_ws/src/callis_ugv_nav/scripts/test_ugv_nav.py

# 场景 A：静态小城语义地图 + Husky 自主导航与 2D 激光避障
bash start.sh profile:=low_alt gui:=true spawn_ugv:=true ugv_nav:=true \
  ugv_static_map:=artifacts/sitl/full_city_v9_30deg_10k_23m_fullroute_10min_20261130_161622/final_semantic_map.npz \
  ugv_goal:=42,44

# 场景 B：完整空地协同（UAV 7 m 实时建图 + SUPER + VLM 主动侦察 + Husky 增量导航）
bash start.sh profile:=low_alt gui:=true live_semantic_mapping:=true gnss_fusion:=true planner:=super \
  survey_route:=catkin_ws/src/callis_uav_survey/config/callis_7m_small_city_sam_road.json \
  active_recon:=vlm recon_budget_s:=180 standby_after_recon:=true \
  spawn_ugv:=true ugv_nav:=true ugv_goal:=42,44
```
