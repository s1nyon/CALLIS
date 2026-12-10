# CALLIS `low-alt`：7 m 近空精细三维语义建图与低空空地协同（当前唯一研发主线）

> **Profile 标识**：`low_alt` ｜ **当前状态**：全面研发主线（2026-12-10 起暂停 `high-alt`）  
> **近期阶段目标**：**代码仓库全面整理与架构可控化**——暂不做现有仿真表现的局部刷分/调参，待仓库分层、数据流契约与包格式理顺且确立下一代研究范式突破方向后，再启动新功能研发。  
> **参考资料**：[架构全景控制手册（话题/TF/契约/预设唯一真相源）](ARCHITECTURE_CONTROL_MAP.md) · [当前系统缺陷深度分析](SYSTEM_DEFECTS_ANALYSIS.md) · [本科生宣讲 PPT](../Callis_三维语义建图与无人车导航_本科生宣讲.pptx) · [演讲者深度技术手册](../三维语义建图与无人车导航_演讲者深度技术手册.md)

## 1. 目标硬件与技术特点

- **平台**：280 mm 小型四旋翼（近空 4–20 m AGL，默认 7 m 穿街巡航）+ 地面协同无人车（Husky / 实体 UGV）
- **传感**：Livox MID-360（20°/30° 前倾安装）+ 前下视 30° 640×480 RGB + 机载 IMU + 单点 GNSS
- **核心技术闭环**：
  1. **定位消漂移**：`callis_lio_mapping`（`FAST-LIO2` + 异步 GNSS 位姿图融合 + 子图回环检测；支持 `gnss_synthetic_noise:=true` 城市峡谷多路径与断星压测）
  2. **三维避障与统一估计器桥接**：`callis_uav_local_planning`（`SUPER` 局部轨迹规划 + SE(2) 航向对齐 PX4 桥接，支持 `px4_vision_fusion:=true` 向 `/mavros/odometry/out` & `/mavros/vision_pose/pose` 输出健康门控 LIO 位姿）
  3. **空地协同精细语义建图**：`ConvNeXt-CLIP FPN v3` / `U-Net v2` + `0.05/0.08 m` C++17 防渗色子图重拼 + UGV SegFormer-B0 协同补盲层（`ugv_coop_layer.py`）+ 全息分块 RViz 插件（`callis_rviz_plugins`）
  4. **无真值 UGV 跨视角定位与导航**：`callis_ugv_nav`（`ugv_map_localizer` Cross-View 4-DoF ICP 默认 `reg` 定位 + 失锁重锁 + `move_base` TEB 导航 + UAV 走廊探路）
  5. **VLM 主动补扫与交互**：`callis_semantic_sandbox` + `callis_vlm`（Qwen-VL Set-of-Mark）+ `callis_active_recon`（`127.0.0.1:8088`）+ SAM-Road 路线交互台（`127.0.0.1:8087`）

## 2. 专属模块与配置资产

- **仿真模型与外参**：
  - `catkin_ws/src/callis_sim/models/callis_low_alt/`（含 `lidar/mid360.csv`）
  - `catkin_ws/src/callis_sim/config/sensor_frames_low_alt.json`
  - `catkin_ws/src/callis_sim/launch/start_low_alt.launch`（`ugv_localization` 默认 `reg`，`ugv_continuous_correction` 默认 `false`）
- **专属 ROS 包**：
  - `callis_lio_mapping`、`callis_uav_local_planning`、`callis_ugv_nav`
  - `callis_semantic_sandbox`、`callis_vlm`、`callis_active_recon`
- **共享可视化扩展**：`callis_rviz_plugins`（`HoloPointCloudDisplay` 全息点云 RViz 插件）
- **Overlay 构建**：`FAST_LIO` 与 `SUPER` 隔离在 `catkin_ws/.fast_lio` 与 `catkin_ws/.super`，容器内通过 `bash shfiles/build_low_alt_overlays.sh` 构建。

## 3. 常用启动与交付命令

```bash
# 基础 7 m SITL（容器：callis-low-alt-sitl）
bash start.sh profile:=low_alt

# 全城 7 m 实时三维语义建图 + SUPER 避障 + Husky 无真值配准（reg）空地协同导航
bash start.sh profile:=low_alt gui:=true live_semantic_mapping:=true gnss_fusion:=true \
  planner:=super spawn_ugv:=true ugv_nav:=true ugv_localization:=reg ugv_goal:=42,44

# 带城市峡谷 GNSS 噪声压测与 PX4 External Vision 融合开关的启动示例
bash start.sh profile:=low_alt gui:=true live_semantic_mapping:=true gnss_fusion:=true \
  gnss_synthetic_noise:=true planner:=super px4_vision_fusion:=true \
  spawn_ugv:=true ugv_nav:=true ugv_localization:=reg ugv_goal:=42,44

# 导出大创比赛纯净交付/展示包（强制审计并剔除采购/涉密文档及 high-alt 专属包；--strict-clean 强制要求工作树干净）
python3 scripts/export_deliverable.py --profile low_alt --output deliverables/ --strict-clean
```

## 4. 实验产物目录约定与诚实度规范

- 仿真记录：`artifacts/sitl/low_alt/<feature>_<scene>_<YYYYMMDD>/`
- 渲染出图：`visualization/rendered/low_alt/<run_id>/`
- 汇总台账：`artifacts/INDEX.md`（由 `python3 scripts/summarize_experiments.py` 自动生成，显式标注 `arrived`、`ugv_localization`、`loc_xy_rmse`、`reg_reject_ratio` 与 `git_dirty`）
- **评估红线**：禁止在汇报中混用 `ugv_localization:=gt`（`continuous_correction:=true` 仅限调试）的导航指标替代真实 `reg` 定位表现；所有正式实验须使用干净 commit 并记录完整成功/失败统计。
