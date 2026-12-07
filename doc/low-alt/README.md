# CALLIS `low-alt`：7 m 近空精细三维语义建图与低空空地协同（大创比赛）

> **Profile 标识**：`low_alt`  
> **参考资料**：[本科生宣讲 PPT](../Callis_三维语义建图与无人车导航_本科生宣讲.pptx) · [演讲者深度技术手册](../三维语义建图与无人车导航_演讲者深度技术手册.md)

## 1. 目标硬件与技术特点

- **平台**：280 mm 小型四旋翼（近空 4–20 m AGL，默认 7 m 穿街巡航）+ 地面协同无人车（Husky / 实体 UGV）
- **传感**：Livox MID-360（20°/30° 前倾安装）+ 前下视 30° 640×480 RGB + 机载 IMU + 单点 GNSS
- **核心技术闭环**：
  1. **定位消漂移**：`callis_lio_mapping`（`FAST-LIO2` + 异步 GNSS 位姿图融合）
  2. **三维避障**：`callis_uav_local_planning`（`SUPER` 局部轨迹规划与 PX4 桥接）
  3. **精细语义建图**：`Semantic U-Net v2` + `0.08 m` 防渗色体素融合 + 关键帧局部子图无锁重拼
  4. **VLM 主动补扫与交互**：`callis_semantic_sandbox` + `callis_vlm`（Qwen-VL Set-of-Mark）+ `callis_active_recon`（含 `127.0.0.1:8088` Web 控制台）

## 2. 专属模块与配置资产

- **仿真模型与外参**：
  - `catkin_ws/src/callis_sim/models/callis_low_alt/`（含 `lidar/mid360.csv`）
  - `catkin_ws/src/callis_sim/config/sensor_frames_low_alt.json`
  - `catkin_ws/src/callis_sim/launch/start_low_alt.launch`
- **专属 ROS 包**：
  - `callis_lio_mapping`、`callis_uav_local_planning`、`callis_ugv_nav`
  - `callis_semantic_sandbox`、`callis_vlm`、`callis_active_recon`
- **Overlay 构建**：`FAST_LIO` 与 `SUPER` 隔离在 `catkin_ws/.fast_lio` 与 `catkin_ws/.super`，容器内通过 `bash shfiles/build_low_alt_overlays.sh` 构建。

## 3. 常用启动与交付命令

```bash
# 基础 7 m SITL（容器：callis-low-alt-sitl）
bash start.sh profile:=low_alt

# 全城 7 m 实时三维语义建图 + SUPER 避障 + VLM 主动侦察 + Husky 空地协同导航
bash start.sh profile:=low_alt gui:=true live_semantic_mapping:=true gnss_fusion:=true \
  planner:=super survey_route:=catkin_ws/src/callis_uav_survey/config/callis_7m_small_city_sam_road.json \
  active_recon:=vlm recon_budget_s:=300 standby_after_recon:=true \
  spawn_ugv:=true ugv_nav:=true ugv_goal:=42,44

# 导出大创比赛纯净交付/展示包（强制审计并剔除采购/涉密文档及 high-alt 专属包）
python3 scripts/export_deliverable.py --profile low_alt --output deliverables/
```

## 4. 实验产物目录约定

- 仿真记录：`artifacts/sitl/low_alt/<feature>_<scene>_<YYYYMMDD>/`
- 渲染出图：`visualization/rendered/low_alt/<run_id>/`
- 汇总台账：`artifacts/INDEX.md`（由 `python3 scripts/summarize_experiments.py` 自动生成）
