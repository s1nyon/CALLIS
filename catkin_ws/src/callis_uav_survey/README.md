# 无人机航线与采集

`config/callis_city_rgb_survey.json` 定义小城全镇航线与路口对照航线。`collect_rgb_city_survey.py` 使用该配置和 MAVROS 执行航线，按命令录制新 bag 或只飞行。`collect_mapping_run.py` 提供建图回归用的短航线与记录能力。

`collect_mapping_run.py <new.bag> --straight-distance 18 --altitude 12` 可录制一段保持当前航向的直线建图航线；起点由仿真启动参数设置，路线长度为 1–100 m。

定位回环测试使用 `collect_mapping_run.py <new.bag> --long-route --altitude 12 --hover-seconds 20 --lio-warmup-seconds 4`。FAST-LIO 开始输出后，采集器在地面固定等待 4 秒，再启动录包和飞行准备。航线沿矩形飞行 20 m 后返回起点。轨迹误差从首段开始评估，另报告返回点的相对位移误差。

需要对照连续稳定窗口时，可另行使用 `--wait-lio-stable`。使用外部录包器时，改用 `--no-record` 取代 bag 路径。

在已启动 Callis 仿真并加载工作空间的 ROS 容器中执行 `rosrun callis_uav_survey collect_rgb_city_survey.py --help`。卫星道路图驱动的覆盖航线规划见下节；当前规划器直接解析 `callis_small_city.world` 的道路与静态障碍。

独立 JSON 航线可选提供 `waypoint_settle_seconds` 数组，长度应等于 `waypoints` 数量减一。每项表示到达对应航段终点后的悬停时长，范围 0–60 s；省略时沿用 2 s 默认值。该字段适用于需要在局部姿态下采集完整扫描周期的离线补扫实验，不改变既有路线配置行为。


## 覆盖感知走廊航线规划（7 m / 20° `upright_tilted`）

`scripts/plan_corridor_coverage_route.py` 在**不改动 MID-360 安装、TF 和 RGB 安装**的前提下，用真实传感器几何重新规划 `road_x_2` 走廊航线。它读取：

- `catkin_ws/src/callis_sim/config/sensor_frames.json`：`upright_tilted`（绕 +Y 前倾 20°）与 `forward_down_30`（下俯 30°）；
- `catkin_ws/src/callis_sim/models/callis/lidar/mid360.csv`：80 万行真实扫描方向，按 Gazebo 插件每 10 Hz 消费 4,000 行；
- `catkin_ws/src/callis_sim/worlds/callis_small_city.world`：`road_x_2` 的 8.4 m 宽度/中心线，以及静态模型位姿与碰撞几何；
- `artifacts/sitl/callis_7m_gap_rescan_20261126_200420/evaluation/reference_grid_0p25m.npz`：固定的 0.25 m 参考网格（6,596 格，缺口 `x=15..18 m` 408 格）。

### 盲区与重叠环带

7 m AGL 时，20° 前倾的 MID-360 在地面上的最小可见半径为 **15.50 m**（最大下视 24.57°），30 m 量程对应的最大地面半径约 **29.15 m**。`forward_down_30` 的 640×480、60° 水平视场在地面上的可见范围约 5.19–29.18 m；它与 LiDAR 环带的重叠是**前向约 63° 的扇区**，不是整环。该扇区随航线扫过道路两侧，因此规划必须同时考虑航向和横向偏置。

Gazebo MID-360 的最大量程已从 30 m 提升到 **50 m**，与 `third_party/FAST_LIO/config/marsim.yaml` 的 `det_range: 50.0` 对齐；规划器 `RANGE_MAX_M` 默认同步为 **50.0**，仍可用 `--range-max` 覆盖。7 m AGL 时 50 m 量程的理论最大地面半径约 **49.5 m**，但 RGB 相机 `<far>` 保持 **30.0 m**，所以 LiDAR/RGB 联合可见范围仍受相机裁剪限制。下方 v2 配置、对比表和 2026-11-26 实测包都是**旧 30 m 量程规格**的历史结果，未做改动；复现旧指标需显式传 `--range-max 30.0`，新的 50 m 预测应写入新输出目录。

### 新航线 `config/callis_7m_100m_coverage_v2.json`

- 8 个航点、闭环、起点/终点均为起飞点 `(0,0)`；
- 走廊两端各 **20 m lead-in/lead-out**（要求 16–22 m），使 15.50 m 盲盘落在目标走廊之外；
- 去程 `y=+1.2 m`、航向 0°，回程 `y=-1.2 m`、航向 180°；两条长航段的首尾航向一致，避免 v1 那种 90°→180° 的渐变；
- 水平长度 **221.8 m**；按 `collect_mapping_run.py` 的 `1.5×distance/speed` 航段时长与 2 s 航点悬停估算，路线执行 **686 s**，含 10 s 起飞悬停共 **696 s**；
- 全部航点/采样点位于 `road_x_2` 内，最大横向偏移 1.2 m，距路缘最小 3.0 m；与最近高杆件的最小横向净空 1.09 m，对可飞越物体的最小垂向净空 0.63 m，静态障碍校验 0 违规。

### 定量对比（同一射线模型、同一网格）

| 指标 | v1 旧版（仿真） | v1 旧版（2026-11-26 实测） | v2 新版（预测） |
|---|---:|---:|---:|
| 全廊道 LiDAR 地面覆盖 | 85.57% | 77.88% | **100.00%** |
| 全廊道 LiDAR+RGB 联合可见 | 70.36% | 74.03% | **100.00%** |
| 缺口 `x=15..18 m` LiDAR | 5.88% | 4.66% | **100.00%** |
| 缺口 `x=15..18 m` 联合可见 | 0.00% | 3.19% | **100.00%** |
| 去程/回程单向覆盖 | 68.57% / 16.96% | — | 100% / 100% |

v1 的缺口不是单一“量程不够”，而是**回程航向从 90° 渐变到 180°**：长航段前 15.5 m 仍处在近场盲盘内，等航向转到正后方时飞机已飞过该段。v2 把两条长航段的首尾航向都固定为 0°/180°，并用 20 m 双向 lead-in 把盲盘移到走廊外，因此单向覆盖也达到 100%。v2 的 100% 是理想视线预测；每个走廊格至少有 10 条回波、缺口格至少 28 条，不是单射线偶然命中。动态车辆、植被遮挡和 FAST-LIO 丢帧未建模。

### 运行与测试

```bash
# 生成 v2 配置并输出对比 JSON/PNG（MPLBACKEND=Agg）
MPLBACKEND=Agg python3 catkin_ws/src/callis_uav_survey/scripts/plan_corridor_coverage_route.py \
  --write-route \
  --output-dir artifacts/sitl/phase1_1c_coverage_plan_20261128

# 语法检查与单测
python3 -m py_compile catkin_ws/src/callis_uav_survey/scripts/plan_corridor_coverage_route.py \
  catkin_ws/src/callis_uav_survey/scripts/test_corridor_coverage_planner.py
python3 catkin_ws/src/callis_uav_survey/scripts/test_corridor_coverage_planner.py
```

输出目录包含 `coverage_metrics.json`（逐项指标、逐米剖面、输入 SHA-256）、`coverage_plan.json`（道路/障碍/净空/航线）、`predicted_coverage_masks.npz`，以及 `coverage_before_after.png`、`coverage_by_x.png`、`directional_coverage.png`、`route_preview.png`。脚本默认只规划不写配置，只有显式 `--write-route` 才更新 `config/callis_7m_100m_coverage_v2.json`。

## 多路口路网覆盖航线规划（V1-02，`network_planner`）

`src/callis_uav_survey/network_planner/` 将 `callis_satellite_roads` 提取的 `road_graph.json` 转化为闭合全城覆盖航线，拆分为四个单职责子模块：

- `graph_loader.py`：读取路网图、置信度过滤、RDP 抽稀与起飞点连通分量选择；
- `route_order.py`：基于中国邮递员问题（CPP：全源 Dijkstra + 奇度点最优匹配 + Hierholzer 欧拉闭环）生成全路网遍历顺序；
- `waypoint_sampler.py`：过弯前 2.5 m 航向对齐段采样与连续偏航解卷绕；
- `exporter.py`：导出兼容 `collect_mapping_run.py` 与 `callis_uav_local_planning/survey_waypoint_feeder.py` 的航线 JSON，并附带可选静态净空预检。

```bash
# 从 SAM-Road 路网生成 924 m 全城闭合航线
python3 catkin_ws/src/callis_uav_survey/scripts/plan_network_survey_route.py \
  --road-graph artifacts/sitl/small_city_sam_road_20261129/sam_road_gsd0p5/road_graph.json \
  --output catkin_ws/src/callis_uav_survey/config/callis_7m_small_city_sam_road.json \
  --check-world catkin_ws/src/callis_sim/worlds/callis_small_city.world

# 运行全部航线规划单测
python3 -m unittest discover -s catkin_ws/src/callis_uav_survey/scripts -p 'test_*.py' -v
```
