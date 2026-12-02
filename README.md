# Callis

**面向无人车导航的无人机临空三维语义建图系统**

> **2026-11-30 v2.0 架构转向**：项目已全面切换至**对齐采购文件 [doc/source.pdf](doc/source.pdf) 与目标实装硬件的 ≥100 m 高空测绘主线**（M400 级平台、≥200 m 多回波 70° 雷达、1024×1024@10 Hz 外同步下视 RGB、≥200 Hz IMU、RTK+定向 GNSS、妙算 3 机载实时建图、黑砂 D200 机库、汉讯自组网及无人车 500 m 失星里程计）。**原 7 m 低空穿街原型（含 UAV 端 `FAST-LIO` 与低空 `SUPER` 避障）已归档冻结，UAV 端改为 GNSS/RTK + IMU 主导的多方案开放探索**。完整规划见 [v2.0 技术路线图](CALLIS_V1_V2_TECHNMICAL_ROADMAP.MD) 与 [仓库工作指引](AGENTS.md)。

[快速开始](#快速开始) · [数据流与进度](#数据流与当前进度) · [模块导航](#模块导航) · [技术路线图 (v2.0)](CALLIS_V1_V2_TECHNMICAL_ROADMAP.MD) · [仓库工作指引](AGENTS.md)

## 快速开始

从仓库根目录运行。仿真使用 ROS Noetic、Gazebo Classic 和 PX4 v1.14.4。首次准备 PX4 与容器环境时，参见[开发与环境说明](doc/callis-super-development-plan.md)和[实时三维语义建图演示指南](doc/callis-live-semantic-mapping-demo.md)。

**全城高精度三维语义建图与 VLM 主动侦察（推荐入口）**

```bash
# 方式 1：全城基线巡航 + SUPER 三维避障 + 异步 LIO+GNSS + 0.08 m 三维语义建图
bash shfiles/start.sh live_semantic_mapping:=true gnss_fusion:=true planner:=super \
  survey_route:=catkin_ws/src/callis_uav_survey/config/callis_7m_small_city_sam_road.json

# 方式 2：完整闭环（含 300 s Qwen VLM 主动补扫、三维语义沙盒与 http://127.0.0.1:8088 Web 控制台）
bash shfiles/start.sh gui:=true live_semantic_mapping:=true gnss_fusion:=true planner:=super \
  survey_route:=catkin_ws/src/callis_uav_survey/config/callis_7m_small_city_sam_road.json \
  active_recon:=vlm recon_budget_s:=300 standby_after_recon:=true
```

**历史兼容入口**

```bash
# 基础仿真
bash shfiles/start.sh

# 旧版下视二分类道路分割演示（U-Net v0）
bash shfiles/start.sh live_road:=true
```

## 数据流与当前进度

### v2.0 高空硬件对齐主线（当前推进）

```mermaid
flowchart TB
    sat["10x10km 卫星影像"] --> sam["SAM-Road 路网提取与提速 (V1-01)"]
    sam --> route["10km 仿地建图航线 (>=100m AGL, >=10m/s, V1-02)"]
    route --> flight["M400 级平台 / PX4 仿真 / 精准降落 (V1-03)"]
    flight --> sensors["3.3.3.2 同步传感 (250m LiDAR + 1024@10Hz RGB + 200Hz IMU + RTK/定向)"]
    sensors --> georef["GNSS/RTK + IMU 高空定位与映射 (不用 FAST-LIO，多方案对比, V1-04)"]
    sensors --> seg["机载实时多类道路分割 (妙算 3 TensorRT >=10Hz, V1-05)"]
    georef --> fusion["机载滑窗三维语义建图 (C++ >=10Hz, 16GB 约束, V1-06)"]
    seg --> fusion
    fusion --> tx["增量分块压缩与 UHX 自组网 QoS 回传 (V1-07)"]
    tx --> ugvmap["车端全局语义地图拼接与可通行产品 (V1-08)"]
    ugvmap --> ugvnav["甲方无人车全局规划与导航"]
    ugvodo["车端 500m 失星里程计 (<0.5m, 独立专项, V1-09)"] --> ugvnav
    ugvmap -.可选空地配准.-> ugvodo
```

- **当前第一步（Stage H0）**：在 `callis_sim` 中重构 M400 级飞机模型与贴近采购 3.3.3.2 的高空同步传感套装，建立公里级走廊仿真与 4.2 节分段 RMSE 真值评测链路，随后开展 GNSS/RTK 主导建图与高空语义分割的多算法并行实验。
- **历史 v1.1 低空原型（已验证并冻结归档）**：原有 `7 m AGL` + `MID-360` + `SUPER` + 异步 `FAST-LIO+GNSS` + `Semantic U-Net v2` + `0.08 m` 重拼 + V2 Qwen 主动补扫闭环保留在仓库中（上述“快速开始”命令仍可用于复现历史基线），不再作为新主线迭代。

## 模块导航

ROS 模块位于 `catkin_ws/src/`，历史低空原型叠加工作空间保留在 `catkin_ws/.fast_lio` 与 `catkin_ws/.super`。

| 路线图 (v2.0) | 模块 | 当前职责与状态 |
| --- | --- | --- |
| P0 | [`callis_sim`](catkin_ws/src/callis_sim/README.md) | **Stage H0 改造重点**：M400 级无人机模型、3.3.3.2 对齐传感器（≥250 m 雷达 / 1024×1024@10 Hz 外同步相机 / 200 Hz IMU / RTK+定向 GNSS）与高空走廊仿真 |
| V1-01 | [`callis_satellite_roads`](catkin_ws/src/callis_satellite_roads/README.md) | 卫星影像 `SAM-Road` 路网提取（向 10×10 km `<2 min` 与多地貌微调演进） |
| V1-02 | [`callis_uav_survey`](catkin_ws/src/callis_uav_survey/README.md) | 多路口路网覆盖航线规划与采集（向 ≥100 m 仿地、≥10 m/s、10 km 级地理坐标航线演进） |
| V1-04 *(待建)* | `callis_aerial_georef` | **UAV 端高空定位与几何建图主线**：GNSS/RTK + IMU 主导，多候选算法开放对比（不用 `FAST-LIO`） |
| V1-05 | [`callis_road_segmentation`](catkin_ws/src/callis_road_segmentation/README.md) | 机载实时道路语义分割（转向 100 m 高空多地貌数据集与妙算 3 TensorRT 多主干选优） |
| V1-06 | [`callis_semantic_fusion_3d`](catkin_ws/src/callis_semantic_fusion_3d/README.md) | 机载在线三维语义融合（向 100 m 高空滑窗 / C++ ≥10 Hz 演进，适配 16 GB 内存） |
| V1-07~09 *(待建)* | `callis_map_transport` / `callis_ugv_map_server` / `callis_ugv_odometry` | 空地分块压缩 QoS 回传、车端全局拼接与可通行图、无人车 500 m 失星里程计（`<0.5 m`） |
| V2 *(冻结可用)* | [`callis_semantic_sandbox`](catkin_ws/src/callis_semantic_sandbox/README.md) / [`callis_vlm`](catkin_ws/src/callis_vlm/README.md) / [`callis_active_recon`](catkin_ws/src/callis_active_recon/README.md) | 三维语义沙盒、Qwen LLM/VLM 客户端、主动侦察调度与 Web 控制台 |
| 历史归档 | [`callis_lio_mapping`](catkin_ws/src/callis_lio_mapping/README.md) / [`callis_uav_local_planning`](catkin_ws/src/callis_uav_local_planning/README.md) / [`callis_rgb_keyframes`](catkin_ws/src/callis_rgb_keyframes/README.md) / [`callis_ground_projection_2d`](catkin_ws/src/callis_ground_projection_2d/README.md) | v1.1 7 m 低空原型资产（`FAST-LIO + GNSS`、近地 `SUPER` 避障、低空关键帧与二维拼图），归档保留不作新主线 |

根目录 [`visualization/`](visualization/README.md) 统一维护高质量三维语义/几何地图渲染、修改前后同视角对比、卫星路网规划预览与 RViz 配置。入口脚本在 [`shfiles/`](shfiles/)，容器配置在 [`docker/`](docker/)，第三方源码在 [`third_party/`](third_party/)，实验产物与模型权重分别存放在 `artifacts/sitl/` 与 `artifacts/models/`。
