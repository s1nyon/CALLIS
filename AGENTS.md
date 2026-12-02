# Callis 仓库工作指引

在 Callis 中开始任何任务时，先阅读本文件，再进行分析、修改或运行。涉及模块职责、版本边界、数据流或验收目标时，再查阅 [Callis V1/V2 技术路线图](CALLIS_V1_V2_TECHNMICAL_ROADMAP.MD) 对应章节（含最新选型修订说明）。各模块的 README 记录本地入口和所需输入。

## 当前阶段重点与已调整约定（2026-11-30 v2.0 重大修订）

- **当前主线（全面转向硬件对齐 100 m 高空测绘主线）**：对照采购文件 [doc/source.pdf](doc/source.pdf) 与项目硬件方案，全面采用目标硬件规格（M400 级重型四旋翼、≥200 m/70° 多回波下视激光雷达、1024×1024@10 Hz 外同步下视 RGB 相机、≥200 Hz IMU、>1 Hz GNSS/RTK 定位+定向、妙算 3 16 GB/100 TOPS 机载处理器、黑砂 D200 机库、汉讯自组网）重构仿真与软件栈。按 [v2.0 技术路线图](CALLIS_V1_V2_TECHNMICAL_ROADMAP.MD) 分阶段推进：`Stage H0` 仿真底座重塑 → `Stage H1` GNSS/RTK 主导高空建图多方案对比 → `Stage H2` 高空语义分割与机载滑窗三维语义建图 → `Stage H3` 10 km 卫星航线与压缩回传 → `Stage H4` 无人车 500 m 失星里程计 → `Stage H5` 真机集成联调。
- **无人机端放弃近地算法与 `FAST-LIO` 主线**：原有 7 m 低空穿街方案、低空 `SUPER` 避障主线与无人机端 `FAST-LIO` 主干**停止作为主线迭代（归档保留，不删除历史可复现资产）**。依据采购 3.3.2.6/3.3.2.7，无人机建图在 GNSS 良好条件（>12 颗星）下验收，因此 UAV 端**直接以 GNSS/RTK + IMU 为核心基准**；**具体建图与语义算法暂不提前锁死**，保留多候选方案（如 RTK+IMU 直接地理参考/POS、POS+局部滑窗配准、轻量化因子图、多分割主干）在统一真值评测下并行试错择优。
- **计算位置与车端定位回归采购原文**：机载端（妙算 3，16 GB RAM）须实时构建三维语义地图（≥10 Hz 增量输出）并分块压缩回传车端拼接；无人车端 500 m 连续失星里程计（全程最大水平误差 `<0.5 m`）单列为独立核心专项，车端近地场景可独立评估多源 LIO/LIVO/轮速/空地配准方案。
- **V2 主动建图与沙盒**：`callis_semantic_sandbox`、`callis_vlm`、`callis_active_recon` 保持冻结可用，待 V1 高空建图主线产出稳定后按新体素尺度平滑对接。

## 模块索引

以下目录位于 `catkin_ws/src/`。历史近地原型依赖隔离编译在 `catkin_ws/.fast_lio` 与 `catkin_ws/.super`（仅历史归档复现使用）。

| 路线图 | 目录 | 当前职责与状态 |
| --- | --- | --- |
| P0 | [callis_sim](catkin_ws/src/callis_sim/README.md) | **Stage H0 重点改造**：新增 M400 级无人机模型、3.3.3.2 对齐传感器（≥250 m 70° 雷达 / 1024×1024@10 Hz 外同步相机 / 200 Hz IMU / RTK+定向 GNSS）与公里级高空走廊场景；旧 7 m MID-360 配置归档保留。 |
| V1-01 | [callis_satellite_roads](catkin_ws/src/callis_satellite_roads/README.md) | 卫星影像路网提取（`SAM-Road`）；后续升级至 10×10 km `<2 min` 推理与多地貌（沙漠/戈壁/丛林/乡村）样本微调。 |
| V1-02 | [callis_uav_survey](catkin_ws/src/callis_uav_survey/README.md) | 基于 `RoadGraph` 的路网覆盖航线规划与飞行采集；后续升级为 ≥100 m 仿地高程、≥10 m/s、10 km 级 WGS84/UTM 与 PSDK/KMZ 航线输出。 |
| V1-04 *(新设)* | [callis_aerial_georef](catkin_ws/src/callis_aerial_georef/README.md) | **UAV 端高空定位与几何映射主线（Stage H1 已完成）**：替代 `callis_lio_mapping`，以 GNSS/RTK + IMU 为核心，已完成 Scheme A（15 维紧耦合 ESKF）、Scheme B（POS+局部体素平面精修）、Scheme C（6-DoF 固定滞后因子图）4 工况对比评测，推荐 **Scheme A + Scheme B**。 |
| V1-05 | [callis_road_segmentation](catkin_ws/src/callis_road_segmentation/README.md) | 机载实时道路多类语义分割；后续转向 100 m 高空多地貌数据集（≥5 万标注）与妙算 3 TensorRT（≥10 Hz）多主干选优（旧 7 m `U-Net v2` 归档保留）。 |
| V1-06 | [callis_semantic_fusion_3d](catkin_ws/src/callis_semantic_fusion_3d/README.md) | 机载在线三维语义融合；后续解除低空硬编码限制，演进为 100 m 高空滑窗 / C++ 实时增量融合（≥10 Hz、适配 16 GB RAM）。 |
| V1-07~09 *(待建)* | `callis_map_transport` / `callis_ugv_map_server` / `callis_ugv_odometry` | 依次承担空地增量分块压缩回传（UHX 自组网 QoS）、车端全局拼接与可通行图、无人车 500 m 失星里程计（`<0.5 m`）。 |
| V2 *(冻结可用)* | [callis_semantic_sandbox](catkin_ws/src/callis_semantic_sandbox/README.md) / [callis_vlm](catkin_ws/src/callis_vlm/README.md) / [callis_active_recon](catkin_ws/src/callis_active_recon/README.md) | 三维语义沙盒引擎、Qwen LLM/VLM 客户端、主动侦察调度与 Web 控制台（待 V1 高空图稳定后适配尺度）。 |
| 历史归档 | [callis_lio_mapping](catkin_ws/src/callis_lio_mapping/README.md) / [callis_uav_local_planning](catkin_ws/src/callis_uav_local_planning/README.md) / [callis_rgb_keyframes](catkin_ws/src/callis_rgb_keyframes/README.md) / [callis_ground_projection_2d](catkin_ws/src/callis_ground_projection_2d/README.md) | v1.1 7 m 低空原型资产（`FAST-LIO + 单点 GNSS`、近地 `SUPER` 避障、低空关键帧与二维拼图），保留归档与对照，不再作为 UAV 高空主线迭代。 |

## 代码与数据

- 用户启动入口在 `shfiles/`，容器配置在 `docker/`，场景资源在 `maps/`，第三方源码在 `third_party/`（含 `PX4-Autopilot-v1.14.4`、`FAST_LIO`、`livox_ros_driver`、`sam_road`、`SUPER`）。复用模块入口时同步检查 `package.xml`、`CMakeLists.txt`、launch、容器内 `/workspace` 路径和复现命令。
- 严格保持模块化代码结构，单一职责拆分文件，避免将多套逻辑塞进巨型单文件。可复用源码归相应模块；新实验数据、录包、导出和报告放在 `artifacts/sitl/<run>/`。运行时模型资产放在 `artifacts/models/`，从模块配置指定路径及 SHA-256。默认 MID-360 回放输入随 `callis_lio_mapping/bags/` 管理。
- 改传感器安装时同步核对仿真模型、TF、标定、点云、IMU 与 GNSS 天线杆臂的坐标系。分割和投影应保留图像时间戳、光学坐标系与标定来源，明确类别映射、无覆盖点及所用位姿来源（RTK/IMU 直接地理参考、局部配准优化、历史 FAST-LIO 或 Gazebo 真值）。二维拼图和三维语义地图分别验收。
- 默认保留可复现实验所需的原始数据、标注、权重和记录。清理前检查运行依赖及实验复现入口。新一轮回放和导出写到新目录。

## 本地 `dsh` 协作调用规范

需要并行编写独立算法模块或单个自包含节点时，可调用本机 `@deepseek-ai/dsh`（`headless` profile，模型配置位于 `~/.dsh/profiles/headless/cordis.patch.yml`，默认 `reasoning: medium`）：

```bash
export PATH="$HOME/.nvm/versions/node/v24.16.0/bin:$PATH"
"$HOME/.npm/_npx/1e7f6d9597241db0/node_modules/.bin/dsh" --profile headless "<精炼任务指令>"
```

- **参数语法**：提示词作为位置参数直接传入，**不要加 `-p` 标志**。
- **职责拆分与省额度约定**：
  - 主 Agent 负责架构设计、精确接口契约、轻脚手架（`package.xml` / `CMakeLists.txt` / launch / YAML / `start.sh`）、代码审查、构建与实飞验证；只把自包含的纯算法文件或独立节点拆成小任务交给 `dsh`。
  - 单次 `dsh` 任务限定 **1 个（最多 2 个强相关）文件**，在指令中直接给出目标路径、函数/类签名、消息字段与数学约定，明确要求**不要全仓搜索或读取无关文件**，避免上下文膨胀。
  - **不要指定严格行数上限**（否则 `dsh` 会额外消耗大量推理额度反复凑行数）。
  - 后台并发调用时若观察到目标文件已落盘且 `dsh` 进入冗长自检循环，应及时终止后台任务以节省额度；随后由主 Agent 规范文件权限（可执行脚本 `755`、库与测试 `644`），并自行完成审查与单元测试验收。

## 回归入口

| 场景 | 仓库根目录命令 |
| --- | --- |
| 普通 SITL | `bash shfiles/start.sh` |
| 实时三维语义建图（GNSS 消漂移 + 全城航线） | `bash shfiles/start.sh live_semantic_mapping:=true gnss_fusion:=true survey_route:=catkin_ws/src/callis_uav_survey/config/callis_7m_small_city_sam_road.json`，说明见[演示文档](doc/callis-live-semantic-mapping-demo.md)。 |
| SUPER 局部避障 + 实时建图 | `bash shfiles/start.sh live_semantic_mapping:=true gnss_fusion:=true planner:=super survey_route:=catkin_ws/src/callis_uav_survey/config/callis_7m_small_city_sam_road.json` |
| 全城建图 + VLM 主动侦察 + Web 控制台 | `bash shfiles/start.sh gui:=true live_semantic_mapping:=true gnss_fusion:=true planner:=super survey_route:=catkin_ws/src/callis_uav_survey/config/callis_7m_small_city_sam_road.json active_recon:=vlm recon_budget_s:=300 standby_after_recon:=true` |
| 旧版实时道路分割 | `bash shfiles/start.sh live_road:=true`，环境说明见[演示文档](doc/callis-live-road-demo.md)。 |
| FAST-LIO 示例回放 | 在 Callis ROS 容器内运行 `bash shfiles/check_fast_lio_bag.sh`，也可显式传入 bag。 |
| 核心 Python 单测 | 分别运行 `callis_satellite_roads/scripts/test_satellite_roads.py`、`callis_uav_survey/scripts/test_*.py`、`callis_lio_mapping/scripts/test_gnss_fusion.py`、`callis_uav_local_planning/scripts/test_super_local_planning.py`、`callis_semantic_fusion_3d/scripts/test_*.py`、`callis_semantic_sandbox/scripts/test_semantic_sandbox.py`、`callis_vlm/scripts/test_callis_vlm.py`、`callis_active_recon/scripts/test_*.py`。 |

改动后按影响范围复核构建、launch、脚本或录包回归。交付时注明实际跑通的入口和因环境条件未验证的部分。

## 地图可视化与实验交付规范

Callis 的核心成果是三维语义地图生成、传输及其在空地协同系统中的应用。涉及三维几何建图、三维语义地图生成、地图融合、地图通信与传输、地图压缩、地图拼接、地图质量评估、道路拓扑生成、空地协同定位或基于地图的自主导航时，在实际地图数据可用的条件下，必须通过根目录 `visualization/` 提供高质量地图展示。

实验交付按实际任务提供三维几何地图、三维语义地图、真实运动轨迹、高质量三维斜俯视展示、必要的全局俯视展示、修改前后的同视角对比，以及可视化配置和真实数据来源。说明地图缺失、定位漂移和语义误分类。最终报告直接提供关键地图图片。地图展示必须来自真实实验结果，不得以可视化后处理掩盖算法缺陷。

优先复用根目录 `visualization/`，不得在各算法模块重复实现地图可视化。同一数据集或同类实验尽可能保持颜色规范、相机视角、显示尺度和地图渲染参数一致。只有与地图结果有关的任务才要求重新生成地图展示；纯代码、文档、启动脚本维护和基础设施调整不强制重新生成。如果实际地图数据或图形环境不可用，交付时明确说明原因。不得删除或覆盖可复现实验所需的原始数据和产物。
