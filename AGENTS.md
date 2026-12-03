# Callis 仓库工作指引（双线并行 Monorepo 规范）

在 Callis 中开始任何任务时，先阅读本文件，再进行分析、修改或运行。涉及高空真实项目指标与选型时查阅 [CALLIS_V1_V2_TECHNMICAL_ROADMAP.MD](CALLIS_V1_V2_TECHNMICAL_ROADMAP.MD) 与 [doc/high-alt/README.md](doc/high-alt/README.md)；涉及大创低空协同项目时查阅 [doc/low-alt/README.md](doc/low-alt/README.md)；涉及仓库协作、归档与交付规范时查阅 [doc/shared/WORKSPACE_AND_DELIVERY_GUIDE.md](doc/shared/WORKSPACE_AND_DELIVERY_GUIDE.md)。

## 1. 双线并行架构原则（唯一主干 `main` + Profile 隔离）

- **唯一研发主干**：本仓库不再长期维护分叉的 `high-alt` / `low-alt` Git 分支，所有开发均在 `main`（或短期特性分支 `feat/high-alt-*`、`feat/low-alt-*`、`feat/shared-*`，合入即删）上推进。
- **两条并列主线**：
  1. **`high-alt`（真实项目，对齐 [doc/source.pdf](doc/source.pdf)）**：M400 级重型四旋翼、≥250 m/70° 多回波下视雷达、1024×1024@10 Hz 外同步 RGB、≥200 Hz IMU、>1 Hz 双天线 RTK、妙算 3（16 GB）、黑砂 D200 机库、汉讯自组网。无人机端以 **GNSS/RTK + IMU（`callis_aerial_georef`）** 为核心基准（不用 `FAST-LIO`），推进 `Stage H0 → H5`（含车端 500 m 失星里程计）。
  2. **`low-alt`（大创比赛，低空空地协同）**：280 mm 小型四旋翼、Livox MID-360、前下视 30° 640×480 RGB、单点 GNSS 及低空空地协同。以 `FAST-LIO2 + 异步 GNSS`、`SUPER` 三维局部避障、`0.08 m` 关键帧子图语义融合、`callis_semantic_sandbox` / `callis_vlm` / `callis_active_recon` 为核心主线持续迭代。
- **跨线隔离约束**：
  - 修改 `[shared]` 共享模块时，**必须通过参数/Profile 区分行为，不得硬编码单一航高或传感器假设，不得破坏另一条线的默认参数与单测**。
  - 修改 `[high-alt]` 专属模块时，不得引入对 `[low-alt]` 包的依赖；反之亦然。
  - **交付防泄露红线**：`high-alt` 真实项目交付包严禁混入大创专属模块（`callis_vlm`、`callis_active_recon`、`callis_semantic_sandbox`、`callis_lio_mapping`、`callis_uav_local_planning`、`callis_ground_projection_2d` 及宣讲 PPT）；`low-alt` 大创交付包严禁混入 `doc/source.pdf`、`方案设备清单及价格对照.docx` 及 `high-alt` 专属模块。交付必须通过 `scripts/export_deliverable.py` 执行清单审计。

## 2. 模块归属索引

以下 ROS 包位于 `catkin_ws/src/`。低空近地原型依赖（`FAST_LIO`、`SUPER`）隔离编译在 `catkin_ws/.fast_lio` 与 `catkin_ws/.super`（通过 `shfiles/build_low_alt_overlays.sh` 构建）。

| 归属层 | 目录 | 职责与 Profile 约定 |
| --- | --- | --- |
| **`[shared]`** | [callis_sim](catkin_ws/src/callis_sim/README.md) | 仿真底座：公共世界、通用节点；硬件按 Profile 隔离为 `models/callis_m400` + `config/sensor_frames_high_alt.json` + `launch/start_high_alt.launch` 与 `models/callis_low_alt` + `config/sensor_frames_low_alt.json` + `launch/start_low_alt.launch`，由 `render_callis_sdf.py --profile {high_alt,low_alt}` 统一渲染。 |
| **`[shared]`** | [callis_satellite_roads](catkin_ws/src/callis_satellite_roads/README.md) | 卫星影像路网提取（`SAM-Road`），两条线共用路网提取框架与 `RoadGraph` 接口。 |
| **`[shared]`** | [callis_uav_survey](catkin_ws/src/callis_uav_survey/README.md) | 路网覆盖航线规划与飞行脚本；高空（100 m 走廊/峡谷/仿地）与低空（7 m 穿街）航线配置文件通过命名前缀 `callis_m400_*` / `callis_7m_*` 隔离。 |
| **`[shared]`** | [callis_road_segmentation](catkin_ws/src/callis_road_segmentation/README.md) | 道路多类/开放词汇语义分割（高空 `ConvNeXt-CLIP FPN` / 多地貌 TensorRT；低空 `U-Net v2`）。 |
| **`[shared]`** | [callis_semantic_fusion_3d](catkin_ws/src/callis_semantic_fusion_3d/README.md) | 在线三维语义融合（高空 C++17 滑窗引擎；低空 `0.08 m` 关键帧子图重拼与防渗色投票）。 |
| **`[shared]`** | `livox_laser_simulation` / `visualization/` / `docker/` | 雷达仿真插件、统一 VTK/RViz 地图可视化引擎、容器镜像配置。 |
| **`[high-alt]`** | [callis_aerial_georef](catkin_ws/src/callis_aerial_georef/README.md) | 高空定位与地理参考（RTK+IMU 15 维 ESKF、门控局部平面精修、固定滞后因子图）。 |
| **`[high-alt]`** | `callis_map_transport` / `callis_ugv_map_server` / `callis_ugv_odometry` *(待建)* | 高空空地分块压缩回传（UHX QoS）、车端全局拼接、无人车 500 m 连续失星里程计（`<0.5 m`）。 |
| **`[low-alt]`** | [callis_lio_mapping](catkin_ws/src/callis_lio_mapping/README.md) | 低空 `FAST-LIO2` + 异步 GNSS 位姿图融合消漂移。 |
| **`[low-alt]`** | [callis_uav_local_planning](catkin_ws/src/callis_uav_local_planning/README.md) | 低空 `SUPER` 三维局部避障与 PX4 桥接。 |
| **`[low-alt]`** | [callis_semantic_sandbox](catkin_ws/src/callis_semantic_sandbox/README.md) / [callis_vlm](catkin_ws/src/callis_vlm/README.md) / [callis_active_recon](catkin_ws/src/callis_active_recon/README.md) | 三维语义沙盒、Qwen LLM/VLM 客户端、主动补扫调度与 Web 控制台（及后续大创低空协同扩展）。 |
| **`[low-alt]`** | [callis_ground_projection_2d](catkin_ws/src/callis_ground_projection_2d/README.md) | 低空二维地面投影拼图。 |

## 3. 代码、仿真产物与数据归档规范

- **模块化原则**：严格保持单一职责拆分文件，避免巨型单文件。可复用源码归相应 ROS 包；跨包运维/归档/交付脚本放在根目录 `scripts/`，声明式交付清单放在 `config/deliverables/`。
- **传感器与坐标一致性**：改传感器安装时同步核对对应 Profile 的 `sensor_frames_<profile>.json`、SDF 模板、TF、点云、IMU 与 GNSS 天线杆臂坐标系；保留图像时间戳、光学坐标系、类别映射、无覆盖点与位姿来源。
- **仿真产物分域归档**（历史 `artifacts/sitl/` 与 `visualization/rendered/` 已有目录保持原位不破坏旧链接）：
  - 新高空实验写入 `artifacts/sitl/high_alt/<stage>_<scene>_<YYYYMMDD>/`，渲染图写入 `visualization/rendered/high_alt/<run_id>/`。
  - 新低空实验写入 `artifacts/sitl/low_alt/<feature>_<scene>_<YYYYMMDD>/`，渲染图写入 `visualization/rendered/low_alt/<run_id>/`。
  - 每个新实验目录须包含标准 `run_manifest.json`（记录 `profile`、`git_commit`、`world`、`route`、`sensor_profile`、`metrics`、`renders`、`report`）与 `REPORT.md`。运行 `python3 scripts/summarize_experiments.py` 更新全局台账 `artifacts/INDEX.md`。
- **模型资产**：统一放在 `artifacts/models/`，从模块配置指定路径及 SHA-256。
- **数据保全**：默认保留可复现实验所需的原始数据、标注、权重和记录；新一轮回放和导出写到新目录，不得覆盖旧实验。

## 4. 本地 `dsh` 协作调用规范

需要并行编写独立算法模块或单个自包含节点时，可调用本机 `@deepseek-ai/dsh`（`headless` profile，配置位于 `~/.dsh/profiles/headless/cordis.patch.yml`，默认 `reasoning: medium`）：

```bash
export PATH="$HOME/.nvm/versions/node/v24.16.0/bin:$PATH"
"$HOME/.npm/_npx/1e7f6d9597241db0/node_modules/.bin/dsh" --profile headless "<精炼任务指令>"
```

- 提示词作为位置参数直接传入，**不要加 `-p` 标志**。
- 单次任务限定 **1 个（最多 2 个强相关）文件**，直接给出目标路径、接口签名、数学约定与 Profile 归属，要求不要全仓搜索，且**不要指定严格行数上限**。
- 目标文件落盘后若 `dsh` 进入冗长自检循环应及时终止，由主 Agent 规范权限（脚本 `755`、库/测试 `644`）并自行验收。

## 5. 双线回归与交付入口

| 场景 | Profile | 仓库根目录命令 |
| --- | --- | --- |
| 高空 4.2 km 走廊仿真 | `high_alt` | `bash start.sh profile:=high_alt mission:=corridor` |
| 高空西部峡谷实时开放词汇建图 | `high_alt` | `bash start.sh profile:=high_alt mission:=western_valley_live` |
| 高空小城 105 m 实时建图 | `high_alt` | `bash start.sh profile:=high_alt mission:=small_city_live` |
| 低空基础 SITL | `low_alt` | `bash start.sh profile:=low_alt` |
| 低空全城建图 + SUPER 避障 + VLM 主动侦察 | `low_alt` | `bash start.sh profile:=low_alt gui:=true live_semantic_mapping:=true gnss_fusion:=true planner:=super survey_route:=catkin_ws/src/callis_uav_survey/config/callis_7m_small_city_sam_road.json active_recon:=vlm recon_budget_s:=300 standby_after_recon:=true` |
| 进入指定容器 | 双线 | `bash shfiles/enter.sh high_alt` 或 `bash shfiles/enter.sh low_alt` |
| 停止容器 | 双线 | `bash stop.sh`（或 `bash shfiles/stop.sh high_alt|low_alt`） |
| 刷新实验汇总台账 | 双线 | `python3 scripts/summarize_experiments.py` |
| 交付包防泄露审计与打包 | 双线 | `python3 scripts/export_deliverable.py --profile high_alt\|low_alt [--dry-run]` |

改动后按影响范围复核构建、launch、脚本或单测回归；交付时注明实际跑通的入口和因环境条件未验证的部分。

## 6. 地图可视化与实验交付规范

涉及三维几何建图、三维语义地图生成、地图融合/传输/压缩/拼接、质量评估、道路拓扑或空地协同导航时，在实际地图数据可用条件下，必须通过根目录 `visualization/` 提供高质量地图展示（优先复用，不得在各算法模块重复实现）。

实验交付须来自真实实验结果（不得用后处理掩盖缺陷），包含三维斜俯视与必要全局俯视图、修改前后同视角对比、可视化配置与数据来源，并如实说明缺失、漂移与误分类。纯代码/文档/基础设施调整不强制重新生成地图展示。
