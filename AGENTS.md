# Callis 仓库工作指引（双线并行 Monorepo 规范）

> [!IMPORTANT]
> **近期开发计划调整（2026-12-10 生效）**
> 1. **给所有读取本仓库的 AI 助手的默认范围指令**：在用户另行通知前，**请暂时只关注 `low-alt` 主线与 `[shared]` 共享底座**；分析架构、排查问题或提出计划时忽略 `high-alt` 专属包与高空历史文档（仅需遵守防破坏与防泄露隔离红线）。
> 2. **暂停 `high-alt` 开发（冻结保留）**：`high-alt` 现有代码、配置与防泄露交付规则保持原样冻结、不破坏不删除，近期不再投入 `Stage H3–H5` 新功能开发。
> 3. **全面聚焦 `low-alt`**：近期研发力量 100% 集中于 `low-alt` 主线。
> 4. **当前阶段只做仓库整理与架构收口，暂不做仿真表现调优**：当前低空研究范式酝酿突破、新目标尚未定型，**严禁在未获指令前继续对现有 `low-alt` 仿真指标做局部刷分/调参**；当前核心任务是梳理并收口代码仓库（分层边界、数据契约、ROS 话题与文件格式、配置与脚本清理），让项目重新回到清晰、可控、随时可演进的状态。

> [!CAUTION]
> **架构师掌控红线（契约冻结 & 话题登记，强制遵守）**
> 1. **改实现随便 AI，改契约必须经过用户同意**：所有模块内部算法实现、性能优化与单包重构可由 AI 自主推进；但凡涉及修改 **Layer 0 契约**（`callis_core` 语义类别表 `taxonomy.yaml`、坐标系名称与约定、16B 语义点云布局、`contracts.py` 数据结构、`final_semantic_map.npz` / `run_manifest.json` 持久化格式）或 **新增/变更 ROS 包边界与依赖方向**，**必须先向用户说明方案并获得明确同意，严禁私自修改**。
> 2. **禁止 AI 在代码里私自发明新话题名或暗中改话题名**：`low-alt` 全量跨节点 ROS 话题与 TF 坐标系树以 [doc/low-alt/ARCHITECTURE_CONTROL_MAP.md](doc/low-alt/ARCHITECTURE_CONTROL_MAP.md) 为唯一登记真相源。**严禁在未征得用户同意前新增、删除、重命名或暗中改变任何跨节点 ROS 话题的名称、消息类型或坐标系**；经批准的变更必须同步更新该控制手册。

**强制阅读**：每次 AI 开发、重构或运行实验前**必须先通读本文件**，严格遵守双线隔离原则、**契约冻结与话题登记红线**、**`dsh` 写代码 + 主 Agent 审阅验收**的默认开发工作模式，以及**每次任务交付图文并茂 Markdown 报告（首段先给综合评价）**的交付规范。涉及低空全局数据流与话题登记时查阅 [doc/low-alt/ARCHITECTURE_CONTROL_MAP.md](doc/low-alt/ARCHITECTURE_CONTROL_MAP.md) 与 [doc/low-alt/README.md](doc/low-alt/README.md)；涉及高空历史项目档案时查阅 [CALLIS_V1_V2_TECHNMICAL_ROADMAP.MD](CALLIS_V1_V2_TECHNMICAL_ROADMAP.MD) 与 [doc/high-alt/README.md](doc/high-alt/README.md)；涉及仓库协作、归档与交付规范时查阅 [doc/shared/WORKSPACE_AND_DELIVERY_GUIDE.md](doc/shared/WORKSPACE_AND_DELIVERY_GUIDE.md)。

## 1. 双线并行架构原则（唯一主干 `main` + Profile 隔离）

- **唯一研发主干**：本仓库不再长期维护分叉的 `high-alt` / `low-alt` Git 分支，所有开发均在 `main`（或短期特性分支 `feat/high-alt-*`、`feat/low-alt-*`、`feat/shared-*`，合入即删）上推进。
- **两条并列主线**：
  1. **`high-alt`（真实项目，对齐 [doc/source.pdf](doc/source.pdf)）**：M400 级重型四旋翼、≥250 m/70° 多回波下视雷达、1024×1024@10 Hz 外同步 RGB、≥200 Hz IMU、>1 Hz 双天线 RTK、妙算 3（16 GB）、黑砂 D200 机库、汉讯自组网。无人机端以 **GNSS/RTK + IMU（`callis_aerial_georef`）** 为核心基准（不用 `FAST-LIO`），推进 `Stage H0 → H5`（含车端 500 m 失星里程计）。
  2. **`low-alt`（大创比赛，低空空地协同）**：280 mm 小型四旋翼、Livox MID-360、前下视 30° 640×480 RGB、单点 GNSS 及低空空地协同。以 `FAST-LIO2 + 异步 GNSS`、`SUPER` 三维局部避障、`0.08 m` 关键帧子图语义融合、`callis_semantic_sandbox` / `callis_vlm` / `callis_active_recon` 为核心主线持续迭代。
- **跨线隔离约束**：
  - 修改 `[shared]` 共享模块时，**必须通过参数/Profile 区分行为，不得硬编码单一航高或传感器假设，不得破坏另一条线的默认参数与单测**。
  - 修改 `[high-alt]` 专属模块时，不得引入对 `[low-alt]` 包的依赖；反之亦然。
  - **交付防泄露红线**：`high-alt` 真实项目交付包严禁混入大创专属模块（`callis_vlm`、`callis_active_recon`、`callis_semantic_sandbox`、`callis_lio_mapping`、`callis_uav_local_planning`、`callis_ugv_nav` 及宣讲 PPT）；`low-alt` 大创交付包严禁混入 `doc/source.pdf`、`方案设备清单及价格对照.docx` 及 `high-alt` 专属模块。交付必须通过 `scripts/export_deliverable.py` 执行清单审计。

## 2. 模块归属索引

以下 ROS 包位于 `catkin_ws/src/`。低空近地原型依赖（`FAST_LIO`、`SUPER`）隔离编译在 `catkin_ws/.fast_lio` 与 `catkin_ws/.super`（通过 `shfiles/build_low_alt_overlays.sh` 构建）。

| 归属层 | 目录 | 职责与 Profile 约定 |
| --- | --- | --- |
| **`[shared]`** | [callis_core](catkin_ws/src/callis_core/README.md) | **Layer 0 唯一真相源**（零 ROS 依赖）：全局语义类别表 `taxonomy.yaml`、SO(3)/SE(3) 与 21-bit 体素键几何工具、16B 语义点云二进制编解码与冻结数据契约（`SCHEMA_VERSION=1`）。 |
| **`[shared]`** | [callis_sim](catkin_ws/src/callis_sim/README.md) | 仿真底座：公共世界、通用节点；硬件按 Profile 隔离为 `models/callis_m400` + `config/sensor_frames_high_alt.json` + `launch/start_high_alt.launch` 与 `models/callis_low_alt` + `config/sensor_frames_low_alt.json` + `launch/start_low_alt.launch`，由 `render_callis_sdf.py --profile {high_alt,low_alt}` 统一渲染。 |
| **`[shared]`** | [callis_satellite_roads](catkin_ws/src/callis_satellite_roads/README.md) | 卫星影像路网提取（`SAM-Road`），两条线共用路网提取框架与 `RoadGraph` 接口。 |
| **`[shared]`** | [callis_uav_survey](catkin_ws/src/callis_uav_survey/README.md) | 路网覆盖航线规划与飞行脚本；高空（100 m 走廊/峡谷/仿地）与低空（7 m 穿街）航线配置文件通过命名前缀 `callis_m400_*` / `callis_7m_*` 隔离。 |
| **`[shared]`** | [callis_road_segmentation](catkin_ws/src/callis_road_segmentation/README.md) | 道路多类/开放词汇语义分割（高空 `ConvNeXt-CLIP FPN`；低空 `ConvNeXt-CLIP FPN v3` + UGV `SegFormer-B0`）。 |
| **`[shared]`** | [callis_semantic_fusion_3d](catkin_ws/src/callis_semantic_fusion_3d/README.md) | 在线三维语义融合（高空 C++17 滑窗引擎；低空 `0.08 m` 关键帧子图重拼与防渗色投票，核心已拆分至 `src/callis_semantic_fusion_3d/live_*.py`）。 |
| **`[shared]`** | `livox_laser_simulation` / `callis_rviz_plugins` / `visualization/` / `docker/` | 雷达仿真插件、全息点云 RViz 插件、统一 VTK/RViz 地图可视化引擎、容器镜像配置。 |
| **`[high-alt]`** | [callis_aerial_georef](catkin_ws/src/callis_aerial_georef/README.md) *(暂停冻结)* | 高空定位与地理参考（RTK+IMU 15 维 ESKF、门控局部平面精修、固定滞后因子图）。 |
| **`[high-alt]`** | `callis_map_transport` / `callis_ugv_map_server` / `callis_ugv_odometry` *(暂停冻结)* | 高空空地分块压缩回传（UHX QoS）、车端全局拼接、无人车 500 m 连续失星里程计。 |
| **`[low-alt]`** | [callis_lio_mapping](catkin_ws/src/callis_lio_mapping/README.md) | 低空 `FAST-LIO2` + 异步 GNSS 位姿图融合消漂移（含 C++17 Eigen `SimplicialLDLT` 稀疏求解器与反向重访子图回环）。 |
| **`[low-alt]`** | [callis_uav_local_planning](catkin_ws/src/callis_uav_local_planning/README.md) | 低空 `SUPER` 三维局部避障与 PX4 桥接。 |
| **`[low-alt]`** | [callis_semantic_sandbox](catkin_ws/src/callis_semantic_sandbox/README.md) / [callis_vlm](catkin_ws/src/callis_vlm/README.md) / [callis_active_recon](catkin_ws/src/callis_active_recon/README.md) | 三维语义沙盒、Qwen LLM/VLM 客户端、主动补扫调度与 Web 控制台。 |
| **`[low-alt]`** | [callis_ugv_nav](catkin_ws/src/callis_ugv_nav/README.md) | 低空空地协同地面无人车（Husky）跨视角 ICP 定位（`reg`）、2.5D 语义代价图、`move_base` TEB 导航与盲区协同侦察调度。 |

## 3. 代码、仿真产物与数据归档规范

- **模块化原则**：严格保持单一职责拆分文件，避免巨型单文件。可复用源码归相应 ROS 包；跨包运维/归档/交付脚本放在根目录 `scripts/`，声明式交付清单放在 `config/deliverables/`。
- **传感器与坐标一致性**：改传感器安装时同步核对对应 Profile 的 `sensor_frames_<profile>.json`、SDF 模板、TF、点云、IMU 与 GNSS 天线杆臂坐标系；保留图像时间戳、光学坐标系、类别映射、无覆盖点与位姿来源。
- **仿真产物分域归档**（历史 `artifacts/sitl/` 与 `visualization/rendered/` 已有目录保持原位不破坏旧链接）：
  - 新高空实验写入 `artifacts/sitl/high_alt/<stage>_<scene>_<YYYYMMDD>/`，渲染图写入 `visualization/rendered/high_alt/<run_id>/`。
  - 新低空实验写入 `artifacts/sitl/low_alt/<feature>_<scene>_<YYYYMMDD>/`，渲染图写入 `visualization/rendered/low_alt/<run_id>/`。
  - 每个新实验目录须包含标准 `run_manifest.json`（记录 `profile`、`git_commit`、`world`、`route`、`sensor_profile`、`metrics`、`renders`、`report`）与 `REPORT.md`。运行 `python3 scripts/summarize_experiments.py` 更新全局台账 `artifacts/INDEX.md`。
- **模型资产**：统一放在 `artifacts/models/`，从模块配置指定路径及 SHA-256。
- **数据保全**：默认保留可复现实验所需的原始数据、标注、权重和记录；新一轮回放和导出写到新目录，不得覆盖旧实验。

## 4. 默认开发协作模式：`dsh` 写代码 + 主 Agent 审阅验收

**默认开发分工（每次写代码前必须遵循）**：
- **代码编写交给本地 `dsh`**：凡涉及新写或大幅修改算法模块、ROS 节点、核心脚本与单元测试，**默认优先调用本机 `@deepseek-ai/dsh`**（`headless` profile，配置位于 `~/.dsh/profiles/headless/cordis.patch.yml`，默认 `reasoning: medium`）执行编写，可按独立文件并行派发：

```bash
export PATH="$HOME/.nvm/versions/node/v24.16.0/bin:$PATH"
"$HOME/.npm/_npx/1e7f6d9597241db0/node_modules/.bin/dsh" --profile headless "<精炼任务指令>"
```

- **主 Agent 负责架构约束、逐文件代码审阅与验收修复**：
  - 派发约束：提示词作为位置参数直接传入，**不要加 `-p` 标志**；单次任务限定 **1 个（最多 2 个强相关）文件**，直接给出目标路径、接口签名、坐标/数学约定与 Profile 归属，要求不要全仓搜索，且**不要指定严格行数上限**。
  - 及时收口：目标文件落盘后若 `dsh` 进入冗长自检循环应及时终止，由主 Agent 规范权限（脚本 `755`、库/测试/配置 `644`）。
  - **强制逐文件审阅**：主 Agent 必须通读 `dsh` 产出的核心代码，重点核查跨模块接口字段名一致性、坐标与符号约定（如 ROS 消息属性提取、图像 Y 轴方向、控制律正负号）、跨线 Profile 隔离以及边界条件，发现缺陷由主 Agent 精准修复并通过编译、单测及实跑验收。
  - 例外范围：小型配置/清单/launch/文档改动，或审阅后定位到的局部小修，由主 Agent 直接完成即可。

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

## 7. 任务交付格式规范（每次任务必交图文并茂 Markdown 报告）

每次完成开发、重构、调优或仿真实验任务后，**必须向用户交付一份结构清晰、图文并茂的 Markdown 分析报告**（作为面向用户的 Markdown 交付文档，同时涉及新实验时同步落盘为对应实验目录下的 `REPORT.md`），并严格遵循以下组织顺序：

1. **首先给出对本次任务的综合评价（置顶必写）**：
   - 开篇第一部分必须先对本次任务完成质量给出客观、直接的综合评价（包含总体评级/结论、核心达成亮点、现存主要短板或风险点、结果可信度判断），禁止把评价藏在结尾或只报喜不报忧。
2. **系统架构与改动解析（图文结合）**：
   - 用 Mermaid 架构图/流程图/状态机图直观呈现模块关系与数据流；
   - 简要列出关键新增/修改文件（附可点击链接）及主 Agent 审阅 `dsh` 代码时发现并修复的典型问题。
3. **量化分析与真实可视化展示**：
   - 使用结构化表格汇总单测、构建、防泄露审计与仿真/基准实测指标（含修改前后对比）；
   - 涉及建图、感知、规划、导航或 UI 改动时，必须嵌入真实实验渲染图/代价图/截图（禁止手绘占位或后处理掩盖缺陷），并配简明图注说明物理含义。
4. **未验证项、已知局限与下一步建议**：
   - 如实注明本次实际跑通的命令入口、因环境/硬件/密钥条件未验证的部分，以及明确的后续优化方向。
