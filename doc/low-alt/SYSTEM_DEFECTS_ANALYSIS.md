# CALLIS `low-alt` 当前系统缺陷深度分析报告

> **基线提交**：`5a91f23`（分支 `main`，Profile：`low_alt`）  
> **实测证据来源**：`bccf2f8` N=5 零真值 `reg` 批量基准 + `r8_gnss_noise` 城市峡谷压测（[INDEX.md](../../artifacts/INDEX.md)），以及 `5a91f23` 往返重访在线 SITL 验收（`map_quality_revisit_small_city_20261209`）与前期 29 分钟交互仿真诊断。  
> **文档定位**：面向架构升级与下阶段迭代，客观、逐层剖析当前 `low-alt` 系统从**协同范式**到**各子系统实现**的真实缺陷，明确指出问题根因、代码落点与可量化症状。

---

## 1. 综合评价（置顶结论）

- **总体评级：C+ / 工程原型已打通闭环，但受限于架构范式与 6 类深层工程短板，距离“高鲁棒、真协同、可展示前沿能力”仍有明显代差。**
- **已经验证可工作的底座（无需推倒重来）**：
  - 零真值跨视角配准（`ugv_localization:=reg`）在 `small_city` 常规工况下实现了 **5/5（100%）抵达 `(42,44)`**，首次锁定误差 `1.0–3.2 cm`，往返实测全程零重锁（`relock_count=0`，ICP 拒绝率 `1.08%`）；
  - 反向重访回环已突破至 **41 次 / 8.7 min**（含 13 次反向闭环），地下倾斜雷达扇面伪影已较初版下降 **87.7%**；
  - 双线 Monorepo 隔离与防泄露审计链路（`export_deliverable.py --strict-clean`）完整可靠。
- **导致当前整体体验“不满意”的 4 个核心症结**：
  1. **顶层范式错配（最根本）**：当前系统把“7 m 单点 GNSS 无人机先建整城 `0.08 m` 稠密体素图”当作 UGV 导航的唯一前提，但单点 GNSS 垂向慢漂（±0.35 m）决定了 UAV 从物理上不可能产出厘米级单层路面（实测地面厚度 `p50=0.591 m`）。系统一直在硬啃一条投入产出比极低的路线。
  2. **空地耦合偏串行且高度不对称**：默认 `scout_policy="sequential"` 导致 UGV 在噪声工况下被卡在 `STATE_WAITING_UAV_SCOUT` 长达 **225 s**（直接导致 `r8_gnss_noise` 超时失败）；UGV 仅贡献了 `0.19%` 独有体素，既未建本地 3D 高程图，也未把“车轮真值通行性”与“地面高度基准”反哺给 UAV。
  3. **关键算法仍存在明确实时性与残影硬伤**：位姿图 `optimize()` 在 416 关键帧时纯 Python 组装雅可比耗时 **`p50=383 ms / max=998 ms`**；初始渐进航向重对齐未与建图持久化门控解耦，俯视图仍残留 1 条 ~15° 偏转墙面鬼影；UGV 巡航后 `last_rmse_m` 升至 `0.11–0.14 m` 超过 `0.095 m` 门限，写回在 `t≈280 s` 停滞。
  4. **感知与任务抽象停留在低维形态**：在线建图仍为 7 类闭集语义（36% 体素无标签），目标仍以二维坐标 `(42,44)` 为主，无开放词汇 3D 场景图，VLM 被边缘化为“填补未知体素空洞”的工具；此外飞控 PX4 EKF2 与 SUPER/LIO 规划系默认割裂（`px4_vision_fusion:=false`），且单文件膨胀严重（`live_semantic_fusion.py` 达 4,040 行）。
- **结论可信度**：**高**。文中所列全部缺陷均对应本仓库实际源码位置及可复现的 SITL 量化指标，不含主观猜测；因真机硬件尚未实测，边缘算力与实车传感器域差问题单独归类为“未验证高风险项”。

---

## 2. 系统级架构与范式缺陷

当前 `low-alt` 实际运行的是一条**“UAV 主导测绘 → 稠密体素图居中 → UGV 被动消费”**的串行中心化链路，其结构性瓶颈如下：

```mermaid
flowchart TB
    subgraph FLAW1["结构性缺陷 ①：串行阻塞与非对称协同"]
        UAV["UAV (7m, 单点 GNSS ±0.35m Z 漂移)"] -->|"全城扫图 / 走廊先探后行<br/>(sequential 噪声下阻塞 225s)"| MAP
        MAP["0.08m 稠密体素图 (94万~422万体素)<br/>❌ 地面厚 0.59m | ❌ 残留15°鬼影 | ❌ 36%无语义"]
        MAP -->|"被迫放宽 max_step=0.30m / max_slope=28°"| COST["2.5D 栅格代价图"]
        COST --> UGV["UGV (被动消费地图)<br/>❌ 仅 0.19% 独有体素<br/>❌ 无局部 3D 高程图<br/>❌ 仅去坐标 (42,44)"]
    end

    subgraph FLAW2["结构性缺陷 ②：反馈断链与估计器割裂"]
        UGV -. "断链：车轮真实通行性未反哺 UAV 感知" .-> UAV
        UGV -. "断链：轮子贴地高度 Z 未锚定 UAV 位姿图" .-> UAV
        UAV -. "断链：无 UAV→UGV 相对位姿视觉信标" .-> UGV
        PX4["PX4 EKF2 (内置 GNSS/磁罗盘)"] <-. "默认未融合 (px4_vision_fusion=false)" .-> SUPER["SUPER + FAST-LIO/GNSS"]
    end

    style MAP fill:#fdebd0,stroke:#d35400,stroke-width:2px
    style UGV fill:#fadbd8,stroke:#c0392b,stroke-width:1.5px
```

### 2.1 缺陷 P0-A1：以“全城稠密体素图”作为地面导航核心底座（范式错配）

- **现状**：整个导航链路（`live_semantic_fusion.py` → `traversability_grid.py` → `semantic_costmap_layer.cpp` → `move_base`）强依赖 UAV 实时推送的全局 `0.08 m` 稠密语义点云，并直接从该点云估计路面坡度与台阶高度。
- **根因**：7 m 航高 + 单点 GNSS 的 UAV 存在固有的垂直慢漂（±0.35 m）与多趟重访微错位；即使在 `5a91f23` 完成 41 次回环、垂直刚度收敛与倾角门控后，2 m 网格地面 Z 厚度中位数仍为 **`0.591 m`**（`p90=0.915 m`，63.6% 网格 > 0.50 m）。
- **后果**：为了不让 UGV 把厚路面误判为墙壁，[ugv_nav.yaml](../../catkin_ws/src/callis_ugv_nav/config/ugv_nav.yaml#L13-L14) 被迫将几何障碍阈值放宽到 `max_step_m: 0.30`、`max_slope_deg: 28.0`——既牺牲了真实低矮路沿/凹坑的安全性，又陷入“不断给 UAV 地图打补丁却永远达不到 `<0.20 m` 单层精度”的死循环。

### 2.2 缺陷 P0-A2：默认串行阻塞调度，空地未能真正并发

- **现状**：[start_low_alt.sh](../../shfiles/start_low_alt.sh#L30) 默认 `scout_policy="sequential"`，UGV 在 [move_base_bridge.py](../../catkin_ws/src/callis_ugv_nav/scripts/move_base_bridge.py#L454-L462) 与 [air_ground_coordinator.py](../../catkin_ws/src/callis_ugv_nav/scripts/air_ground_coordinator.py#L93) 中进入 `STATE_WAITING_UAV_SCOUT`，必须等 UAV 先飞完走廊验证才能发车。
- **实测证据**：在 `r8_gnss_noise`（城市峡谷 GNSS 压测）中，车端 ICP 定位本身非常稳健（稳态 RMSE `0.416 m`，拒绝率 `5.05%`），但强 GNSS 噪声引发 UAV 走廊图反复抖动，导致 UGV 被阻塞等待长达 **225 s**（直至触及 120 s 仿真上限才被迫放行），直接造成 340 s 任务超时失败（距终点仍剩 `40.56 m`）。
- **根因**：把 UAV 定位成“出发前把路完全验明正身的测绘员”，而非“在 UGV 前方 30–80 m 持续滚动侦察、异步推送局部风险与改道建议的先导侦察兵”。

### 2.3 缺陷 P0-A3：空地协同单向弱耦合，UGV 核心物理优势被闲置

- **现状**：UGV 在当前系统中几乎只是一个“依赖 UAV 地图找路的小车”：
  - **建图贡献极低**：`5a91f23` 往返实测中 UGV 独有体素仅 **1,835 个（0.19%）**，且巡航后写回停滞；
  - **无地面高度反哺**：UGV 轮胎物理贴地，是最可靠的地面 Z 基准，但当前未作为高度约束接入 UAV `LioGnssPoseGraph`；
  - **无通行性真值反哺**：UGV 实际碾压过/卡滞过的地面提供了免费的真实通行性标签，但 UAV 端仍只靠静态规则表（`semantic_costs`）拍脑袋估算；
  - **无空地互观定位**：UAV 相机未检测 UGV（如车顶视觉标记/检测器）生成机间相对位姿因子，导致 GNSS 遮挡区 UGV 只能孤立依赖跨视角点云 ICP。

### 2.4 缺陷 P0-A4：目标抽象停留在二维坐标，缺少高层语义结构与价值驱动规划

- **现状**：典型任务输入仍是 `ugv_goal:=42,44`；[air_ground_coordinator.py](../../catkin_ws/src/callis_ugv_nav/scripts/air_ground_coordinator.py#L810-L955) 的“自然语言解析”实为坐标正则 + 方位词/类别关键词规则匹配；[callis_active_recon](../../catkin_ws/src/callis_active_recon/scripts/hole_extractor.py) 的优化目标是“填补三维地图中的 Unknown 体素空洞”，而非“最大化降低 UGV 路线代价的不确定性（Value of Information）”。
- **后果**：UAV 的有限航时大量浪费在与 UGV 任务无关的屋顶/边角空洞上；开放词汇能力与 Qwen-VL 大模型没有成为任务级推理的中枢，整套系统在答辩与演示中很难体现“语义级自主协同智能”。

---

## 3. 分模块深度缺陷剖析（全链路代码级定位）

### 3.1 UAV 定位与位姿图优化（`callis_lio_mapping`）

| 编号 | 级别 | 缺陷描述 | 代码定位 | 量化证据 / 影响 |
|---|---|---|---|---|
| **L1** | **P0** | **`optimize()` 纯 Python 逐边组装雅可比，长轨迹严重卡顿** | [gnss_fusion_core.py](../../catkin_ws/src/callis_lio_mapping/scripts/gnss_fusion_core.py#L864-L1060) | 416 关键帧时单次求解 **`p50=383 ms / max=998 ms`**（虽然通过 `optimize_stride_large=8` 降低频率，但每次触发回环/重对齐仍阻塞回调近 1 秒；若飞满 1,000+ KF 将劣化至数秒）。 |
| **L2** | **P1** | **单点 GNSS 垂直慢漂无物理锚定** | [gnss_fusion_core.py](../../catkin_ws/src/callis_lio_mapping/scripts/gnss_fusion_core.py#L375-L385), [lio_gnss_fusion_node.py](../../catkin_ws/src/callis_lio_mapping/scripts/lio_gnss_fusion_node.py) | 尽管调整 `odom_sigma_z=0.06 / gnss_sigma_z=0.75`，全城地面中位 Z 跨度仍有 **`0.538 m`**，地面厚度 `p50=0.591 m`，缺乏地面高度先验或 UGV Z 锚定。 |
| **L3** | **P1** | **渐进航向重对齐未与建图写入门控联动** | [gnss_fusion_core.py](../../catkin_ws/src/callis_lio_mapping/scripts/gnss_fusion_core.py#L390), [gnss_fusion_core.py](../../catkin_ws/src/callis_lio_mapping/scripts/gnss_fusion_core.py#L793-L830) | 起飞基线 `<15 m` 时单点 GNSS 航向噪声大，此时已写入持久化地图的早期帧在 15/35 m 重对齐后产生局部偏转残影（俯视图 `x≈0..18, y≈10` 残留约 15° 斜向墙体）。 |
| **L4** | **P1** | **无回环单向长走廊仍有显著全局漂移** | [gnss_fusion_core.py](../../catkin_ws/src/callis_lio_mapping/scripts/gnss_fusion_core.py), [submap_loop_closure.py](../../catkin_ws/src/callis_lio_mapping/scripts/submap_loop_closure.py) | N=5 常规单程批量实测中，北向 60 m 无回环段引发稳态 XY RMSE 波动达 `0.21–0.72 m`（峰值误差 `0.87–1.93 m`）；无回环时仅靠单点 GNSS 无法保证亚半米一致性。 |

### 3.2 在线三维语义建图与子图重拼（`callis_semantic_fusion_3d`）

| 编号 | 级别 | 缺陷描述 | 代码定位 | 量化证据 / 影响 |
|---|---|---|---|---|
| **M1** | **P1** | **俯视图残留局部斜向建筑重影** | [live_semantic_fusion.py](../../catkin_ws/src/callis_semantic_fusion_3d/scripts/live_semantic_fusion.py#L2525-L2560) | `5a91f23` 实测全局俯视图在 `x≈0..18, y≈10` 仍可见 1 条约 15° 偏转墙面鬼影；根因是早期低基线未稳态扫描或瞬时急转帧直接入库，后续子图重拼按旧关键帧局部坐标重放无法彻底抹除。 |
| **M2** | **P1** | **全量周期重拼缺乏局部增量更新，长时内存与算力线性膨胀** | [live_semantic_fusion.py](../../catkin_ws/src/callis_semantic_fusion_3d/scripts/live_semantic_fusion.py#L1422-L1480), [live_semantic_fusion.py](../../catkin_ws/src/callis_semantic_fusion_3d/scripts/live_semantic_fusion.py#L2362-L2374) | 29 分钟 `0.05 m` 运行曾膨胀至 **422 万体素**、单次重拼卡死 `20.3 s`；目前改为 `0.08 m` + 45 s 间隔仅是治标，并未引入分块 LRU 淘汰或增量局部子图刷新机制。 |
| **M3** | **P1** | **36% 体素缺失有效语义，且限于 7 类静态闭集** | [live_semantic_fusion.py](../../catkin_ws/src/callis_semantic_fusion_3d/scripts/live_semantic_fusion.py#L950-L1030) | `5a91f23` 最终地图 `known_semantic_ratio = 63.95%`（超过三分之一几何点仍为 Unknown）；且仅记录固定 7 类投票，丢失视觉嵌入特征，无法支持开放词汇查询（如“红色卡车”“施工锥桶”）。 |
| **M4** | **P2** | **空地融合存在垂向系统偏置** | [ugv_coop_layer.py](../../catkin_ws/src/callis_semantic_fusion_3d/scripts/ugv_coop_layer.py#L916-L1160) | 实测 UGV 定位垂向误差 `err_z ≈ -0.24 m`，其写回的地面点与 UAV 地面点存在约 20–30 cm 竖直分层，进一步拉厚路面体素统计。 |

### 3.3 UGV 跨视角定位、写回与局部感知（`callis_ugv_nav`）

| 编号 | 级别 | 缺陷描述 | 代码定位 | 量化证据 / 影响 |
|---|---|---|---|---|
| **U1** | **P1** | **巡航阶段 VLP-16 写回停滞，UGV 建图贡献极低** | [ugv_map_localizer.cpp](../../catkin_ws/src/callis_ugv_nav/src/ugv_map_localizer.cpp#L492), [ugv_map_localizer.cpp](../../catkin_ws/src/callis_ugv_nav/src/ugv_map_localizer.cpp#L738-L760) | 往返实测中 UGV 在巡航期（`t > 280 s`）单帧配准残差 `last_rmse_m` 上升至 `0.11–0.14 m`，被 `keyframe_max_rmse_m = 0.095 m` 全部拦截，导致发布关键帧停在 **69 帧**，UGV 独有体素仅 **0.19%**。根因包括车体运动畸变去歪斜仅用粗常速模型、且与 UAV 粗糙主图对比本身存在固有基线残差。 |
| **U2** | **P0** | **空置车载 3D 雷达局部高程能力，避障退化为 2D 单线激光** | [ugv_controller.py](../../catkin_ws/src/callis_ugv_nav/scripts/ugv_controller.py), [ugv_lidar_obstacle_filter.cpp](../../catkin_ws/src/callis_ugv_nav/src/ugv_lidar_obstacle_filter.cpp) | Husky 已搭载 16 线 VLP-16，却未构建车端局部 2.5D 高程图/通行性栅格，局部避障主要依赖前向单线 SICK（`/front/scan`）固定高度平面扫描，对低矮路沿、坑洼、斜坡、悬空横杆先天致盲。 |
| **U3** | **P1** | **无结构化特征退化区缺乏多源紧耦合定位兜底** | [ugv_map_localizer.cpp](../../catkin_ws/src/callis_ugv_nav/src/ugv_map_localizer.cpp#L920-L960) | 当前 `reg` 定位核心依赖 VLP-16 垂直建筑立面与 UAV 地图做 4-DoF Cross-View ICP；在空旷广场、长直道无显著横向立面变化或 UAV 地图重拼跳变时，易触发定位跳变或失锁重锁。 |

### 3.4 空地协同调度与路径规划（`callis_ugv_nav` & `callis_active_recon`）

| 编号 | 级别 | 缺陷描述 | 代码定位 | 量化证据 / 影响 |
|---|---|---|---|---|
| **C1** | **P0** | **先探后行策略对噪声过度敏感，触发长时死等** | [move_base_bridge.py](../../catkin_ws/src/callis_ugv_nav/scripts/move_base_bridge.py#L718-L845), [corridor_scout_planner.py](../../catkin_ws/src/callis_ugv_nav/scripts/corridor_scout_planner.py#L315-L560) | `r8_gnss_noise` 实测中 UAV 走廊图抖动触发反复复检，UGV 原地空等 **225 s**；`leapfrog` 并发蛙跳虽有代码分支，但既非默认策略，也未在批量 SITL 中验证其稳定性与防碰撞收益。 |
| **C2** | **P1** | **代价图几何参数向地图噪声妥协，存在真实安全隐患** | [ugv_nav.yaml](../../catkin_ws/src/callis_ugv_nav/config/ugv_nav.yaml#L13-L14), [traversability_grid.py](../../catkin_ws/src/callis_ugv_nav/scripts/traversability_grid.py#L471-L545) | `max_step_m=0.30 m`、`max_slope_deg=28.0°` 远高于真实轮式 UGV 安全越障极限（通常台阶 `<0.12 m`、坡度 `<18–20°`），仅为吸收 UAV `0.59 m` 路面厚度不得已放宽。 |
| **C3** | **P1** | **双套导航控制框架并存，职责重叠、维护成本高** | [ugv_nav_node.py](../../catkin_ws/src/callis_ugv_nav/scripts/ugv_nav_node.py)（2,660 行）, [air_ground_coordinator.py](../../catkin_ws/src/callis_ugv_nav/scripts/air_ground_coordinator.py)（2,602 行）, [move_base_bridge.py](../../catkin_ws/src/callis_ugv_nav/scripts/move_base_bridge.py)（1,228 行） | Python 自研 Pure-Pursuit+A\* 与 ROS `move_base`+TEB 桥接两套逻辑缠绕在同一大节点里，状态同步靠大量胶水回调，极难调试动态路障下的重规划边界条件。 |
| **C4** | **P1** | **主动侦察目标与 UGV 导航目标脱节** | [active_recon_node.py](../../catkin_ws/src/callis_active_recon/scripts/active_recon_node.py), [hole_extractor.py](../../catkin_ws/src/callis_active_recon/scripts/hole_extractor.py) | `active_recon` 按三维空洞体积/屋顶立面增益选视点，而 `ugv_scout` 按路径盲区选视点；两套调度器互斥（见 [start_low_alt.sh](../../shfiles/start_low_alt.sh#L547)），无法统一为“任务价值驱动的主动感知”。 |

### 3.5 UAV 飞控桥接与估计器一致性（`callis_uav_local_planning`）

| 编号 | 级别 | 缺陷描述 | 代码定位 | 量化证据 / 影响 |
|---|---|---|---|---|
| **P1** | **P1** | **规划参考系与 PX4 飞控参考系默认割裂** | [start_low_alt.launch](../../catkin_ws/src/callis_sim/launch/start_low_alt.launch#L32), [super_px4_bridge.py](../../catkin_ws/src/callis_uav_local_planning/scripts/super_px4_bridge.py#L482-L530) | 默认 `px4_vision_fusion:=false` 且 `~enable_yaw_alignment:=false`：SUPER 在 LIO/GNSS-Fusion 系规划避障轨迹，PX4 EKF2 却独立使用机载 GNSS+磁罗盘闭环；在城市峡谷强磁干扰/断星工况下，两套估计器必然产生航向与位置劈叉，导致“规划无碰、实飞撞墙”。目前 `px4_vision_fusion:=true` 尚未完成多轮 SITL 回归验证。 |
| **P2** | **P2** | **启动入口耦合隐式行为，交互体验反直觉** | [start_low_alt.sh](../../shfiles/start_low_alt.sh#L166-L196), [start_low_alt.sh](../../shfiles/start_low_alt.sh#L533-L555) | 启动脚本长达 736 行，含 40+ 命令行开关且存在隐式自动开启规则（如未给 `survey_route` 但给 `ugv_goal` 时自动触发 UAV 走廊探路飞出），容易让用户在尚未下发航点前看到无人机自主起飞前冲。 |

### 3.6 语义感知与 VLM/LLM 交互（`callis_road_segmentation` / `callis_vlm` / `callis_semantic_sandbox`）

| 编号 | 级别 | 缺陷描述 | 代码定位 | 量化证据 / 影响 |
|---|---|---|---|---|
| **S1** | **P1** | **缺乏三维物体实例与拓扑场景图表达** | [callis_semantic_sandbox](../../catkin_ws/src/callis_semantic_sandbox/README.md), [callis_vlm](../../catkin_ws/src/callis_vlm/README.md) | 现有沙盒只是对原始体素点云做局部裁剪渲染与像素统计，不是结构化的 `RoadNode / Edge / ObjectNode` 开放词汇场景图；无法支持多跳空间关系查询与低带宽空地同步。 |
| **S2** | **P2** | **语言指令解析能力弱且强依赖外网云端 API** | [air_ground_coordinator.py](../../catkin_ws/src/callis_ugv_nav/scripts/air_ground_coordinator.py#L810-L955), [qwen_client.py](../../catkin_ws/src/callis_vlm/scripts/qwen_client.py) | UGV 目的地解析无法理解开放物体指代；VLM 调用依赖外网 DashScope API Key，在断网比赛现场或内网部署时缺少本地小模型/离线回退链路。 |

### 3.7 工程结构、测试覆盖与可观测性

| 编号 | 级别 | 缺陷描述 | 代码定位 / 证据 | 影响 |
|---|---|---|---|---|
| **E1** | **P0** | **单一仿真场景与单一路径过拟合** | `small_city.world`、`(3,0)→(42,44)` | 几乎所有批量验证都在同一张静态小城、同一条 L 型主路上进行，**缺少动态突发路障、多岔路死胡同、真实高低起伏地形、长距 GNSS 完全失锁**等核心对抗场景验证。 |
| **E2** | **P1** | **核心脚本严重巨型化，违反单一职责原则** | `live_semantic_fusion.py` (**4,040 行**)、`ugv_nav_node.py` (**2,660 行**)、`air_ground_coordinator.py` (**2,602 行**)、`ugv_coop_layer.py` (**1,551 行**)、`move_base_bridge.py` (**1,228 行**)、`gnss_fusion_core.py` (**1,192 行**)、`ugv_map_localizer.cpp` (**1,181 行**) | 7 个核心文件合计超过 **14,450 行**，ROS I/O、数学算法、状态机、日志导出混杂，修改一处极易引入隐蔽回归（如上一轮差点将 `camera_init` 倾角误当 `callis_map` 倾角）。 |
| **E3** | **P1** | **真机边缘算力与实车传感器域差未验证** | 全量验证仅在宿主机桌面 GPU + Gazebo SITL | 妙算 / Jetson Orin / NUC 级算力下的实时帧率、显存占用、多进程 CPU 抢占、真实 MID-360/VLP-16 时间同步与外参误差、实车轮胎打滑均未经实测。 |
| **E4** | **P2** | **日志落盘路径规范不统一导致诊断漏采** | [start_low_alt.sh](../../shfiles/start_low_alt.sh) 写入 `/tmp/callis-low-alt-XXXXXX` | 部分自动化回归脚本按 `/tmp/callis-low-alt-host-*` 检索日志，导致 `map_quality_revisit_small_city_20261209` 未归档 `fusion.log`，降低了在线诊断可追溯性。 |

---

## 4. 缺陷优先级与量化基线总表

### 4.1 关键量化短板一览（基于 `bccf2f8` 与 `5a91f23` 真实实测）

| 指标维度 | 当前实测值 | 理想目标值 | 对应核心缺陷编号 |
|---|---|---|---|
| 地面 Z 厚度中位数 `p50` / `p90` | `0.591 m` / `0.915 m`（63.6% > 0.5 m） | `< 0.20 m`（或 UGV 不再依赖 UAV 地面几何） | P0-A1, L2, M4 |
| 全城地面中位 Z 弯曲跨度 `p05..p95` | `0.538 m` | `< 0.20 m` | L2 |
| `LioGnssPoseGraph.optimize()` 耗时 | `p50 = 383 ms`, `max = 998 ms`（416 KF） | `< 20 ms`（向量化稀疏组装） | L1 |
| 强 GNSS 噪声下 UGV 走廊等待耗时 | `225 s`（导致 340 s 超时，剩 `40.6 m`） | `< 15 s`（并发前视不阻塞） | P0-A2, C1 |
| UGV 地图贡献（独有体素占比 / 写回帧数） | `0.19%`（1,835 体素）/ 69 帧后巡航停滞 | 持续写回 + 局部 3D 高程图 + 地面 Z 锚 | P0-A3, U1, U2 |
| 在线三维语义覆盖率 | `63.95%`（仅 7 类闭集，36% Unknown） | 关键走廊 `> 85%` + 开放词汇场景图节点 | P0-A4, M3, S1 |
| 局部鬼影墙残余 | `x≈0..18, y≈10` 存在 1 条 ~15° 斜向立面 | `0` 处明显结构性重影 | L3, M1 |
| 单程无回环段全局定位 RMSE | `0.403 ± 0.216 m`（峰值 `1.93 m`） | `< 0.30 m`（含 GNSS 遮挡区 `< 0.50 m`） | L4, U3 |

> 注：真实实验诊断对比图与三维全息俯视/斜俯视渲染图本地归档于（gitignored）：  
> `visualization/rendered/low_alt/map_quality_revisit_small_city_20261209/{before_after_map_diagnostics.png, semantic_holo_topdown.png, semantic_holo_oblique.png}`。

### 4.2 严重度 × 治理成本矩阵

```mermaid
quadrantChart
    title 当前系统缺陷：业务影响 vs 治理成本
    x-axis "治理成本低 (数天)" --> "治理成本高 (数周)"
    y-axis "局部影响" --> "系统级影响"
    quadrant-1 "战略重构 (决定上限)"
    quadrant-2 "立竿见影 (优先修复)"
    quadrant-3 "顺手清理"
    quadrant-4 "按需演进"
    "L1 optimize向量化": [0.18, 0.78]
    "L3/M1 初始重对齐门控": [0.20, 0.65]
    "U1 巡航写回RMSE/去畸变": [0.22, 0.58]
    "C1 默认改并发前视侦察": [0.35, 0.88]
    "P1 px4_vision_fusion回归": [0.42, 0.72]
    "E1 多场景与动态路障评测": [0.45, 0.85]
    "P0-A1/U2 UGV局部3D高程图": [0.58, 0.90]
    "P0-A4 开放词汇3D场景图": [0.68, 0.95]
    "P0-A3 地面Z锚+互观因子": [0.75, 0.82]
    "E2 超大文件模块化拆分": [0.60, 0.55]
    "E4 日志路径统一": [0.10, 0.25]
    "S2 本地VLM离线回退": [0.72, 0.42]
```

---

## 5. 未验证项、已知局限与分阶段治理建议

### 5.1 明确未验证项（风险清单）

1. **`px4_vision_fusion:=true` 完整在线闭环**：代码链路已接通且单测通过，但尚未完成多轮 SITL 实飞与强 GNSS 噪声对比验证。
2. **多场景与动态障碍闭环**：尚未在 `small_city` 之外的世界模型，以及“运行中动态投放路障”条件下验证 UAV 提前发现 → UGV 无碰改道。
3. **真机边缘端算力与实车联调**：Jetson Orin / 妙算 3 级别的实时性、通信带宽受限下的延迟，以及实体四旋翼与 Husky/轮式底盘的标定误差尚未验证。
4. **开放词汇在线闭环**：高空/离线已有 `ConvNeXt-CLIP`，但低空在线建图与 UGV 导航尚未接入开放词汇实例特征。

### 5.2 分阶段治理路径建议

1. **止血快修（1 周内，清理最痛的工程硬伤）**：
   - **向量化 `LioGnssPoseGraph.optimize()`**（解决 `L1`，将 `383–998 ms` 压至 `<20 ms`）；
   - **初始 15 m 重对齐稳态前门控持久化建图**（解决 `L3/M1`，消除 15° 鬼影墙）；
   - **优化 UGV 巡航写回去畸变与残差门限**（解决 `U1`，恢复长距持续协同建图）；
   - **统一日志目录规范与跑通 `px4_vision_fusion:=true` 回归**（解决 `P1/E4`）。
2. **范式切换（2–6 周，拉升系统上限与大创竞争力）**：
   - **构建 `callis_scene_graph`（以 SAM-Road 路网为骨架 + 开放词汇物体节点）**，将 `0.08 m` 稠密体素图降级为可视化/调试层（解决 `P0-A1/P0-A4/S1`）；
   - **以不阻塞并发前视侦察 + 决策价值（VoI）调度替代 `sequential` 阻塞与体素空洞补扫**，并建立“动态路障绕行”与“自然语言目标导航”标准评测集（解决 `P0-A2/C1/C4/E1`）；
   - **车端接入 GPU 局部 2.5D 高程图（`elevation_mapping_cupy`）与跨视角反哺机制**（UGV 地面高度锚定 UAV Z + UGV 实际通行性自监督训练 UAV + UAV 视觉观测 UGV 相对位姿因子）（解决 `P0-A3/U2/L2/L4`）。
