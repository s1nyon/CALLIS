<div align="center">

<br/>

<h1>CALLIS</h1>

<p><strong>7 m 近空三维语义建图、三维避障与 VLM 主动侦察</strong></p>

<p>
  <a href="https://github.com/s1nyon/CALLIS/tree/high-alt"><code>high-alt</code> · 100 m 高空主线</a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <strong><code>low-alt</code> · 7 m 低空分支</strong>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="CALLIS_V1_V2_TECHNMICAL_ROADMAP.MD">技术路线图</a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="AGENTS.md">开发约定</a>
</p>

<br/>

<img src="doc/assets/low_alt_hero.jpg" alt="CALLIS 7 m 近空穿街轨迹与全城三维语义地图" width="100%" />

<p><sub>7 m AGL 穿街建图与 VLM 主动补扫（v9 全路线实测）· 4,342,343 真实体素 · 0.08 m 分辨率 · 实时轨迹与三维语义融合</sub></p>

<br/>

<table>
  <tr>
    <td align="center" width="25%">
      <h3>7 m</h3>
      <sub>近空穿街航高</sub>
    </td>
    <td align="center" width="25%">
      <h3>0.08 m</h3>
      <sub>在线体素分辨率</sub>
    </td>
    <td align="center" width="25%">
      <h3>4.34M</h3>
      <sub>全城实测体素</sub>
    </td>
    <td align="center" width="25%">
      <h3>+23.3%</h3>
      <sub>VLM 120 s 补扫增益</sub>
    </td>
  </tr>
</table>

</div>

<br/>

## 概览

`low-alt` 是 CALLIS 的 7 m 近空版本分支，面向街区级精细三维语义重建、近地障碍物穿行与大模型驱动的主动视角补扫。与 100 m 高空大范围测绘不同，近空场景中无人机贴近建筑立面与行道树飞行，能够以厘米级细节看清道路边缘、车辆与立面结构，但同时面临动态避障、局部遮挡空洞与长航程漂移重影三个直接问题。

这一分支围绕近空约束组织了完整闭环：

- **定位与消重影**：在街区立面约束充分的条件下运行 `FAST-LIO2` + 异步 GNSS 位姿修正，配合关键帧局部体素子图缓存（`keyframe_submap_store.py`）在后台无锁重拼，避免长距离漂移导致的双层墙面重影。
- **防渗色语义融合**：前下视 30° RGB（`Semantic U-Net v2`）经前景膨胀 z-buffer、类别边界腐蚀、距离衰减投票与局部高度先验投射至 `0.08 m` 稀疏体素。证据不足的体素保持 `Unknown`，不做几何补点，也不猜测标签。
- **VLM 主动补扫**：基础巡检结束后，系统对三维地图中的 `Unknown` 区域做分层聚类，在俯视图上标注 `H01–H10`（Set-of-Mark）供 Qwen-VL 决策；必要时调用三维语义沙盒（`callis_semantic_sandbox`）从多角度斜视核查遮挡区，并在悬停待命阶段通过本地 Web 控制台（`127.0.0.1:8088`）接收自然语言指令。

<br/>

<div align="center">
  <img src="doc/assets/low_alt_detail.jpg" alt="CALLIS 7 m 近空建筑级三维语义细节" width="100%" />
  <p><sub>0.08 m 体素精细语义重建 · 已知语义覆盖 73.8% · 仅渲染真实观测体素（VTK Sky-AO + Sun Relief）</sub></p>
</div>

<br/>

## 系统链路

```mermaid
flowchart LR
    A[卫星影像 SAM-Road] --> B[街区覆盖航线规划]
    B --> C[7 m 穿街飞行与 SUPER 避障]
    C --> D[MID-360 点云 + LIO/GNSS 修正]
    C --> E[前下视 30° RGB U-Net v2 分割]
    D --> F[0.08 m 实时融合与关键帧子图重拼]
    E --> F
    F --> G[Unknown 空洞聚类与 SoM 渲染]
    G --> H[Qwen-VL + 三维语义沙盒决策]
    H --> C
```

<br/>

## 实测表现

### 全城在线建图（v9 全路线实测）

| 项目 | 实测值 | 说明 |
| --- | --- | --- |
| 真实体素总量 | `4,342,343` | `0.08 m` 体素，全部来自真实点云观测 |
| 已知语义占比 | `73.8%` | Road `15.9%` · Building `23.8%` · Terrain `10.4%` · Vegetation `9.4%` · Sidewalk `8.5%` |
| Unknown 占比 | `26.2%` | 诚实保留 7 m 航高与前下视 30° 视锥外及遮挡盲区 |

### VLM 主动补扫对比（120 s 预算）

| 阶段 | 已知语义覆盖率 | 已知语义体素 | Unknown 比例 |
| --- | --- | --- | --- |
| 常规覆盖航线结束后（Baseline） | `48.8%` | `208,578` | `52.1%` |
| Qwen-VL 主动补扫 120 s 后 | **`72.1%` (`+23.3%`)** | **`~550,000` (`+341k`)** | **`37.3%`** |

<br/>

## 当前分支状态

本分支基于 2026-12-02 仓库基线切出，用于与 `high-alt` 并行开发。目前工作区内的 7 m 组件状态如下：

- **已完整保留并可直接运行测试**：`callis_road_segmentation`（`U-Net v2` 训练/实时推理）、`callis_semantic_fusion_3d`（`live_semantic_fusion.py`、`keyframe_submap_store.py`、`semantic_projection_filters.py`）、`callis_satellite_roads`、`callis_uav_survey`、`callis_semantic_sandbox`、`callis_vlm`、`callis_active_recon`（含 Web 控制台）、`livox_laser_simulation`、`callis_small_city.world`、`visualization/`。
- **待在本分支补齐/恢复的 7 m 运行时组件**：`callis_lio_mapping`、`callis_uav_local_planning`、`third_party/FAST_LIO`、`third_party/SUPER` 源码、7 m MID-360 `callis_sim` 模型与 `shfiles/start.sh` 低空启动入口（该部分在 11 月 30 日切换高空主线时被覆盖或移除，后续将独立恢复在本分支，不影响 `high-alt`）。

<br/>

## 常用入口

### 离线单元测试（当前可直接运行）

```bash
# 7 m 实时三维语义融合与关键帧子图重拼测试
python3 catkin_ws/src/callis_semantic_fusion_3d/scripts/test_live_semantic_fusion.py
python3 catkin_ws/src/callis_semantic_fusion_3d/scripts/test_keyframe_submap_store.py
python3 catkin_ws/src/callis_semantic_fusion_3d/scripts/test_semantic_projection_filters.py

# VLM 主动侦察、三维语义沙盒与 Web 控制台测试
python3 -m unittest -v catkin_ws/src/callis_active_recon/scripts/test_active_recon.py
python3 -m unittest -v catkin_ws/src/callis_active_recon/scripts/test_web_console.py
python3 catkin_ws/src/callis_semantic_sandbox/scripts/test_semantic_sandbox.py
python3 catkin_ws/src/callis_vlm/scripts/test_callis_vlm.py

# 卫星路网提取与航线规划测试
python3 catkin_ws/src/callis_uav_survey/scripts/test_network_survey_planner.py
```

### 7 m 在线闭环目标入口（待 7 m 仿真与规划包恢复后启用）

```bash
# 全城 7 m 巡航 + SUPER 避障 + 异步 LIO/GNSS + 0.08 m 实时三维语义建图 + 300 s VLM 主动补扫
bash shfiles/start.sh gui:=true live_semantic_mapping:=true gnss_fusion:=true planner:=super \
  survey_route:=catkin_ws/src/callis_uav_survey/config/callis_7m_small_city_sam_road.json \
  active_recon:=vlm recon_budget_s:=300 standby_after_recon:=true
```

<br/>

## 模块结构

| 目录 | 职责 |
| --- | --- |
| [`catkin_ws/src/callis_road_segmentation`](catkin_ws/src/callis_road_segmentation/README.md) | 7 m 前下视 7 类道路语义分割（`Semantic U-Net v2`）与实时推理节点 |
| [`catkin_ws/src/callis_semantic_fusion_3d`](catkin_ws/src/callis_semantic_fusion_3d/README.md) | `0.08 m` 实时三维语义融合、防渗色滤镜与关键帧子图重拼 |
| [`catkin_ws/src/callis_active_recon`](catkin_ws/src/callis_active_recon/README.md) | Unknown 空洞分层聚类、视点增益规划、SoM 渲染与 Web 自然语言控制台 |
| [`catkin_ws/src/callis_semantic_sandbox`](catkin_ws/src/callis_semantic_sandbox/README.md) | 供 VLM 按需调用的三维语义沙盒斜视渲染引擎 |
| [`catkin_ws/src/callis_vlm`](catkin_ws/src/callis_vlm/README.md) | Qwen LLM / VLM 决策客户端与提示词封装 |
| [`catkin_ws/src/callis_satellite_roads`](catkin_ws/src/callis_satellite_roads/README.md) | 卫星影像 `SAM-Road` 路网提取 |
| [`catkin_ws/src/callis_uav_survey`](catkin_ws/src/callis_uav_survey/README.md) | 路网拓扑覆盖航线规划与飞行采集 |
| [`visualization`](visualization/README.md) | VTK 高质量全息/建筑渲染与同视角对比工具 |

<br/>

## 分支说明

- **[`high-alt`](https://github.com/s1nyon/CALLIS/tree/high-alt)**：面向 100 m 高空测绘与实装硬件对齐的 v2.0 主线。
- **`low-alt`**（当前分支）：面向 7 m 近空精细建图、避障穿街与 VLM 主动侦察的并行分支。

<br/>

---

<div align="center">
  <sub>MIT License · Copyright © 2026 s1nyon</sub>
</div>
