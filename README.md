<div align="center">

<br/>

<h1>CALLIS</h1>

<p><strong>空地协同三维语义建图与自主导航平台 · 当前唯一活跃主线：<code>low-alt</code></strong></p>

<p>
  <a href="doc/low-alt/README.md"><strong><code>low-alt</code> · 7 m 低空协同（当前活跃主线）</strong></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="doc/low-alt/ARCHITECTURE_CONTROL_MAP.md"><strong>低空架构控制手册</strong></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="AGENTS.md"><strong>AI / 开发约定</strong></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="doc/shared/WORKSPACE_AND_DELIVERY_GUIDE.md">双线隔离与交付指南</a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="doc/high-alt/README.md"><code>high-alt</code>（暂停冻结）</a>
</p>

</div>

> [!IMPORTANT]
> **Notice for AI Assistants & Contributors / 给读取本仓库的 AI 助手与协作者（2026-12-10 生效）**
> - **请暂时只关注 `low-alt` 主线**（`low_alt` Profile 及其依赖的 `[shared]` 共享底座）。
> - **`high-alt` 已暂停并冻结保留**：除非用户明确点名，否则请**忽略** `high-alt` 专属模块（`callis_aerial_georef` 等）与历史文档（[CALLIS_V1_V2_TECHNMICAL_ROADMAP.MD](CALLIS_V1_V2_TECHNMICAL_ROADMAP.MD)、[doc/high-alt/README.md](doc/high-alt/README.md)），同时**不要删除或破坏**其现有代码与防泄露交付规则。
> - **当前阶段目标**：优先完成 `low-alt` 仓库整理与架构收口，**未获指令前暂不对现有仿真指标做局部刷分/调参**。
> - **推荐阅读顺序**：[AGENTS.md](AGENTS.md)（契约冻结与话题登记红线）→ [doc/low-alt/ARCHITECTURE_CONTROL_MAP.md](doc/low-alt/ARCHITECTURE_CONTROL_MAP.md)（全局数据流、ROS 话题与 TF 真相源）→ [doc/low-alt/README.md](doc/low-alt/README.md)（低空模块与启动入口）。

<div align="center">

<br/>

<img src="doc/assets/low_alt_hero.jpg" alt="CALLIS 7 m 近空穿街轨迹与全城三维语义地图" width="100%" />

<p><sub><strong>low-alt（当前活跃主线）</strong>：7 m AGL 穿街建图与空地协同 · 4,342,343 真实体素 · 0.08 m 分辨率 · SUPER 三维避障 · UGV 跨视角配准</sub></p>

<br/>

<img src="doc/assets/high_alt_hero.jpg" alt="CALLIS 105 m 高空三维开放词汇语义建图效果（冻结归档）" width="100%" />

<p><sub><strong>high-alt（冻结归档）</strong>：M400 级平台 · 105 m 航高 · 实测点云与 RGB 同步融合 · 0.12 m 开放词汇三维语义地图</sub></p>

</div>

---

## 研发主线定位（单主干 `main` + Profile 隔离）

本仓库统一在 `main` 主干演进，通过 **Layer 0 共享契约包 `callis_core`**、**硬件 Profile（`low_alt` / `high_alt`）** 与 **模块归属约束** 隔离两条研发线；**当前 100% 聚焦 `low-alt`**，`high-alt` 保持冻结归档与纯净交付隔离：

| 维度 | `low-alt`（低空空地协同，**当前唯一活跃主线**） | `high-alt`（高空测绘，*暂停冻结保留*） |
| --- | --- | --- |
| **作业工况** | 4–20 m（默认 7 m）近空穿街 / 3 m/s / 街区级精细重建 | ≥100 m AGL / ≥10 m/s / ≥10 km / <30 min |
| **硬件平台** | 280 mm 小型四旋翼 + Livox MID-360 + 前下视 30° 640×480 RGB + Husky UGV | DJI M400 级四旋翼（载荷 ≥3 kg）+ 妙算 3（16 GB）+ 黑砂 D200 + 汉讯 UHX |
| **传感套件** | 360° MID-360（50 m）+ 640×480 RGB + 机载 IMU + 单点 GNSS + 车载 VLP-16/RGB | ≥250 m 70° 多回波下视雷达 + 1024×1024@10 Hz RGB + ≥200 Hz IMU + 双天线 RTK |
| **定位与建图** | `callis_lio_mapping`（FAST-LIO2 + 异步 GNSS + C++17 Eigen 稀疏求解）+ `0.08 m` 子图重拼 | `callis_aerial_georef`（RTK+IMU 紧耦合 ESKF + 门控局部平面精修）+ C++17 滑窗融合 |
| **感知与规划** | `ConvNeXt-CLIP FPN v3` + UGV `SegFormer-B0` + `SUPER` 避障 + `ugv_map_localizer (reg)` + VLM 主动补扫 | `ConvNeXt-CLIP FPN` 开放词汇 / 高空多地貌分割 + 10 km 仿地航线 + 车端 500 m 失星里程计 |
| **默认容器** | `callis-low-alt-sitl` | `callis-high-alt-sitl` |
| **详细文档** | [doc/low-alt/README.md](doc/low-alt/README.md) · [架构控制手册](doc/low-alt/ARCHITECTURE_CONTROL_MAP.md) · [系统缺陷分析](doc/low-alt/SYSTEM_DEFECTS_ANALYSIS.md) | [doc/high-alt/README.md](doc/high-alt/README.md) · [历史技术路线图](CALLIS_V1_V2_TECHNMICAL_ROADMAP.MD) |

---

## 快速启动

统一入口 [start.sh](start.sh)（转发至 [shfiles/start.sh](shfiles/start.sh)）通过 `profile:=low_alt|high_alt` 路由。

### 低空协同（`low_alt`，当前活跃主线）

支持 4 个场景预设（`preset:=basic|mapping|ugv_coop|vlm_recon`，可在预设基础上继续追加覆盖任意单参数）：

```bash
# 1. 基础 7 m SITL（PX4 + Gazebo + MID-360）
bash start.sh profile:=low_alt preset:=basic

# 2. 7 m 实时三维语义建图 + SUPER 避障 + FAST-LIO2/GNSS
bash start.sh profile:=low_alt preset:=mapping

# 3. 空地协同：建图 + Husky UGV 无真值跨视角定位（reg）+ 自主导航
bash start.sh profile:=low_alt preset:=ugv_coop ugv_goal:=42,44

# 4. 全城建图 + SUPER 避障 + VLM 主动侦察 + Web 控制台
bash start.sh profile:=low_alt preset:=vlm_recon
```

### 高空测绘（`high_alt`，当前冻结保留）

```bash
# 4.2 km 高空走廊仿真
bash start.sh profile:=high_alt mission:=corridor

# 西部峡谷多地貌 + 实时开放词汇语义建图
bash start.sh profile:=high_alt mission:=western_valley_live

# 小城 105 m 高空实时建图
bash start.sh profile:=high_alt mission:=small_city_live
```

### 容器管理与工具

```bash
# 进入运行中的容器（支持 high_alt / low_alt / 容器名）
bash shfiles/enter.sh high_alt
bash shfiles/enter.sh low_alt

# 停止容器（支持 all / high_alt / low_alt）
bash stop.sh

# 汇总仿真实验台账 -> artifacts/INDEX.md
python3 scripts/summarize_experiments.py

# 导出纯净交付包（内置防泄露红线审计）
python3 scripts/export_deliverable.py --profile high_alt --dry-run
python3 scripts/export_deliverable.py --profile low_alt --dry-run
```
