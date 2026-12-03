<div align="center">

<br/>

<h1>CALLIS</h1>

<p><strong>空地协同三维语义建图与自主导航平台 · 双硬件 Profile 统一研发主干（<code>main</code>）</strong></p>

<p>
  <a href="doc/high-alt/README.md"><code>high-alt</code> · 100 m 高空测绘（真实项目）</a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="doc/low-alt/README.md"><code>low-alt</code> · 7 m 低空协同（大创比赛）</a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="doc/shared/WORKSPACE_AND_DELIVERY_GUIDE.md">双线管理与交付指南</a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="AGENTS.md">开发约定</a>
</p>

<br/>

<img src="doc/assets/high_alt_hero.jpg" alt="CALLIS 105 m 高空三维开放词汇语义建图效果" width="100%" />

<p><sub><strong>high-alt</strong>：M400 级平台 · 105 m 航高 · 实测点云与 RGB 同步融合 · 0.12 m 开放词汇三维语义地图</sub></p>

<br/>

<img src="doc/assets/low_alt_hero.jpg" alt="CALLIS 7 m 近空穿街轨迹与全城三维语义地图" width="100%" />

<p><sub><strong>low-alt</strong>：7 m AGL 穿街建图与 VLM 主动补扫 · 4,342,343 真实体素 · 0.08 m 分辨率 · SUPER 三维避障</sub></p>

</div>

---

## 双线并行定位（单主干 `main` + Profile 隔离）

本仓库统一在 `main` 主干演进，通过 **硬件 Profile（`high_alt` / `low_alt`）** 与 **模块归属约束** 同时维护两条研发线，研发期共享底座、交付期按清单自动导出纯净交付包：

| 维度 | `high-alt`（真实项目，对齐 [doc/source.pdf](doc/source.pdf)） | `low-alt`（大创比赛，低空空地协同） |
| --- | --- | --- |
| **作业工况** | ≥100 m AGL / ≥10 m/s / ≥10 km / <30 min | 4–20 m（默认 7 m）近空穿街 / 3 m/s / 街区级精细重建 |
| **硬件平台** | DJI M400 级四旋翼（载荷 ≥3 kg）+ 妙算 3（16 GB）+ 黑砂 D200 + 汉讯 UHX | 280 mm 小型四旋翼 + Livox MID-360 + 前下视 30° 640×480 RGB + 单点 GNSS |
| **传感套件** | ≥250 m 70° 多回波下视雷达 + 1024×1024@10 Hz RGB + ≥200 Hz IMU + 双天线 RTK | 360° MID-360（50 m）+ 640×480 RGB + 机载 IMU + 单点 GNSS |
| **定位与建图** | `callis_aerial_georef`（RTK+IMU 紧耦合 ESKF + 门控局部平面精修）+ C++17 滑窗融合 | `callis_lio_mapping`（FAST-LIO2 + 异步 GNSS）+ `0.08 m` 关键帧子图重拼 |
| **感知与规划** | `ConvNeXt-CLIP FPN` 开放词汇 / 高空多地貌分割 + 10 km 仿地航线 + 车端 500 m 失星里程计 | `Semantic U-Net v2` + `SUPER` 三维局部避障 + VLM 主动补扫与 Web 控制台 |
| **默认容器** | `callis-high-alt-sitl` | `callis-low-alt-sitl` |
| **详细文档** | [doc/high-alt/README.md](doc/high-alt/README.md) · [技术路线图](CALLIS_V1_V2_TECHNMICAL_ROADMAP.MD) | [doc/low-alt/README.md](doc/low-alt/README.md) |

---

## 快速启动

统一入口 [start.sh](start.sh)（转发至 [shfiles/start.sh](shfiles/start.sh)）通过 `profile:=high_alt|low_alt` 路由；未传 `profile:=` 时，若含低空专属参数（如 `planner:=super`、`live_semantic_mapping:=true`、`active_recon:=vlm`）会自动路由至 `low_alt`，否则默认 `high_alt`。

### 高空测绘（`high_alt`）

```bash
# 4.2 km 高空走廊仿真（默认 high_alt）
bash start.sh profile:=high_alt mission:=corridor

# 西部峡谷多地貌 + 实时开放词汇语义建图
bash start.sh profile:=high_alt mission:=western_valley_live

# 小城 105 m 高空实时建图
bash start.sh profile:=high_alt mission:=small_city_live
```

### 低空协同（`low_alt`）

```bash
# 7 m 低空基础 SITL
bash start.sh profile:=low_alt

# 全城 7 m 实时三维语义建图 + SUPER 避障 + VLM 主动侦察 + Web 控制台
bash start.sh profile:=low_alt gui:=true live_semantic_mapping:=true gnss_fusion:=true \
  planner:=super survey_route:=catkin_ws/src/callis_uav_survey/config/callis_7m_small_city_sam_road.json \
  active_recon:=vlm recon_budget_s:=300 standby_after_recon:=true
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
