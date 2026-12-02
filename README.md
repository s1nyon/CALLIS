<div align="center">

<br/>

<h1>CALLIS</h1>

<p><strong>百米高空三维语义测绘与空地协同导航系统</strong></p>

<p>
  <strong><code>high-alt</code> · 高空主线</strong>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="https://github.com/s1nyon/CALLIS/tree/low-alt"><code>low-alt</code> · 7 m 低空分支</a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="CALLIS_V1_V2_TECHNMICAL_ROADMAP.MD">技术路线图</a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="AGENTS.md">开发约定</a>
</p>

<br/>

<img src="doc/assets/high_alt_hero.jpg" alt="CALLIS 105 m 高空三维开放词汇语义建图效果" width="100%" />

<p><sub>M400 级平台 · 105 m 航高 · 实测点云与 RGB 同步融合 · 0.12 m 开放词汇三维语义地图（无补点、无离线插值）</sub></p>

<br/>

<table>
  <tr>
    <td align="center" width="25%">
      <h3>105 m</h3>
      <sub>对地作业航高</sub>
    </td>
    <td align="center" width="25%">
      <h3>1.8 cm</h3>
      <sub>点云几何 RMSE</sub>
    </td>
    <td align="center" width="25%">
      <h3>85.3%</h3>
      <sub>高空语义 mIoU</sub>
    </td>
    <td align="center" width="25%">
      <h3>19.6 Hz</h3>
      <sub>C++17 融合吞吐</sub>
    </td>
  </tr>
</table>

</div>

<br/>

## 概览

`high-alt` 是 CALLIS 的 v2.0 高空测绘主线。无人机在 100 m 以上高度沿卫星提取的路网快速扫测，在机载端实时生成厘米级三维语义地图，再分块压缩回传给地面无人车用于全局路径规划与自主导航。

在 100 m 垂直下视场景下，地面绝大多数激光点法向趋于一致，纯 LIO 会在水平方向与航向上退化；同时 10 km 级航程下的点云体量与远距无线带宽也不允许把原始数据传回地面。因此，高空分支没有沿用低空原型里的 `FAST-LIO` 与 Python 字典建图，而是围绕三个物理约束重新设计：

- **定位与映射**：以双天线 RTK + 200 Hz IMU 紧耦合 ESKF 为底座，辅以仅优化 `z / roll / pitch` 的门控局部平面精修，避免平直路面拉偏水平位置。
- **高空语义感知**：采用 `ConvNeXt-CLIP FPN` 密集开放词汇分割，支持常规 7 类道路场景分割与自由文本零样本检索，单帧耗时 `25.5 ms`。
- **机载实时融合**：用纯 C++17 滑动窗口稀疏体素引擎替代 Python 实现，将单帧融合 P95 耗时从 `555.9 ms` 压至 `39.8 ms`，并在滑出活跃窗口时封存子块以控住 16 GB 机载内存。

<br/>

## 系统链路

```mermaid
flowchart LR
    A[10x10 km 卫星影像] --> B[SAM-Road 路网提取]
    B --> C[仿地航线规划 >=100 m]
    C --> D[M400 平台与同步传感]
    D --> E[RTK + IMU + 局部平面精修]
    D --> F[ConvNeXt-CLIP FPN 分割]
    E --> G[C++17 滑窗三维语义融合]
    F --> G
    G --> H[分块压缩与自组网回传]
    H --> I[车端地图拼接与导航]
```

<br/>

## 硬件对齐规格

| 单元 | 目标规格 | 仿真对应 |
| --- | --- | --- |
| 飞行平台 | M400 级重型四旋翼，巡航 `≥10 m/s`，航高 `≥100 m AGL` | `callis_sim` M400 模型 + PX4 v1.14.4 SITL |
| 激光雷达 | 测程 `≥200 m`，视场 `70°`，多回波下视 | `260 m` / `70.4°` 重复与非重复扫描模式 |
| 视觉相机 | `1024×1024 @ 10 Hz` 外同步全局快门下视 RGB，`GSD < 0.15 m` | `nadir_1024`（105 m 下 `GSD = 0.144 m`） |
| 惯导与卫星 | `≥200 Hz` IMU + `>1 Hz` 双天线 RTK 定位定向 | 含零偏/随机游走 IMU + 杆臂补偿 RTK 节点 |
| 机载计算 | 16 GB RAM / 100 TOPS 级边缘计算单元 | 宿主机 GPU 推理服务 + 容器内 C++17 融合节点 |

<br/>

## 阶段实测

### 定位与几何映射（Stage H1）

在包含正常 RTK-FIX、多径跳变与短时失星在内的 4 组工况下，对比了三套无真值候选方案：

| 方案 | 实现方式 | 点云 RMSE | 重影厚度 P95 | 单帧耗时 P95 | 结论 |
| --- | --- | --- | --- | --- | --- |
| `scheme_a` | 15 维紧耦合 ESKF（杆臂补偿 + 卡方门控） | `0.0260 m` | `0.124 m` | `0.24 ms` | 实时基线 |
| `scheme_b` | `scheme_a` 先验 + 门控局部平面精修（仅修 `z/roll/pitch`） | **`0.0181 m`** | **`0.1148 m`** | `26.6 ms` | **默认推荐** |
| `scheme_c` | 20 帧 6-DoF 固定滞后因子图平滑器 | `0.0226 m` *(XY)* | — | — | 离线对照 |

### 语义分割与机载融合（Stage H2）

| 模块 | 指标 | 实测结果 |
| --- | --- | --- |
| `OpenVocabConvNeXtFPN` | 105 m 验证集 mIoU / 单帧推理 | `85.3%` / `25.5 ms` |
| `aerial_semantic_fusion_node` (C++17) | P95 单帧融合耗时 / 端到端吞吐 | `39.8 ms`（较 Python 提速 `14.0×`）/ `~19.6 Hz` |
| 105 m 小城实飞全图 | `0.20 m` 真实观测体素数 / 已知语义占比 | `5.24M` 体素 / `97.2%` |

<br/>

## 快速开始

在仓库根目录执行，仿真依赖 Docker、ROS Noetic、Gazebo Classic 与 PX4 v1.14.4。

### 启动仿真与在线建图

```bash
# 基础高空走廊仿真（4.2 km 多地貌场景）
bash start.sh

# 一键启动：105 m 小城巡航 + Scheme B 定位 + 开放词汇分割 + C++17 实时三维语义融合
bash shfiles/start.sh mission:=small_city_live

# 一键启动：高空走廊巡航 + 实时建图
bash shfiles/start.sh mission:=corridor_live

# 停止仿真容器
bash stop.sh
```

### 手动下发航线与核心单测

```bash
# 向运行中的仿真容器下发高空航线
bash fly.sh

# 定位映射（Stage H1）单测
python3 catkin_ws/src/callis_aerial_georef/scripts/test_aerial_georef.py -v

# C++17 滑动窗口三维语义融合（Stage H2）等价性与吞吐测试
python3 catkin_ws/src/callis_semantic_fusion_3d/scripts/test_aerial_fusion_cpp.py

# 高空 RTK/GNSS 误差模型单测
python3 catkin_ws/src/callis_sim/scripts/test_rtk_gnss_model.py
```

<br/>

## 模块结构

| 目录 | 职责 | 状态 |
| --- | --- | --- |
| [`catkin_ws/src/callis_sim`](catkin_ws/src/callis_sim/README.md) | M400 仿真模型、3.3.3.2 同步传感器套装、高空走廊场景与评测脚本 | Stage H0 完成 |
| [`catkin_ws/src/callis_aerial_georef`](catkin_ws/src/callis_aerial_georef/README.md) | 高空 RTK+IMU 紧耦合定位与局部平面精修（Scheme A/B/C） | Stage H1 完成 |
| [`catkin_ws/src/callis_road_segmentation`](catkin_ws/src/callis_road_segmentation/README.md) | 高空多类道路分割与 `ConvNeXt-CLIP FPN` 开放词汇推理服务 | Stage H2 进行中 |
| [`catkin_ws/src/callis_semantic_fusion_3d`](catkin_ws/src/callis_semantic_fusion_3d/README.md) | C++17 滑动窗口三维语义融合核心与 ROS 实时节点 | Stage H2 完成核心 |
| [`catkin_ws/src/callis_satellite_roads`](catkin_ws/src/callis_satellite_roads/README.md) | 卫星影像 `SAM-Road` 路网提取 | 演进至 10×10 km |
| [`catkin_ws/src/callis_uav_survey`](catkin_ws/src/callis_uav_survey/README.md) | 路网覆盖航线规划与高空自动飞行脚本 | 演进至 10 km 仿地 |
| [`visualization`](visualization/README.md) | VTK / RViz 离线高质量渲染、同视角对比与轨迹可视化 | 统一维护 |
| `callis_map_transport` / `callis_ugv_*` | 空地分块压缩 QoS 回传、车端拼接与 500 m 失星里程计 | Stage H3–H4 待建 |

<br/>

## 分支说明

仓库当前并行维护两条开发线：

- **`high-alt`**（当前分支）：面向 100 m 高空测绘与实装硬件对齐的 v2.0 主线。
- **[`low-alt`](https://github.com/s1nyon/CALLIS/tree/low-alt)**：面向 7 m 近空穿街建图、三维避障与 VLM 主动侦察的并行分支。

<br/>

---

<div align="center">
  <sub>MIT License · Copyright © 2026 s1nyon</sub>
</div>
