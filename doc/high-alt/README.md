# CALLIS `high-alt`：百米高空三维语义测绘与空地协同导航（真实项目）

> [!NOTE]
> **研发状态：暂停推进 / 冻结保留（2026-12-10）**  
> 近期开发重心已全面转向 `low-alt` 仓库整理与新研究范式探索。`high-alt` 全部既有源码、仿真配置与 `export_deliverable.py --profile high_alt` 防泄露交付链路保持原样冻结、不做破坏性修改，后续随时可从 Stage H3 恢复推进。

> **Profile 标识**：`high_alt`  
> **依据文档**：[doc/source.pdf](../source.pdf)（《无人机临空三维语义建图—无人车导航系统开发》） · [技术路线图 v2.0](../../CALLIS_V1_V2_TECHNMICAL_ROADMAP.MD)

## 1. 目标硬件与指标基线

- **平台**：DJI Matrice 400 级重型四旋翼（载荷 ≥3 kg、≥100 m AGL、≥10 m/s、≥10 km、<30 min）
- **传感**：≥250 m / 70° 多回波下视激光雷达 + 1024×1024@10 Hz 外同步下视 RGB（HFOV ≥70°、GSD <0.15 m）+ ≥200 Hz IMU + >1 Hz 双天线 RTK/定向 GNSS
- **算力与链路**：DJI 妙算 3（16 GB RAM / 100 TOPS INT8）+ 黑砂 D200 机库 + 汉讯 UHX 自组网（>10 km）

## 2. 专属模块与配置资产

- **仿真模型与外参**：
  - `catkin_ws/src/callis_sim/models/callis_m400/`
  - `catkin_ws/src/callis_sim/config/sensor_frames_high_alt.json`
  - `catkin_ws/src/callis_sim/launch/start_high_alt.launch`
  - 高空场景：`callis_high_alt_corridor.world`、`callis_western_valley.world`、`callis_small_city.world`
- **专属 ROS 包**：
  - `callis_aerial_georef`（Stage H1 已完成：Scheme A 紧耦合 ESKF + Scheme B 门控局部平面精修）
  - 待建：`callis_map_transport`、`callis_ugv_map_server`、`callis_ugv_odometry`（500 m 连续失星 `<0.5 m`）
- **共享包中的高空配置**：
  - `callis_uav_survey/config/callis_m400_*.json`
  - `callis_road_segmentation`（ConvNeXt-CLIP FPN / 高空多地貌 TensorRT）
  - `callis_semantic_fusion_3d`（C++17 滑动窗口稀疏体素引擎）

## 3. 常用启动与交付命令

```bash
# 启动高空仿真（容器：callis-high-alt-sitl）
bash start.sh profile:=high_alt mission:=corridor
bash start.sh profile:=high_alt mission:=western_valley_live
bash start.sh profile:=high_alt mission:=small_city_live

# 导出甲方纯净源码交付包（自动排除大创模块并生成 SHA-256 清单）
python3 scripts/export_deliverable.py --profile high_alt --output deliverables/
```

## 4. 实验产物目录约定

- 仿真记录：`artifacts/sitl/high_alt/<stage>_<scene>_<YYYYMMDD>/`
- 渲染出图：`visualization/rendered/high_alt/<run_id>/`
- 汇总台账：`artifacts/INDEX.md`（由 `python3 scripts/summarize_experiments.py` 自动生成）
