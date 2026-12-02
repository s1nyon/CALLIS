# Callis 仿真底座

负责 Gazebo 场景、无人机和无人车、PX4 SITL 启动、传感器模型和坐标系。传感器安装参数在 `config/sensor_frames.json`，启动脚本将同一配置用于生成 SDF 和发布 TF。静态模拟相机采样工具是 `scripts/capture_static_gazebo_rgb.py`。

从仓库根目录运行 `bash shfiles/start.sh`。实时道路分割演示见 [Callis 小城实时道路分割](../../../doc/callis-live-road-demo.md)。

## MID-360 正装前倾实验

```bash
bash shfiles/start.sh mid360_install:=upright_tilted lidar:=true lidar_timed:=true lio:=true rgb:=true
```

`upright_tilted` 沿机体 +Y 正向旋转 20°，即雷达 +X 朝机头下方。仿真先沿用原安装的雷达原点。若更换支架导致原点移动，在该 profile 中增加实测 `xyz`（米），在 `rpy` 中记录转角（弧度）。启动入口将该 profile 用于 SDF 和 `uav/base_link → uav/lidar_link` 静态 TF。离线评估和 RGB 投影使用相应录包的 TF。

仿真 MID-360 的激光和内置 IMU 共用 `uav/lidar_link`，两者一起随支架转动。FAST-LIO 的雷达–IMU 外参保留单位旋转和零平移。相机安装和内参沿用原配置。机身外观网格包含固定的雷达外观，安装姿态以 SDF 与 TF 为准。

启用 FAST-LIO 时，SITL 先等点云和 IMU 各到一条消息，再等 4 秒仿真时间才启动估计器。可用 `lio_start_delay` 调整，或用 `lio_start_delay:=0` 立即启动以做对照。直接使用建图包的 `fast_lio.launch` 回放录包时，默认立即启动。
