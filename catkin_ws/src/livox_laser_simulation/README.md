# MID-360 Gazebo plugin source

The plugin and scan pattern are based on `qiurongcan/Mid360_imu_sim`, branch
`PointCloud2_1`, commit `886fda65176698dd5682558b1128dca638974b0e`. That branch
publishes `sensor_msgs/PointCloud2` and is licensed under MIT; its license is
included in this directory. The scan file used by the CALLIS SDF is installed
at `callis_sim/models/callis/lidar/mid360.csv` so the renderer can provide an
absolute container path.

CALLIS keeps the small ODE ray plugin and CSV parser, drops unrelated sensor
models and demos, explicitly links Gazebo Classic's `RayPlugin`, and sets the
ROS point-cloud frame from the SDF `frameName` field. It filters returns using
the configured maximum range and writes no-return points as NaN. The sensor
plugin is built in the same Noetic container as Gazebo Classic to keep the
Gazebo ABI aligned.
