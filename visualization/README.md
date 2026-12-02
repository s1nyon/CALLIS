# Callis Visualization V0.1

Visualization is a small, independent RViz layer for inspecting real Callis geometry, estimates and semantic maps. It owns the RViz display presets, shared runtime settings and replay helper; mapping and fusion algorithms remain in their existing modules.

## Replay the existing 7 m loop

From the repository root, run:

```bash
bash shfiles/visualize.sh --view geometry
bash shfiles/visualize.sh --view top
bash shfiles/visualize.sh --view semantic
```

For a run that contains the new Semantic U-Net v1 map, pass its bag; the semantic PLY resolver selects `semantic_fusion/unet_v1_3d/semantic_unet_v1.ply` when no legacy binary map exists. The default `--semantic-scheme auto` reads the PLY schema comment and selects the matching color table. Select `--semantic-scheme legacy_binary` or `--semantic-scheme callis_semantic_classes_v1` explicitly when needed. The binary ID `2=non-road` and multi-class ID `2=building` therefore never share a palette.

Example:

```bash
bash shfiles/visualize.sh --view geometry --bag artifacts/sitl/<run>/flight.bag --rate 3
bash shfiles/visualize.sh --view semantic --bag artifacts/sitl/<run>/flight.bag \
  --semantic-ply artifacts/sitl/<run>/semantic_fusion/unet_v1_3d/semantic_unet_v1.ply \
  --semantic-scheme callis_semantic_classes_v1
```

The default input is `artifacts/sitl/callis_low_altitude_7m_loop_20261126_115038/flight.bag`. The script opens an isolated ROS master on port 11312, replays the `LEG_1_START` through `LEG_4_END` interval with a 0.5 s guard on each end, and opens RViz. The helper filters map scans and the path to the route events. In the default `live` map mode, it accumulates each `/cloud_registered` scan into a 5 cm voxel map and republishes the growing cloud up to 4 Hz. RViz starts with the first accepted scan; the map grows as the UAV route is replayed. It does not launch Gazebo. Close RViz or press Ctrl-C to stop the helper and bag player.

Use `--map-mode final` to load the saved geometry PLY as a completed map for side-by-side inspection. `--rate N` changes playback speed; it does not change the maximum map publication rate. Close RViz or press Ctrl-C to stop the helper and bag player.

Use `--bag PATH` to choose another recording. In `live` mode, geometry comes from `/cloud_registered`; a geometry PLY is only required for `--map-mode final`. Unless overridden with `--geometry-ply` and `--semantic-ply`, PLYs are resolved relative to the bag directory using the experiment's `geometry_export/` and `semantic_fusion/default_comparison/` layout. `CALLIS_VIZ_ROS_PORT` selects another isolated ROS master port. Each invocation records config copies and logs in `artifacts/visualization/<timestamp>_visualization_v0_1/` or the directory passed with `--output-dir`.

## Views and display conventions

- `geometry.rviz` shows the progressively accumulated FAST-LIO geometry, its estimated route, the route start and the current estimated pose. Height is colored along world Z with RViz's native rainbow scale and a fixed `-0.25–32.5 m` range. A local `/cloud_registered` display is available but disabled by default.
- `geometry_top_view.rviz` uses the same data with a global top view.
- `semantic.rviz` shows the saved offline 3-D fusion map and the estimated route. Class IDs, names and RGB colors are configured independently in `config/visualization.yaml`. The existing PLY uses unknown (`0`), road (`1`) and non-road (`2`); adding classes means adding ID/name/RGB entries, not changing the RViz publisher. The PointCloud2 keeps the numeric class in a `uint32 label` field and includes packed `rgb` for RViz's RGB8 transformer. Unconfigured IDs keep their numeric value and use the configured fallback color.
- Semantic label colors and marker RGB values live in `config/visualization.yaml`; legacy binary and Callis Semantic Classes v1 use separate semantic schemes. The RViz path and background colors use the same palette. The background is `#262B30`, the FAST-LIO route is `#329BFF`, and the current pose marker is `#E4E9EF`.

### Live semantic mapping view

`live_semantic_mapping.rviz` is the live counterpart for `bash shfiles/start.sh live_semantic_mapping:=true`. Its fixed frame is the level `callis_map` frame; a latched `/tf_static` `callis_map -> camera_init` from `live_semantic_fusion.py` removes the 20 deg `upright_tilted` MID-360 mount tilt while live topics stay in the truth-free FAST-LIO `camera_init` frame. Its dark background matches `semantic.rviz`. It enables the 5 m ground grid, the growing RGB8 map on `/callis/live/semantic_map`, the cyan `/cloud_registered` scan, the FAST-LIO path on `/callis/live/trajectory`, the current pose on `/callis/live/uav_pose`, and the online U-Net camera overlay on `/uav/semantic_segmentation/overlay`. The orbit camera starts obliquely over the 100 m corridor (`+X`, 55 m distance) so the map grows across the viewport. See [the live semantic mapping demo](../doc/callis-live-semantic-mapping-demo.md) for launch and troubleshooting details.

All map data comes from the selected bag's existing FAST-LIO output and adjacent exports. The helper derives one route-start static transform from the same recorded anchor used by this experiment's geometry PLY, then leaves all streamed FAST-LIO poses and orientations unchanged. It does not publish a Gazebo truth path. `/Odometry` messages are filtered to the route event interval; a replay time reset clears the old path.

Semantic display consumes the selected offline fusion PLY; it is not a live semantic node. The label file retains unknown geometry and does not draw unobserved regions. Geometry grows during rosbag replay; the offline semantic result is published as a completed map.

## Inputs and ROS interfaces

`visualization/config/visualization.yaml` holds frame and topic names. The replay helper publishes:

| Topic | Message | Source |
| --- | --- | --- |
| `/callis/visualization/geometry_map` | `sensor_msgs/PointCloud2` | FAST-LIO `/cloud_registered`, saved and voxelized in the experiment export |
| `/callis/visualization/semantic_map` | `sensor_msgs/PointCloud2` | Offline FAST-LIO geometry plus existing RGB mask fusion PLY |
| `/callis/visualization/estimated_path` | `nav_msgs/Path` | FAST-LIO `/Odometry`, route event interval only |
| `/callis/visualization/current_pose` | `visualization_msgs/Marker` | Latest in-range FAST-LIO `/Odometry` pose |
| `/callis/visualization/start_marker` | `visualization_msgs/Marker` | First in-range FAST-LIO `/Odometry` pose |
| `/tf_static` | `tf2_msgs/TFMessage` | One fixed route-start transform that puts the FAST-LIO frame in the saved map frame |

The current experiment records `/cloud_registered` and `/Odometry` in the `camera_init` estimate frame. Each accepted geometry scan is transformed by the same single route-start alignment used by the PLY export and inserted into a 5 cm voxel index in `callis_map`. `/callis/visualization/map_scan_count` and `/callis/visualization/map_point_count` expose replay progress. The helper filters scans to the configured route event interval. The semantic PLY uses the same `callis_map` frame; its label code is retained in the published `label` field. The `/gazebo/link_states` data is used only to reproduce that recorded coordinate-frame anchor; it is not used to synthesize the displayed trajectory. The blue path is estimated FAST-LIO odometry.

For future multi-class fusion, provide labels as the configured `label` property in the semantic PLY or publish the same `PointCloud2` schema (`x/y/z`, `uint32 label`, packed `rgb`) to the semantic display topic. The semantic stream should be the sole producer on that topic when replacing the offline PLY publisher. The current experiment has no per-scan semantic labels, so its semantic view remains the saved offline fusion result while geometry grows during replay.

## Offline 3D rendering

`visualization/scripts/render_common.py` is the shared, ROS-free renderer layer. It loads the canonical class palette from `catkin_ws/src/callis_road_segmentation/config/semantic_classes_v1.json`, validates it against `config/visualization.yaml` (`semantic_schemes.callis_semantic_classes_v1`), and provides PLY/NPZ parsing, trajectory CSV parsing, deterministic sampling, Agg output and camera presets `oblique` (elev 28, azim -58), `corridor` (31, -60) and `topdown` (90, -90). The RViz replay helper `rviz_map_server.py` and `shfiles/visualize.sh` are unchanged; the new `render:` block in `visualization.yaml` is ignored by the RViz path.

All new renderers draw only actual map points. They do not interpolate, fill holes or drop `Unknown`; estimates are solid and optional truth QA trajectories are dashed. Outputs should go under `visualization/rendered/` (or another new directory), never into an existing experiment directory.

### Full semantic or geometry map

```bash
RUN=artifacts/sitl/callis_7m_100m_loop_20261126_170832
python3 visualization/scripts/render_semantic_map.py \
  --semantic-npz "$RUN/semantic_fusion/unet_v1_3d/semantic_unet_v1.npz" \
  --trajectory-csv "$RUN/logs/fast_lio_trajectory_errors.csv" \
  --trajectory-label "FAST-LIO 100 m" \
  --view both \
  --output-dir visualization/rendered/100m_semantic

python3 visualization/scripts/render_semantic_map.py \
  --geometry-ply "$RUN/geometry_export/fast_lio_registered.ply" \
  --trajectory-csv "$RUN/logs/fast_lio_trajectory_errors.csv" \
  --view oblique \
  --output-dir visualization/rendered/100m_geometry
```

`--view oblique|topdown|both`, `--elev`, `--azim`, `--sample` and `--title` override the defaults. The semantic renderer also accepts `--semantic-ply`; the geometry renderer accepts `--geometry-npz`. Use `--truth-csv` (and optional `--truth-label`) to add dashed Gazebo-truth QA trajectories.

### Local corridor crop

```bash
python3 visualization/scripts/render_semantic_route_crop.py \
  --semantic-npz "$RUN/semantic_fusion/unet_v1_3d/semantic_unet_v1.npz" \
  --trajectory-csv "$RUN/logs/fast_lio_trajectory_errors.csv" \
  --bounds 0 55 -6 8 -0.5 10 \
  --title "100 m route corridor" \
  --output visualization/rendered/100m_route_crop.png
```

If `--bounds` is omitted, the crop is inferred from the map and trajectories with `--margin-x`, `--margin-y`, `--z-min` and `--z-max`.

### Geometry comparison

```bash
python3 visualization/scripts/render_geometry_comparison.py \
  --group "100m-baseline:$RUN/geometry_export/fast_lio_registered.ply:$RUN/logs/fast_lio_trajectory_errors.csv" \
  --group "100m-plus-62m:$RUN/semantic_fusion/merged_100m_62m/semantic_incremental_merged.ply:$RUN/logs/fast_lio_trajectory_errors.csv" \
  --view both \
  --output-dir visualization/rendered/geometry_100m_vs_merged
```

`--group` is repeatable `LABEL:PLY:TRAJECTORY`; the trajectory may be omitted or `-`. All panels share world bounds, camera and Z colour scale, so coverage gaps remain visible.

### Semantic before/after comparison

```bash
python3 visualization/scripts/render_semantic_comparison.py \
  --before-npz "$RUN/semantic_fusion/unet_v1_3d/semantic_unet_v1.npz" \
  --after-npz "$RUN/semantic_fusion/merged_100m_62m/semantic_incremental_merged.npz" \
  --before-label "100 m baseline" \
  --after-label "100 m + 62 m merged" \
  --trajectory-before "$RUN/logs/fast_lio_trajectory_errors.csv" \
  --view both \
  --output-dir visualization/rendered/semantic_100m_vs_merged
```

This entry emits `semantic_before_after_oblique.png`, `semantic_before_after_topdown.png`, `unknown_spatial_before_after.png` and `coverage_before_after.png`, plus `render_manifest.json`. Coverage uses all voxels; `--sample` only limits the display sample.

### High-definition GPU 3D renderer (VTK 9 + 3D Sky-AO)

`visualization/scripts/render_semantic_hd.py` uses the system VTK 9 OpenGL offscreen pipeline (`vtkPointGaussianMapper` + 4x MSAA/FXAA + 3D Sky-View Ambient Occlusion & directional sun relief + `vtkTubeFilter` 3D trajectories) to render 100% of real map voxels (millions of points in a few seconds on GPU) in both `dark` and publication `light` themes:

```bash
python3 visualization/scripts/render_semantic_hd.py \
  --semantic-npz artifacts/sitl/full_city_precision_v5b_20261129/final_semantic_map.npz \
  --trajectory-csv artifacts/sitl/full_city_precision_v5b_20261129/logs/trajectory_v5b.csv \
  --trajectory-label "LIO+GNSS Trajectory" \
  --views oblique hero closeup topdown \
  --theme dark \
  --title "Callis v5b Full-City 3D Semantic Map" \
  --output-dir visualization/rendered/v5b_hd_showcase
```

Pass `--theme light` for paper-ready white-background renders, `--style holo` for EPIC/FUEL-style holographic additive Gaussian splatting on pure black (with glowing bead trajectories and warm-orange→emerald→violet elevation ramp for `--geometry-npz`/`--geometry-ply`), `--camera-manifest <manifest.json>` + `--z-range <min> <max>` for exact matched-camera before/after comparisons, `--edl` to add screen-space VTK Eye-Dome Lighting, or `--compare-baseline <png>` to generate a side-by-side comparison against a baseline render.

To capture aligned Gazebo ground-truth snapshots (`gazebo_hero.png`, `gazebo_closeup.png`, `gazebo_topdown.png`) matching a render manifest, run `visualization/scripts/capture_gazebo_views.py` inside the Callis ROS container (`docker compose -f docker/compose.yaml run --rm dev`).

## Development notes

No Catkin package is needed. The helper uses ROS Noetic Python messages, NumPy, rosbag and the system RViz. No third-party visualization code is copied. The visual style takes broad inspiration from the RViz point-cloud presentation in [EPIC](https://github.com/Robotics-STAR-Lab/EPIC), [FALCON](https://github.com/HKUST-Aerial-Robotics/FALCON) and [C2-Explorer](https://github.com/Robotics-STAR-Lab/C2-Explorer), without porting their planner or exploration implementations.
