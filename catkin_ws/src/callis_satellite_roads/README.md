# callis_satellite_roads (V1-01)

Top-down / satellite imagery road network extraction module for Callis.

## Package Layout

- `src/callis_satellite_roads/schema.py` — `GeoTransform`, `RoadNode`, `RoadEdge`, `RoadGraph`, and `ExtractionResult` data contracts.
- `src/callis_satellite_roads/imagery.py` — Satellite RGB image loading, georeferencing sidecars (`.georef.json`), and GSD resampling.
- `src/callis_satellite_roads/extractors/base.py` — Pluggable `BaseRoadExtractor` interface.
- `src/callis_satellite_roads/extractors/sam_road_adapter.py` — `SAMRoadExtractor` running `third_party/sam_road` (`cityscale_vitb_512_e10.ckpt`) on RTX GPU with SHA-256 verification.
- `src/callis_satellite_roads/extractors/visual_baseline.py` — Pure image-based asphalt road baseline for ablation / comparison (never reads `.world` files).
- `src/callis_satellite_roads/graph_builder.py` — Converts native TopoNet edges or road-mask skeletons into a simplified, metric `RoadGraph`.
- `src/callis_satellite_roads/quality_check.py` — Offline evaluation against Gazebo `<road>` ground truth (mIoU and bidirectional centreline error).
- `scripts/capture_gazebo_satellite.py` — Captures a real top-down quasi-orthographic satellite image from a Gazebo world.
- `scripts/extract_road_graph.py` — Thin CLI exporting `road_graph.json`, `road_prob.png`, `road_mask.png`, and optional `quality_report.json`.

## Usage

```bash
# Extract road network using SAM-Road (RTX GPU)
PYTHONPATH="catkin_ws/src/callis_satellite_roads/src:$HOME/.local/share/callis/road-python-cu121:$HOME/.local/share/callis/sam-road-deps:third_party/sam_road:third_party/sam_road/sam" \
python3 catkin_ws/src/callis_satellite_roads/scripts/extract_road_graph.py \
  --image artifacts/sitl/small_city_satellite_20261129/small_city_satellite_256m.png \
  --extractor sam_road \
  --eval-world catkin_ws/src/callis_sim/worlds/callis_small_city.world \
  --output-dir artifacts/sitl/small_city_sam_road_20261129/sam_road_gsd0p5

# Plan multi-intersection UAV coverage route (V1-02)
python3 catkin_ws/src/callis_uav_survey/scripts/plan_network_survey_route.py \
  --road-graph artifacts/sitl/small_city_sam_road_20261129/sam_road_gsd0p5/road_graph.json \
  --output catkin_ws/src/callis_uav_survey/config/callis_7m_small_city_sam_road.json \
  --check-world catkin_ws/src/callis_sim/worlds/callis_small_city.world

# Fly live in Gazebo + RViz
bash shfiles/start.sh live_semantic_mapping:=true \
  survey_route:=catkin_ws/src/callis_uav_survey/config/callis_7m_small_city_sam_road.json
```
