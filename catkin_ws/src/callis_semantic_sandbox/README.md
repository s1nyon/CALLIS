# callis_semantic_sandbox

Fast NumPy + Pillow 3-D semantic sandbox query engine for V2 VLM active reconnaissance.
Provides local 3-D oblique/top-down/layered rendering (`query_3d_view`), exact regional
semantic & low-altitude obstacle cluster statistics (`query_semantic_stats`), and
target-class hotspot clustering (`find_semantic_hotspots`) without ROS or matplotlib dependencies.

## Unit Test

```bash
python3 -m unittest catkin_ws/src/callis_semantic_sandbox/scripts/test_semantic_sandbox.py -v
```
