#!/usr/bin/env python3
"""Live OpenVocab-3D Map Server & Interactive Query ROS Node (Callis v2.0).

Publishes:
  - /callis/open_vocab/map_cloud      (sensor_msgs/PointCloud2, latched RGB8 semantic map)
  - /callis/open_vocab/query_cloud    (sensor_msgs/PointCloud2, highlighted 3D query hits)
  - /callis/open_vocab/query_markers  (visualization_msgs/MarkerArray, 3D bounding box + text label)
  - /callis/open_vocab/query_result   (std_msgs/String, JSON localization summary)

Subscribes:
  - /callis/open_vocab/query          (std_msgs/String, free-text or preset open-vocab query)

Works out-of-the-box inside the Callis ROS container using a pre-encoded extensible text
embedding bank (`query_bank.npz`, zero PyTorch needed in container), and automatically uses
live `ClearClipDenseEncoder` whenever `open_clip` is available in PYTHONPATH.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Dict, Optional

import numpy as np
import rospy
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header, String
from visualization_msgs.msg import Marker, MarkerArray

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from open_vocab_index import OpenVocab3DIndex  # noqa: E402


def _pack_xyzrgb_cloud(xyz: np.ndarray, rgb: np.ndarray, stamp: rospy.Time, frame_id: str) -> PointCloud2:
    n = int(xyz.shape[0])
    msg = PointCloud2()
    msg.header = Header(stamp=stamp, frame_id=frame_id)
    msg.height = 1
    msg.width = n
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name="rgb", offset=12, datatype=PointField.FLOAT32, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 16
    msg.row_step = 16 * n
    msg.is_dense = True

    if n == 0:
        msg.data = b""
        return msg

    rgb_u32 = (
        (rgb[:, 0].astype(np.uint32) << np.uint32(16))
        | (rgb[:, 1].astype(np.uint32) << np.uint32(8))
        | rgb[:, 2].astype(np.uint32)
    )
    buf = np.empty((n, 4), dtype=np.float32)
    buf[:, 0:3] = xyz.astype(np.float32)
    buf[:, 3] = rgb_u32.view(np.float32)
    msg.data = np.ascontiguousarray(buf).tobytes()
    return msg


class OpenVocabQueryNode:
    def __init__(self) -> None:
        self.map_frame = str(rospy.get_param("~map_frame", "callis_map"))
        self.map_npz = Path(
            rospy.get_param(
                "~map_npz",
                "/workspace/artifacts/sitl/stage_h2_m400_small_city_20261201/open_vocab_3d_fastsam/open_vocab_map.npz",
            )
        )
        self.query_bank_npz = Path(
            rospy.get_param(
                "~query_bank_npz",
                str(self.map_npz.parent / "query_bank.npz"),
            )
        )
        self.max_map_points = int(rospy.get_param("~max_map_points", 350000))
        self.top_pct = float(rospy.get_param("~top_pct", 97.5))

        self.index = OpenVocab3DIndex(self.map_npz)
        self.query_bank: Dict[str, np.ndarray] = {}
        if self.query_bank_npz.is_file():
            bank = np.load(self.query_bank_npz, allow_pickle=True)
            for q_str, vec in zip(bank["queries"].tolist(), bank["embeddings"]):
                self.query_bank[str(q_str).strip().lower()] = vec.astype(np.float32)

        self.encoder = None
        try:
            road_scripts = Path(__file__).resolve().parents[2] / "callis_road_segmentation" / "scripts"
            sys.path.insert(0, str(road_scripts))
            from open_vocab_encoder import ClearClipDenseEncoder  # type: ignore

            self.encoder = ClearClipDenseEncoder(model_name="ViT-B-16-quickgelu", pretrained="openai")
            rospy.loginfo("open_vocab_query_node: live ClearCLIP text encoder enabled")
        except Exception:
            rospy.loginfo(
                "open_vocab_query_node: using pre-encoded query bank (%d queries)",
                len(self.query_bank),
            )

        self.pub_map = rospy.Publisher("/callis/open_vocab/map_cloud", PointCloud2, queue_size=1, latch=True)
        self.pub_q_cloud = rospy.Publisher("/callis/open_vocab/query_cloud", PointCloud2, queue_size=2, latch=True)
        self.pub_markers = rospy.Publisher("/callis/open_vocab/query_markers", MarkerArray, queue_size=2, latch=True)
        self.pub_result = rospy.Publisher("/callis/open_vocab/query_result", String, queue_size=5, latch=True)

        xyz_s, rgb_s = self.index.sample_map_xyz_rgb(self.max_map_points)
        self.pub_map.publish(_pack_xyzrgb_cloud(xyz_s, rgb_s, rospy.Time.now(), self.map_frame))

        self.sub_query = rospy.Subscriber("/callis/open_vocab/query", String, self._on_query, queue_size=5)
        rospy.loginfo(
            "open_vocab_query_node ready: %d voxels (%d published), %d 3D regions, bank=%d",
            self.index.voxel_count,
            xyz_s.shape[0],
            self.index.region_count,
            len(self.query_bank),
        )

    def _resolve_embedding(self, text: str) -> Optional[np.ndarray]:
        key = text.strip().lower()
        if key in self.query_bank:
            return self.query_bank[key]
        if self.encoder is not None:
            return self.encoder.encode_text_queries([text], use_aerial_templates=True)[0].cpu().numpy()
        # Substring fallback against pre-encoded bank
        for k, vec in self.query_bank.items():
            if key in k or k in key:
                return vec
        return None

    def _on_query(self, msg: String) -> None:
        query_text = msg.data.strip()
        if not query_text:
            return
        vec = self._resolve_embedding(query_text)
        if vec is None:
            out = {"query": query_text, "found": False, "error": "Query not in bank and live CLIP unavailable"}
            self.pub_result.publish(String(data=json.dumps(out)))
            rospy.logwarn("open_vocab_query_node: %s", out["error"])
            return

        res = self.index.query_embedding(vec, query_label=query_text, top_pct=self.top_pct)
        hit_xyz = res.pop("highlight_xyz", np.zeros((0, 3), dtype=np.float32))
        now = rospy.Time.now()

        # Publish bright neon-magenta highlighted hit voxels
        hit_rgb = np.tile(np.array([[255, 64, 180]], dtype=np.uint8), (hit_xyz.shape[0], 1))
        self.pub_q_cloud.publish(_pack_xyzrgb_cloud(hit_xyz, hit_rgb, now, self.map_frame))

        # Publish 3D bounding box + text marker in RViz
        ma = MarkerArray()
        bmin = res["bbox_min_xyz_m"]
        bmax = res["bbox_max_xyz_m"]
        peak = res["peak_xyz_m"]

        box = Marker()
        box.header = Header(stamp=now, frame_id=self.map_frame)
        box.ns = "open_vocab_bbox"
        box.id = 0
        box.type = Marker.CUBE
        box.action = Marker.ADD
        box.pose.position.x = 0.5 * (bmin[0] + bmax[0])
        box.pose.position.y = 0.5 * (bmin[1] + bmax[1])
        box.pose.position.z = 0.5 * (bmin[2] + bmax[2])
        box.pose.orientation.w = 1.0
        box.scale.x = max(2.0, bmax[0] - bmin[0])
        box.scale.y = max(2.0, bmax[1] - bmin[1])
        box.scale.z = max(2.0, bmax[2] - bmin[2])
        box.color.r, box.color.g, box.color.b, box.color.a = 1.0, 0.25, 0.70, 0.28
        ma.markers.append(box)

        lbl = Marker()
        lbl.header = box.header
        lbl.ns = "open_vocab_label"
        lbl.id = 1
        lbl.type = Marker.TEXT_VIEW_FACING
        lbl.action = Marker.ADD
        lbl.pose.position.x = peak[0]
        lbl.pose.position.y = peak[1]
        lbl.pose.position.z = max(peak[2], bmax[2]) + 6.0
        lbl.pose.orientation.w = 1.0
        lbl.scale.z = 4.5
        lbl.color.r, lbl.color.g, lbl.color.b, lbl.color.a = 1.0, 1.0, 1.0, 1.0
        lbl.text = f'"{query_text}" ({res["peak_similarity"]:.2f})'
        ma.markers.append(lbl)

        self.pub_markers.publish(ma)
        self.pub_result.publish(String(data=json.dumps(res)))
        rospy.loginfo(
            'open_vocab_query_node: "%s" -> peak=%s sim=%.3f (%.2f ms)',
            query_text,
            peak,
            res["peak_similarity"],
            res["query_ms"],
        )


def main() -> int:
    rospy.init_node("open_vocab_query_node", anonymous=False)
    OpenVocabQueryNode()
    rospy.spin()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
