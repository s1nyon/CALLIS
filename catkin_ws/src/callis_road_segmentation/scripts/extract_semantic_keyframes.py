#!/usr/bin/env python3
"""Extract one timestamped RGB frame per second from a completed route bag."""

import argparse
import json
from pathlib import Path

import rosbag
from PIL import Image
import io

RGB = "/uav/rgb/image_raw/compressed"
EVENTS = "/callis/mapping/events"
SECOND = 1_000_000_000


def final_leg_end_event(events):
    ends = [(int(name[4:-4]), name) for name in events
            if name.startswith("LEG_") and name.endswith("_END")
            and name[4:-4].isdigit()]
    if not ends:
        raise ValueError("completed route has no LEG_n_END event")
    return max(ends)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--period-seconds", type=float, default=1.0)
    parser.add_argument("--max-image-delta-ms", type=float, default=120.0)
    args = parser.parse_args()
    if not args.bag.is_file() or args.output.exists():
        parser.error("input bag must exist and output directory must be new")
    if args.period_seconds <= 0 or args.max_image_delta_ms <= 0:
        parser.error("period and maximum image delta must be positive")

    events, images = {}, []
    with rosbag.Bag(str(args.bag)) as bag:
        for topic, message, bag_stamp in bag.read_messages(topics=[EVENTS, RGB]):
            if topic == EVENTS:
                event = json.loads(message.data)
                events[event["event"]] = event
            else:
                stamp = message.header.stamp.to_nsec()
                images.append((stamp, bag_stamp.to_nsec(), message))
    for required in ("LEG_1_START", "RECORDING_END"):
        if required not in events:
            parser.error(f"completed route bag is missing {required}")
    try:
        route_end_event = final_leg_end_event(events)
    except ValueError as error:
        parser.error(str(error))
    images.sort(key=lambda entry: entry[0])
    if not images:
        parser.error(f"bag contains no {RGB}")

    start = int(events["LEG_1_START"]["stamp_ns"])
    end = int(events[route_end_event]["stamp_ns"])
    period = int(args.period_seconds * SECOND)
    max_delta = int(args.max_image_delta_ms * 1e6)
    selected = []
    for target in range(start, end + 1, period):
        entry = min(images, key=lambda value: abs(value[0] - target))
        if abs(entry[0] - target) <= max_delta:
            selected.append((target, *entry))

    if len(selected) < 3:
        parser.error(f"only {len(selected)} route frames met the timestamp tolerance")
    args.output.mkdir(parents=True)
    records = []
    for index, (target, stamp, bag_stamp, message) in enumerate(selected, 1):
        name = f"rgb_{stamp:020d}.jpg"
        # Preserve the compressed source bytes. PIL validates that the payload decodes.
        image_bytes = bytes(message.data)
        with Image.open(io.BytesIO(image_bytes)) as image:
            image.verify()
            size = image.size
        (args.output / name).write_bytes(image_bytes)
        records.append({
            "index": index, "target_stamp_ns": target, "rgb_stamp_ns": stamp,
            "bag_record_stamp_ns": bag_stamp, "target_delta_ms": (stamp-target)/1e6,
            "frame_id": message.header.frame_id, "size": list(size), "image": name,
        })
    manifest = {
        "schema_version": 1, "source_bag": str(args.bag),
        "route_start_stamp_ns": start, "route_end_stamp_ns": end,
        "route_end_event": route_end_event,
        "clock": "gazebo_sim_time", "period_seconds": args.period_seconds,
        "max_target_delta_ms": args.max_image_delta_ms,
        "frame_count": len(records), "frames": records,
    }
    (args.output / "frames.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Extracted {len(records)} RGB frames to {args.output}", flush=True)


if __name__ == "__main__":
    main()
