#!/usr/bin/env python3
"""Create a leakage-checked, run-separated split for Callis semantic U-Net."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()


def ranges(values):
    selected=set()
    for text in values:
        if "-" in text:
            a,b=map(int,text.split("-",1));selected.update(range(a,b+1))
        else:selected.add(int(text))
    return selected


def read_records(path,run_id):
    manifest_path=Path(path)/"manifest.json";manifest=json.loads(manifest_path.read_text())
    records=[]
    for row in manifest["frames"]:
        records.append({
            "run_id":run_id,"index":int(row["index"]),"rgb_stamp_ns":int(row["rgb_stamp_ns"]),
            "image":str(Path(row["source_image"]).resolve()),"image_sha256":row["source_image_sha256"],
            "mask":str((Path(path)/row["mask"]).resolve()),"mask_sha256":row["mask_sha256"],
            "class_pixels":{int(k):int(v) for k,v in row["class_pixels"].items()},
            "pose_bracket_ns":row["truth_bracket_ns"],"truth_gap_ms":float(row["truth_gap_ms"]),
        })
    return manifest_path,records


def summarize(records,classes):
    totals=defaultdict(int);frames=defaultdict(int);class_frames=defaultdict(int)
    for row in records:
        frames[row["run_id"]]+=1
        for cid in classes:
            n=row["class_pixels"].get(cid,0);totals[cid]+=n
            if n:class_frames[cid]+=1
    total=sum(totals.values())
    return {"frame_count":len(records),"frames_by_run":dict(frames),
            "pixel_count_by_semantic_id":{str(k):v for k,v in sorted(totals.items())},
            "pixel_fraction_by_semantic_id":{str(k):v/total for k,v in sorted(totals.items())} if total else {},
            "frames_with_class_by_semantic_id":{str(k):v for k,v in sorted(class_frames.items())}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-source",type=Path,required=True)
    p.add_argument("--test-source",type=Path,required=True)
    p.add_argument("--classes",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():p.error(f"refusing to overwrite {args.output}")
    cfg=json.loads(args.classes.read_text())
    train_ids={int(c["id"]) for c in cfg["classes"] if c.get("trainable")}
    train_manifest,train_all=read_records(args.train_source,"loop_7m")
    test_manifest,test_all=read_records(args.test_source,"line_10m")
    train_idx=ranges(["1-24","36-58"])
    val_idx=ranges(["27-33","61-69"])
    buffer_idx=ranges(["25-26","34-35","59-60"])
    all_idx={r["index"] for r in train_all}
    if train_idx|val_idx|buffer_idx != all_idx:
        raise ValueError(f"7m split does not cover source exactly: missing={sorted(all_idx-(train_idx|val_idx|buffer_idx))}; extra={sorted((train_idx|val_idx|buffer_idx)-all_idx)}")
    if train_idx&val_idx or train_idx&buffer_idx or val_idx&buffer_idx:
        raise ValueError("train, validation and temporal buffer overlap")
    if any(abs(a-b)==1 for a in train_idx for b in val_idx):
        raise ValueError("adjacent 7m frames leak across train/validation")
    by_index={r["index"]:r for r in train_all}
    splits={"train":[by_index[i] for i in sorted(train_idx)],"validation":[by_index[i] for i in sorted(val_idx)],"test":test_all}
    seen={}
    for split,rows in splits.items():
        for row in rows:
            key=row["image_sha256"]
            if key in seen:raise ValueError(f"duplicate RGB content in {seen[key]} and {split}: {row['image']}")
            seen[key]=split
    for cid in train_ids:
        if not any(row["class_pixels"].get(cid,0)>0 for row in splits["train"]):
            raise ValueError(f"trainable class {cid} has no training pixels")
        if not any(row["class_pixels"].get(cid,0)>0 for row in splits["validation"]):
            raise ValueError(f"trainable class {cid} has no validation pixels")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    counts={name:summarize(rows,{int(c["id"]) for c in cfg["classes"]}|{255}) for name,rows in splits.items()}
    document={"schema_version":1,"dataset_version":"gazebo_semantic_renderer_v2","random_seed":42,
      "split_policy":"Route-segment blocks for train/validation with 2-frame temporal buffers; independent 10m flight sequence held out for test. No RGB hash duplicates.",
      "source_manifests":{"loop_7m":{"path":str(train_manifest.resolve()),"sha256":sha256(train_manifest)},"line_10m":{"path":str(test_manifest.resolve()),"sha256":sha256(test_manifest)},"class_config":{"path":str(args.classes.resolve()),"sha256":sha256(args.classes)}},
      "camera_info_by_run":{"loop_7m":json.loads(train_manifest.read_text())["camera_info"],"line_10m":json.loads(test_manifest.read_text())["camera_info"]},
      "heldout_test_run":"line_10m (independent rosbag sequence)","temporal_buffer_7m_indices":sorted(buffer_idx),
      "split_counts":counts,"splits":{k:[{**r,"class_pixels":{str(a):b for a,b in r["class_pixels"].items()}} for r in v] for k,v in splits.items()}}
    args.output.write_text(json.dumps(document,indent=2)+"\n")
    print(json.dumps({"output":str(args.output.resolve()),"split_counts":counts,"trainable_semantic_ids":sorted(train_ids)},indent=2))


if __name__=="__main__":main()
