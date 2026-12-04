from __future__ import annotations
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
import cv2
import numpy as np

METHODS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")
EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

def source_ids(path, fake):
    parts = path.stem.split("_live_")[0].split("_")
    if len(parts) != (2 if fake else 1) or not all(p.isdigit() for p in parts):
        raise ValueError(f"Unexpected FF++ filename: {path}")
    return tuple(parts)

def assign_splits(items, seed):
    # Connected components keep both endpoints and all derivatives together.
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for ids, _, _ in items:
        for x in ids:
            parent[find(x)] = find(ids[0])
    groups = {}
    for row in items:
        groups.setdefault(find(row[0][0]), []).append(row)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    if len(keys) < 3:
        raise ValueError("Fewer than three independent source groups; cannot split safely")
    n = max(1, round(len(keys)*.15))
    splits = {"test": [], "val": [], "train": []}
    for i, k in enumerate(keys):
        splits["test" if i<n else "val" if i<2*n else "train"].extend(groups[k])
    for name, rows in splits.items():
        if {r[1] for r in rows} != {"real", "fake"}:
            raise ValueError(f"{name} lacks a class; use more independent groups")
    return splits

def aligned_face(frame, detector):
    h,w = frame.shape[:2]
    detector.setInputSize((w,h))
    _, faces = detector.detect(frame)
    if faces is None:
        return None
    face = max(faces, key=lambda f: f[2]*f[3])
    points = face[4:14].reshape(5,2).astype(np.float32)
    target = np.array([[76.5892,103.3926],[147.0636,103.0028],[112.0504,143.4732],[83.0986,184.731],[141.4598,184.4082]], dtype=np.float32)
    # YuNet landmark order: right eye, left eye, nose, right mouth, left mouth.
    matrix, _ = cv2.estimateAffinePartial2D(points, target, method=cv2.LMEDS)
    if matrix is None:
        return None
    return cv2.warpAffine(frame, matrix, (224,224), borderMode=cv2.BORDER_REPLICATE)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--face-model", type=Path, required=True)
    p.add_argument("--frames-per-video", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-videos", type=int, default=0)
    a = p.parse_args()
    if a.frames_per_video < 1 or a.max_videos < 0:
        p.error("Invalid frame/video count")
    if a.output_dir.exists():
        raise FileExistsError("Use a new output directory to avoid stale split contamination")
    items = []
    for label, folder in [("real","original_sequences/youtube/c23/videos")] + [("fake",f"manipulated_sequences/{m}/c23/videos") for m in METHODS]:
        for path in sorted((a.dataset_root/folder).glob("*")):
            if path.suffix.lower() in EXTS:
                items.append((source_ids(path,label=="fake"),label,path))
    splits = assign_splits(items,a.seed)
    detector = cv2.FaceDetectorYN.create(str(a.face_model),"",(320,320),0.8,0.3,5000)
    a.output_dir.mkdir(parents=True)
    manifest = []
    seen = {}
    for split, rows in splits.items():
        random.Random(a.seed).shuffle(rows)
        if a.max_videos:
            # Limit per split after grouping, never before.
            rows = rows[:a.max_videos]
        for ids,label,path in rows:
            for x in ids:
                if seen.setdefault(x,split)!=split:
                    raise RuntimeError("Source leakage")
            relative = path.relative_to(a.dataset_root).as_posix()
            uid = hashlib.sha256(relative.encode()).hexdigest()[:24]
            cap = cv2.VideoCapture(str(path))
            try:
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if total <= 0:
                    continue
                for idx in sorted(set(np.linspace(0,total-1,a.frames_per_video,dtype=int))):
                    cap.set(cv2.CAP_PROP_POS_FRAMES,int(idx))
                    ok, frame = cap.read()
                    if not ok:
                        continue
                    crop = aligned_face(frame,detector)
                    if crop is None:
                        continue
                    dest = a.output_dir/split/label/f"{uid}_{idx:06d}.jpg"
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    if cv2.imwrite(str(dest),crop):
                        manifest.append({"split":split,"label":label,"video":relative,"source_ids":";".join(ids),"frame":dest.relative_to(a.output_dir).as_posix()})
            finally:
                cap.release()
    with (a.output_dir/"manifest.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=["split","label","video","source_ids","frame"])
        writer.writeheader()
        writer.writerows(manifest)
    for split in splits:
        counts = {label:sum(r["split"]==split and r["label"]==label for r in manifest) for label in ("real","fake")}
        print(split,counts)
        if not all(counts.values()):
            raise RuntimeError("Empty class after face extraction")
    (a.output_dir/"preprocessing.json").write_text(json.dumps({"type":"yunet_aligned_224","seed":a.seed,"face_model_sha256":hashlib.sha256(a.face_model.read_bytes()).hexdigest()},indent=2))

if __name__ == "__main__":
    main()
