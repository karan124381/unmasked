from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frames-per-video", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-per-class", type=int, default=400)
    return parser.parse_args()


def get_videos(folder: Path):
    if not folder.exists():
        return []
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    )


def extract_frames(video: Path, destination: Path, count: int):
    capture = cv2.VideoCapture(str(video))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        capture.release()
        return 0

    indices = [
        round(index * (frame_count - 1) / max(1, count - 1))
        for index in range(count)
    ]
    written = 0
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        success, frame = capture.read()
        if not success:
            continue
        destination.mkdir(parents=True, exist_ok=True)
        output = destination / f"{video.stem}_{index:06d}.jpg"
        if cv2.imwrite(str(output), frame):
            written += 1
    capture.release()
    return written


def main():
    args = parse_args()
    randomizer = random.Random(args.seed)

    real = get_videos(args.dataset_root / "YouTube-real")
    real += get_videos(args.dataset_root / "Celeb-real")
    fake = get_videos(args.dataset_root / "Celeb-Youtube-fake")

    randomizer.shuffle(real)
    randomizer.shuffle(fake)
    real = real[: args.max_per_class]
    fake = fake[: args.max_per_class]

    if len(real) < 180 or len(fake) < 180:
        raise SystemExit(
            f"Need at least 180 videos per class for a 120/60 val/test split; found real={len(real)}, fake={len(fake)}"
        )

    real_by_split = {"train": real[:-120], "val": real[-120:-60], "test": real[-60:]}
    fake_by_split = {"train": fake[:-120], "val": fake[-120:-60], "test": fake[-60:]}

    for split in ("train", "val", "test"):
        counts = {"real": 0, "fake": 0}
        for label, videos in (("real", real_by_split[split]), ("fake", fake_by_split[split])):
            for video in videos:
                counts[label] += extract_frames(
                    video,
                    args.output_dir / split / label,
                    args.frames_per_video,
                )
        print(f"{split}: {counts}")

    print(f"Prepared frames under {args.output_dir}")


if __name__ == "__main__":
    main()
