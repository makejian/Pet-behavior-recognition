from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from tqdm import tqdm


def extract_video_frames(video_path: Path, output_dir: Path, sample_fps: float) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if src_fps <= 0:
        src_fps = 30.0

    if sample_fps <= 0 or sample_fps >= src_fps:
        frame_step = 1
    else:
        frame_step = max(1, int(round(src_fps / sample_fps)))

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    saved = 0
    idx = 0

    output_dir.mkdir(parents=True, exist_ok=True)

    for _ in tqdm(range(frame_count), desc=f"Extract {video_path.name}"):
        ok, frame = cap.read()
        if not ok:
            break
        if idx % frame_step == 0:
            out_name = f"{video_path.stem}_{idx:08d}.jpg"
            cv2.imwrite(str(output_dir / out_name), frame)
            saved += 1
        idx += 1

    cap.release()
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frames from raw cat videos.")
    parser.add_argument("--video_dir", required=True, help="Directory containing raw videos")
    parser.add_argument("--output_dir", default="data/raw_frames", help="Frame output directory")
    parser.add_argument("--sample_fps", type=float, default=5.0, help="Sampling fps per video")
    args = parser.parse_args()

    video_dir = Path(args.video_dir)
    output_dir = Path(args.output_dir)

    video_exts = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
    videos = [p for p in video_dir.rglob("*") if p.suffix.lower() in video_exts]

    if not videos:
        raise FileNotFoundError(f"No videos found in: {video_dir}")

    total = 0
    for video in videos:
        total += extract_video_frames(video, output_dir, args.sample_fps)

    print(f"Done. Saved {total} frames to {output_dir}")


if __name__ == "__main__":
    main()
