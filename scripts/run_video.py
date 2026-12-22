"""Run Standing/Walking inference on a video stream.

Examples
  python scripts/run_video.py --source 0 --show                         # laptop webcam
  python scripts/run_video.py --source clip.mp4 --save out.mp4          # video file
  python scripts/run_video.py --source "https://youtu.be/..." --save out.mp4
  python scripts/run_video.py --source "https://www.youtube.com/live/..." --show --imgsz 960 --max-height 1080
  python scripts/run_video.py --source rtsp://user:pass@camera/stream --show

Ablations (used in evaluation):  --no-motion  --no-image  --no-smooth
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eyrov.video import run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="webcam index, file path, RTSP/HTTP URL, or YouTube URL")
    ap.add_argument("--save", help="write annotated MP4 here")
    ap.add_argument("--csv", help="write per-frame, per-person predictions here")
    ap.add_argument("--show", action="store_true", help="show a live window (press q to quit)")
    ap.add_argument("--max-seconds", type=float, help="stop after this many seconds of video")
    ap.add_argument("--imgsz", type=int, default=640, help="detector input size; larger finds smaller people")
    ap.add_argument("--max-height", type=int, default=720, help="highest stream resolution to request")
    ap.add_argument("--note", default="", help="text shown at the bottom of the frame (e.g. a credit)")
    ap.add_argument("--pose-model", default="yolo26n-pose",
                    help="person/pose detector: yolo26n-pose (fast) or yolo26s-pose (finds more small people)")
    ap.add_argument("--conf", type=float, default=0.25, help="detector confidence cut-off; lower finds more people")
    ap.add_argument("--fusion", default="motion_first", choices=["motion_first", "equal"],
                    help="motion_first: leg movement decides once available; equal: photo and motion vote equally")
    ap.add_argument("--no-image", action="store_true")
    ap.add_argument("--no-motion", action="store_true")
    ap.add_argument("--no-smooth", action="store_true")
    a = ap.parse_args()
    stats = run(a.source, save=a.save, show=a.show, max_seconds=a.max_seconds, imgsz=a.imgsz,
                max_height=a.max_height, csv_path=a.csv, note=a.note,
                use_image=not a.no_image, use_motion=not a.no_motion, smooth=not a.no_smooth,
                pose_model=a.pose_model, conf=a.conf, fusion=a.fusion,
                progress=None if a.show else f"Processing ({a.fusion})")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
