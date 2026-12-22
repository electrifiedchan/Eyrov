"""Render annotated demo videos and a screenshot board for the README and the walkthrough video.

Outputs: reports/demo/<name>.mp4, reports/demo/<name>.csv, reports/figures/demo_board.jpg
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evora import ROOT  # noqa: E402
from evora.video import VideoAnalyzer, run  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT = ROOT / "reports" / "demo"
CLIPS = [
    # name, path, credit, used in training?
    ("railway", RAW / "youtube" / "yt_1slth4Y1mUw.mp4", "Video: Jomy Pullokaran's World, CC BY", "never seen"),
    ("crossing", RAW / "stock" / "standing" / "commons_People_waiting_to_cross_the_street_crop_t0-8.mp4",
     "Video: Amada44, CC BY-SA 3.0, Wikimedia Commons", "never seen"),
    ("sands", RAW / "stock" / "walking" / "commons_Walking_in_the_sands.webm",
     "Video: sgu18ify, CC BY 3.0, Wikimedia Commons", "never seen"),
    ("kobuleti", RAW / "stock" / "walking" / "commons_Kobuleti2025ispani-walking_t9-33.mp4",
     "Video: Vitaly Zdanevich, CC BY 4.0, Wikimedia Commons", "never seen"),
    ("promenade", RAW / "youtube" / "yt_3FXUw98rrUY.mp4", "Video: Brollstock.com, CC BY", "motion model saw it"),
]


def board(paths_and_titles, out: Path, per_clip: int = 3, w: int = 360) -> None:
    rows = []
    for path, title in paths_and_titles:
        cap = cv2.VideoCapture(str(path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        tiles = []
        for f in np.linspace(0.2 * n, 0.85 * n, per_clip).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
            ok, img = cap.read()
            if not ok:
                img = np.zeros((480, 640, 3), np.uint8)
            img = cv2.resize(img, (w, int(w * img.shape[0] / img.shape[1])))
            tiles.append(img)
        cap.release()
        h = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 4, cv2.BORDER_CONSTANT) for t in tiles]
        row = np.hstack(tiles)
        bar = np.zeros((30, row.shape[1], 3), np.uint8)
        cv2.putText(bar, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        rows.append(np.vstack([bar, row]))
    width = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 4, 0, width - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(rows))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    va = VideoAnalyzer()
    made = []
    for i, (name, path, credit, seen) in enumerate(CLIPS, 1):
        if not path.exists():
            tqdm.write(f"  skip {name}: {path} not found")
            continue
        stats = run(str(path), save=str(OUT / f"{name}.mp4"), csv_path=str(OUT / f"{name}.csv"), note=credit,
                    analyzer=va, progress=f"Clip {i}/{len(CLIPS)} {name}")
        tqdm.write(f"  => {name}: {stats['frames']} frames at {stats['processing_fps']} FPS")
        made.append((OUT / f"{name}.mp4", f"{name}  ({seen})"))
    board(made, ROOT / "reports" / "figures" / "demo_board.jpg")
    print(f"Saved {len(made)} videos to {OUT} and the board to reports/figures/demo_board.jpg")


if __name__ == "__main__":
    main()
