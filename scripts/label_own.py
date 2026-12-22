"""Label your own fixed-camera recordings automatically, second by second.

The camera must not move. A person is labelled from how they move through the frame:
    walking   their hips travel across the frame, or they grow/shrink quickly (toward/away)
    standing  they stay at the same place and size
    unsure    in between (turning around, stopping, starting) - left out of training

Writes data/raw/own/<clip>_labels.json (segments) and reports/figures/own_<clip>_labels.png
(a timeline plus one frame per second with its label) so the labels can be checked by eye.

Usage:  python scripts/label_own.py data/raw/own/own_2.mp4
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eyrov import ROOT  # noqa: E402
from eyrov.pose import L_HIP, L_SHO, R_HIP, R_SHO, load_pose_model, result_to_people  # noqa: E402

HALF_WIN_S = 0.5            # movement is measured over +/- 0.5 s around each frame
MOVE_SCALE, MOVE_X = 0.10, 0.6    # walking: log-size change per second, or torso lengths per second
STILL_SCALE, STILL_X = 0.04, 0.2  # standing: both below these
MIN_SEGMENT_S = 1.0


def track(video: Path):
    model = load_pose_model()
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    t, x, torso = [], [], []
    for i in tqdm(range(n), desc=f"Tracking {video.name}", unit="frame"):
        ok, frame = cap.read()
        if not ok:
            break
        people = result_to_people(model.predict(frame, imgsz=640, conf=0.25, verbose=False)[0])
        if not people:
            continue
        k = people[0].kpts
        hip = (k[L_HIP, :2] + k[R_HIP, :2]) / 2
        t.append(i / fps)
        x.append(hip[0])
        torso.append(np.linalg.norm((k[L_SHO, :2] + k[R_SHO, :2]) / 2 - hip))
    cap.release()
    return np.array(t), np.array(x), np.array(torso), fps


def frame_labels(t, x, torso):
    """Per-frame label from movement measured with a straight-line fit over +/- HALF_WIN_S."""
    labels = []
    for i, ti in enumerate(t):
        sel = np.abs(t - ti) <= HALF_WIN_S
        if sel.sum() < 10:
            labels.append("unsure")
            continue
        tt = t[sel] - ti
        scale = abs(np.polyfit(tt, np.log(torso[sel] + 1e-6), 1)[0])
        vx = abs(np.polyfit(tt, x[sel], 1)[0]) / np.median(torso[sel])
        if scale >= MOVE_SCALE or vx >= MOVE_X:
            labels.append("walking")
        elif scale <= STILL_SCALE and vx <= STILL_X:
            labels.append("standing")
        else:
            labels.append("unsure")
    return labels


def segments(t, labels):
    segs, start = [], 0
    for i in range(1, len(t) + 1):
        if i == len(t) or labels[i] != labels[start]:
            if labels[start] != "unsure" and t[i - 1] - t[start] >= MIN_SEGMENT_S:
                segs.append([round(float(t[start]), 2), round(float(t[i - 1]), 2), labels[start]])
            start = i
    return segs


def figure(video: Path, t, x, torso, segs, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colour = {"walking": "#9be3a8", "standing": "#ffcf8f"}
    fig, ax = plt.subplots(2, 1, figsize=(15, 4.5), sharex=True)
    ax[0].plot(t, torso, lw=1, c="k")
    ax[0].set_ylabel("size in frame\n(bigger = closer)")
    ax[1].plot(t, x, lw=1, c="k")
    ax[1].set_ylabel("left-right\nposition")
    ax[1].set_xlabel("time (s)")
    for a in ax:
        for s0, s1, lab in segs:
            a.axvspan(s0, s1, color=colour[lab], zorder=0)
        a.set_xticks(range(0, int(t[-1]) + 2, 2))
        a.grid(alpha=0.3)
    ax[0].set_title("Auto labels:  green = walking,  orange = standing,  white = unsure (not used)")
    plt.tight_layout()
    timeline = out.with_name(out.stem + "_timeline.png")
    plt.savefig(timeline, dpi=90)
    plt.close()

    # one frame per second, coloured by label
    cap = cv2.VideoCapture(str(video))
    tiles = []
    for sec in range(int(t[-1]) + 1):
        lab = next((s[2] for s in segs if s[0] <= sec + 0.5 <= s[1]), "unsure")
        cap.set(cv2.CAP_PROP_POS_MSEC, (sec + 0.5) * 1000)
        ok, f = cap.read()
        if not ok:
            continue
        f = cv2.resize(f, (120, int(120 * f.shape[0] / f.shape[1])))
        c = {"walking": (60, 200, 60), "standing": (0, 165, 255), "unsure": (128, 128, 128)}[lab]
        cv2.rectangle(f, (0, 0), (f.shape[1] - 1, f.shape[0] - 1), c, 4)
        cv2.rectangle(f, (0, 0), (f.shape[1], 16), c, -1)
        cv2.putText(f, f"{sec + 0.5:.1f}s {lab[:5]}", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1)
        tiles.append(f)
    cap.release()
    cols = 15
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(out), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))
    return timeline


def main() -> None:
    video = Path(sys.argv[1])
    t, x, torso, _ = track(video)
    labels = frame_labels(t, x, torso)
    segs = segments(t, labels)
    out_json = video.with_name(video.stem + "_labels.json")
    out_json.write_text(json.dumps({"video": video.name, "segments": segs,
                                    "rule": {"move_scale": MOVE_SCALE, "move_x": MOVE_X, "still_scale": STILL_SCALE,
                                             "still_x": STILL_X, "half_window_s": HALF_WIN_S}}, indent=1))
    fig = ROOT / "reports" / "figures" / f"own_{video.stem}_labels.jpg"
    fig.parent.mkdir(parents=True, exist_ok=True)
    timeline = figure(video, t, x, torso, segs, fig)
    for lab in ("walking", "standing"):
        tot = sum(s[1] - s[0] for s in segs if s[2] == lab)
        print(f"  {lab}: {tot:.1f} s in {sum(s[2] == lab for s in segs)} segments")
    print(f"  segments: {segs}")
    print(f"  check: {fig} and {timeline}")


if __name__ == "__main__":
    main()
