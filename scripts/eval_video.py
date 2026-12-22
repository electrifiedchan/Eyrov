"""Evaluate single-frame vs video inference on the out-of-domain Wikimedia Commons clips.

Each clip has one label (standing or walking) for its subject(s). We run the full video pipeline,
keep the subject tracks (visible in at least 60% of frames, as in the dataset build), and score
every frame of every subject track with each signal:

    image_only   pose MLP on that frame alone (what a single-image classifier does)
    motion_only  motion model on the last ~1 s of that person's keypoints
    fused        average log-odds of the two
    final        fused + temporal smoothing + hysteresis (what the demo shows)

Clips are weighted equally (mean of per-clip accuracy) so one long clip cannot dominate.
Outputs: reports/video_results.json, reports/video_results.md, reports/video_predictions/*.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evora import ROOT  # noqa: E402
from evora.video import VideoAnalyzer, run  # noqa: E402
from scripts.download_data import STOCK  # noqa: E402

SUBJECT_MIN_PRESENCE = 0.6
OUT = ROOT / "reports"


def score_clip(df: pd.DataFrame, label: str) -> dict:
    n_frames = df.frame.max() + 1
    presence = df.groupby("track_id").frame.nunique()
    subjects = presence[presence >= SUBJECT_MIN_PRESENCE * n_frames].index
    d = df[df.track_id.isin(subjects)]
    y = 1 if label == "walking" else 0
    res = {"subject_tracks": len(subjects), "subject_frames": int(len(d))}
    for name, col in (("image_only", "p_image"), ("motion_only", "p_motion"), ("fused", "p_fused")):
        v = d[col].dropna()
        res[name] = float(((v >= 0.5).astype(int) == y).mean()) if len(v) else float("nan")
        res[name + "_coverage"] = float(len(v) / max(len(d), 1))
    v = d[d.state != "unsure"]
    res["final"] = float(((v.state == "walking").astype(int) == y).mean()) if len(v) else float("nan")
    res["final_coverage"] = float(len(v) / max(len(d), 1))
    # label flips per subject track per 10 s (stability)
    flips = sum((g.state[g.state != "unsure"] != g.state[g.state != "unsure"].shift()).sum() - 1
                for _, g in d.groupby("track_id") if (g.state != "unsure").any())
    res["flips_per_10s"] = float(10 * max(flips, 0) / max(d.t.max() - d.t.min(), 1e-6) / max(len(subjects), 1))
    return res


def main() -> None:
    (OUT / "video_predictions").mkdir(parents=True, exist_ok=True)
    va = VideoAnalyzer()
    results = {}
    for ci, (name, label, group, *_) in enumerate(STOCK, 1):
        video = ROOT / "data" / "raw" / "stock" / label / name
        csv = OUT / "video_predictions" / f"{Path(name).stem}.csv"
        stats = run(str(video), csv_path=str(csv), analyzer=va, progress=f"Clip {ci}/{len(STOCK)} {group} ({label})")
        r = score_clip(pd.read_csv(csv), label)
        r.update({"label": label, "group": group, **stats})
        results[Path(name).stem] = r
        tqdm.write(f"  => correct frames: one frame only {100 * r['image_only']:.0f}% | motion {100 * r['motion_only']:.0f}% "
                   f"| combined {100 * r['fused']:.0f}% | final (smoothed) {100 * r['final']:.0f}%   "
                   f"[{stats['processing_fps']} FPS]")

    cols = ["image_only", "motion_only", "fused", "final"]
    mean = {c: float(np.nanmean([r[c] for r in results.values()])) for c in cols}
    mean["flips_per_10s"] = float(np.mean([r["flips_per_10s"] for r in results.values()]))
    results["_mean_over_clips"] = mean
    (OUT / "video_results.json").write_text(json.dumps(results, indent=1))

    lines = ["| Clip | Label | Image only (1 frame) | Motion only | Fused | Final (smoothed) | Label flips / 10 s |",
             "|---|---|---|---|---|---|---|"]
    for k, r in results.items():
        if k.startswith("_"):
            continue
        lines.append(f"| {r['group']} | {r['label']} | {r['image_only']:.2f} | {r['motion_only']:.2f} | "
                     f"{r['fused']:.2f} | {r['final']:.2f} | {r['flips_per_10s']:.1f} |")
    lines.append(f"| **Mean over clips** | | **{mean['image_only']:.2f}** | **{mean['motion_only']:.2f}** | "
                 f"**{mean['fused']:.2f}** | **{mean['final']:.2f}** | {mean['flips_per_10s']:.1f} |")
    (OUT / "video_results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
