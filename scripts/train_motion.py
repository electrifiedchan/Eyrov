"""Train the motion model on KTH video sequences.

For every KTH video (walking / handwaving / handclapping) we run YOLO26-pose on the first annotated
segment (up to 100 frames at 25 fps), cut the keypoint sequence into 1-second windows, and compute
the motion features in eyrov/motion.py.

KTH walkers are all seen side-on, where the stride is easy to see. To cover walking toward and away
from the camera, we add two fixed-camera CC BY YouTube clips. Their people are labelled
automatically from whole-track movement (crossing the frame or changing size fast = walking,
staying put = standing); the labels can be checked in reports/figures/motion_autolabels.jpg.
The motion model then only sees 1-second windows of leg movement, never the whole-track movement.

A logistic regression is evaluated with the same person-grouped 5 folds as the image models
(YouTube windows always stay in training), then refit on everything.

Outputs:
    data/processed/motion/motion_windows.csv  one row per window (features, label, source)
    models/motion_body.json                 primary model (leg_osc, knee_osc)
    models/motion_all.json                  ablation model (adds drift, scale_rate)
    reports/motion_results.json
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eyrov import ROOT  # noqa: E402
from eyrov.motion import FEATURES_ALL, FEATURES_BODY, MotionModel, window_features  # noqa: E402
from eyrov.pose import (L_HIP, L_SHO, R_HIP, R_SHO, is_usable, load_pose_model,  # noqa: E402
                        result_to_people, square_crop)
from scripts.build_dataset import RAW, read_sequences  # noqa: E402

FPS = 25
MAX_FRAMES = 100
WINDOW = 25   # frames (1 s)
STRIDE = 5
MIN_LEG_CONF = 0.5
OUT = ROOT / "data" / "processed" / "motion"

# Fixed-camera YouTube clips (CC BY) used to add front/back walking views. People are labelled
# automatically from how they move across a static frame (see auto_label_tracks).
YT = ROOT / "data" / "raw" / "youtube"
YT_CLIPS = [
    ("yt_3FXUw98rrUY.mp4", [(0, 42)]),                       # promenade, Brollstock.com
    # Not used: yt_6NBwbKMyzEE (shopping street). It looks slowed down and shot with a long lens, so
    # walkers barely move across the frame and the auto-labeller marked 24 of 31 walkers "standing"
    # (checked by eye in motion_autolabels.jpg).
]
WALK_DRIFT, WALK_SCALE = 1.0, 0.15     # torso lengths per second / log-size change per second
STAND_DRIFT, STAND_SCALE = 0.2, 0.05
MIN_TRACK_S = 1.5


def sequence_keypoints(model, video: Path, start: int, end: int):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = []
    for _ in range(min(end - start + 1, MAX_FRAMES)):
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    kpts = []
    for i in range(0, len(frames), 32):
        for r in model.predict(frames[i : i + 32], imgsz=640, conf=0.25, verbose=False):
            people = result_to_people(r)
            kpts.append(people[0].kpts if people and people[0].leg_conf >= MIN_LEG_CONF else None)
    return kpts


def track_clip(model, video: Path, segments):
    """Track everyone in the given segments; returns {(segment, track_id): [(t, kpts, box), ...]}."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    tracks = {}
    for si, (a, b) in enumerate(segments):
        model.predictor = None  # fresh tracker per segment (cuts between shots)
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(a * fps))
        for i in tqdm(range(int((b - a) * fps)), desc=f"Step B: tracking {video.name} part {si + 1}", unit="frame"):
            ok, frame = cap.read()
            if not ok:
                break
            r = model.track(frame, persist=True, imgsz=640, conf=0.25, verbose=False, tracker="bytetrack.yaml")[0]
            for p in result_to_people(r):
                if p.track_id is not None and p.leg_conf >= MIN_LEG_CONF and \
                        is_usable(p, frame.shape, min_height_frac=0.0, min_height_px=80, edge_margin=0):
                    tracks.setdefault((si, p.track_id), []).append((a + i / fps, p.kpts, p.box))
    cap.release()
    return tracks


def auto_label_tracks(tracks):
    """Label a track from its whole-track movement in a fixed camera: travelling across the frame
    or growing/shrinking quickly means walking; staying put for a while means standing."""
    labelled = []
    for key, obs in tracks.items():
        t = np.array([o[0] for o in obs])
        if t[-1] - t[0] < MIN_TRACK_S:
            continue
        k = np.stack([o[1] for o in obs])
        mid_hip = (k[:, L_HIP, :2] + k[:, R_HIP, :2]) / 2
        torso = np.linalg.norm((k[:, L_SHO, :2] + k[:, R_SHO, :2]) / 2 - mid_hip, axis=1) + 1e-6
        span = t[-1] - t[0]
        drift = np.linalg.norm(mid_hip[-1] - mid_hip[0]) / np.median(torso) / span
        scale = abs(np.polyfit(t - t[0], np.log(torso), 1)[0])
        if drift >= WALK_DRIFT or scale >= WALK_SCALE:
            y = 1
        elif drift <= STAND_DRIFT and scale <= STAND_SCALE:
            y = 0
        else:
            continue
        labelled.append((key, y, obs, float(drift), float(scale)))
    return labelled


def windows_from_track(obs, step_s=0.2):
    t = np.array([o[0] for o in obs])
    out, start = [], t[0]
    while start + 1.0 <= t[-1] + 1e-6:
        sel = (t >= start) & (t <= start + 1.0)
        f = window_features(t[sel], [obs[i][1] for i in np.where(sel)[0]])
        if f:
            out.append((start, f))
        start += step_s
    return out


def youtube_windows(model) -> tuple[pd.DataFrame, list]:
    rows, sheet = [], []
    for name, segments in YT_CLIPS:
        video = YT / name
        if not video.exists():
            print(f"  skip {name} (not downloaded)")
            continue
        labelled = auto_label_tracks(track_clip(model, video, segments))
        for (si, tid), y, obs, drift, scale in labelled:
            for start, f in windows_from_track(obs):
                rows.append({"video": f"{name}#s{si}t{tid}", "person": -1, "fold": -1, "source_class": f"yt_{'walk' if y else 'stand'}",
                             "y": y, "start_frame": round(start, 2), **f})
            mid = obs[len(obs) // 2]
            sheet.append((video, mid[0], mid[2], y, drift, scale))
        tqdm.write(f"  {name}: {len(labelled)} people auto-labelled "
                   f"({sum(l[1] for l in labelled)} walking, {sum(1 - l[1] for l in labelled)} standing)")
    return pd.DataFrame(rows), sheet


def own_windows(model) -> pd.DataFrame:
    """One-second windows from your own recordings, labelled by the segments in <clip>_labels.json."""
    rows = []
    for labels in sorted((RAW / "own").glob("*_labels.json")):
        meta = json.loads(labels.read_text())
        video = RAW / "own" / meta["video"]
        if not video.exists():
            continue
        for s0, s1, lab in meta["segments"]:
            tracks = track_clip(model, video, [(s0, s1)])
            if not tracks:
                continue
            obs = max(tracks.values(), key=len)  # the recorded person = longest track
            for start, f in windows_from_track(obs):
                rows.append({"video": f"{video.stem}@{s0}", "person": 0, "fold": -1,
                             "source_class": f"own_{'walk' if lab == 'walking' else 'stand'}",
                             "y": int(lab == "walking"), "start_frame": round(start, 2), **f})
        n = [r for r in rows if r["video"].startswith(video.stem)]
        tqdm.write(f"  {video.name}: {sum(r['y'] for r in n)} walking and {sum(1 - r['y'] for r in n)} standing windows")
    return pd.DataFrame(rows)


def label_sheet(sheet, path: Path, size: int = 128, cols: int = 10) -> None:
    """Contact sheet of every auto-labelled person, so the labels can be checked by eye."""
    tiles = []
    for video, t, box, y, drift, scale in sheet:
        cap = cv2.VideoCapture(str(video))
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            continue
        crop, _ = square_crop(frame, box)
        crop = cv2.resize(crop, (size, size))
        cv2.rectangle(crop, (0, 0), (size, 14), (0, 0, 0), -1)
        cv2.putText(crop, f"{'WALK' if y else 'STAND'} d{drift:.1f} s{scale:.2f}", (2, 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 255, 0) if y else (0, 165, 255), 1)
        tiles.append(crop)
    while len(tiles) % cols:
        tiles.append(np.zeros((size, size, 3), np.uint8))
    if tiles:
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fold_of = pd.read_csv(ROOT / "data" / "processed" / "kth" / "metadata.csv").groupby("person").fold.first().to_dict()
    seq = read_sequences(RAW / "kth" / "00sequences.txt")
    model = load_pose_model()

    rows = []
    videos = [(cls, v) for cls in ("walking", "handwaving", "handclapping")
              for v in sorted((RAW / "kth" / "videos" / cls).glob("*.avi"))]
    bar = tqdm(videos, desc="Step A: KTH videos -> pose sequences", unit="video")
    for cls, video in bar:
        bar.set_postfix_str(video.name[:24])
        key = video.name.replace("_uncomp.avi", "")
        if key not in seq:
            continue
        a, b = seq[key][0]
        kpts = sequence_keypoints(model, video, a - 1, b - 1)
        person = int(re.search(r"person(\d\d)", key).group(1))
        for s in range(0, len(kpts) - WINDOW + 1, STRIDE):
            win = [(i / FPS, k) for i, k in enumerate(kpts[s : s + WINDOW], start=s) if k is not None]
            feats = window_features([t for t, _ in win], [k for _, k in win]) if win else None
            if feats:
                rows.append({"video": key, "person": person, "fold": fold_of[person], "source_class": cls,
                             "y": int(cls == "walking"), "start_frame": a - 1 + s, **feats})
    for cls in ("walking", "handwaving", "handclapping"):
        tqdm.write(f"  {cls}: {sum(r['source_class'] == cls for r in rows)} one-second windows")
    kth = pd.DataFrame(rows)
    yt, sheet = youtube_windows(model)
    label_sheet(sheet, ROOT / "reports" / "figures" / "motion_autolabels.jpg")
    own = own_windows(model)
    df = pd.concat([kth, yt, own], ignore_index=True)
    df.to_csv(OUT / "motion_windows.csv", index=False)

    # Each (source, class) gets equal total weight, so 4,000 KTH windows don't drown out the rest.
    source = np.where(df.person.values >= 1, "kth", np.where(df.person.values == -1, "yt", "own"))
    w = np.ones(len(df))
    for src in np.unique(source):
        for c in (0, 1):
            sel = (source == src) & (df.y.values == c)
            if sel.any():
                w[sel] = 1.0 / sel.sum()
    w *= len(df) / w.sum()
    is_yt = source != "kth"   # non-KTH windows always stay in training

    results = {"sources": df.groupby("source_class").size().to_dict()}
    tqdm.write("Step C: training the motion model (5 folds, split by person)")
    for name, feats in (("motion_body", FEATURES_BODY), ("motion_all", FEATURES_ALL)):
        X, y = df[feats].values, df.y.values
        # CV: KTH folds by person; YouTube windows always stay in training (they have no KTH person).
        p = np.full(len(df), np.nan)
        for f in sorted(kth.fold.unique()):
            te = df.fold.values == f
            m = MotionModel.fit(X[~te], y[~te], feats, sample_weight=w[~te])
            p[te] = [m.proba(dict(zip(feats, x))) for x in X[te]]
        k = ~is_yt
        per_fold = [accuracy_score(y[df.fold == f], p[df.fold == f] >= 0.5) for f in sorted(kth.fold.unique())]
        final = MotionModel.fit(X, y, feats, sample_weight=w)
        final.save(ROOT / "models" / f"{name}.json")
        results[name] = {"features": feats, "kth_cv_acc": [float(np.mean(per_fold)), float(np.std(per_fold))],
                         "kth_cv_auc": float(roc_auc_score(y[k], p[k])), "n_windows": int(len(df)),
                         "coef": dict(zip(feats, final.coef.round(3).tolist()))}
        tqdm.write(f"  {name}: accuracy on unseen KTH people = {100 * np.mean(per_fold):.1f}% "
                   f"+/- {100 * np.std(per_fold):.1f}  (feature weights {results[name]['coef']})")
    results["feature_medians"] = df.groupby("source_class")[FEATURES_ALL].median().round(3).to_dict(orient="index")
    (ROOT / "reports" / "motion_results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
