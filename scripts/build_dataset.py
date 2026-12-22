"""Build the image dataset (~100 per class) and the out-of-domain test set.

Training / validation set (KTH, 160x120 greyscale, static camera)
    walking  <- KTH "walking"
    standing <- KTH "handwaving" / "handclapping" (person stands in place)
    One frame per (person, scenario, class): 25 people x 4 scenarios = 100 images per class.
    Frames come from the annotated action segments in 00sequences.txt and are kept only if
    YOLO26-pose finds a full-body person (not clipped by the frame edge) with confident leg keypoints.
    Folds are assigned by person (5 people per fold), so no person appears in two folds.

Out-of-domain test set (Wikimedia Commons, colour, varied scenes)
    12 evenly spaced frames per clip, every usable person in each frame.

Outputs (data/processed/):
    kth/crops/<label>/<id>.jpg      square person crops
    kth/frames/<label>/<id>.jpg     full frames (for the whole-image baseline)
    kth/metadata.csv
    stock_test/crops/<label>/<id>.jpg, stock_test/frames/..., stock_test/metadata.csv
    contact sheets in reports/figures/
"""

from __future__ import annotations

import json
import random
import re
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evora import ROOT  # noqa: E402
from evora.pose import is_usable, load_pose_model, result_to_people, square_crop  # noqa: E402
from scripts.download_data import STOCK  # noqa: E402

SEED = 42
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
FIG = ROOT / "reports" / "figures"
CANDIDATES_PER_VIDEO = 40
FRAMES_PER_STOCK_CLIP = 12
STOCK_MIN_PX = 64  # minimum person height in pixels for test clips
SUBJECT_MIN_PRESENCE = 0.6  # a test-clip track counts as the labelled subject if visible in >= 60% of frames
N_FOLDS = 5
IMG_EXT = ".jpg"
# Images per class taken from your own recordings (data/raw/own/<clip>.mp4 + <clip>_labels.json).
OWN_QUOTA = {
    "own_2": {"walking": 14, "standing": 6},     # walking toward / away / sideways; standing facing camera
    "own_all": {"walking": 6, "standing": 14},   # walking toward / away; standing side and back views
}


def read_sequences(path: Path) -> dict[str, list[tuple[int, int]]]:
    seq = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"(person\d\d_\w+?_d\d)\s+frames\s+(.+)", line.strip())
        if m:
            seq[m.group(1)] = [tuple(map(int, r.split("-"))) for r in re.findall(r"\d+-\d+", m.group(2))]
    return seq


def read_frames(path: Path, indices: list[int]) -> list[tuple[int, np.ndarray]]:
    cap = cv2.VideoCapture(str(path))
    out = []
    for i in sorted(set(indices)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if ok:
            out.append((i, frame))
    cap.release()
    return out


def detect(model, frames: list[np.ndarray]):
    results = model.predict(frames, imgsz=640, conf=0.25, verbose=False, batch=16)
    return [result_to_people(r) for r in results]


def person_row(p, window) -> dict:
    return {
        "x1": round(float(p.box[0]), 1), "y1": round(float(p.box[1]), 1),
        "x2": round(float(p.box[2]), 1), "y2": round(float(p.box[3]), 1),
        "det_score": round(p.score, 3), "leg_conf": round(p.leg_conf, 3),
        "crop_window": json.dumps(window.tolist()),
        "keypoints": json.dumps(np.round(p.kpts, 2).tolist()),
    }


def save(img_dir: Path, label: str, sample_id: str, crop: np.ndarray, frame: np.ndarray) -> None:
    # JPEG q95: sources are already lossy video, and it keeps the repo small enough to commit.
    for sub, img in (("crops", crop), ("frames", frame)):
        d = img_dir / sub / label
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / f"{sample_id}{IMG_EXT}"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])


def build_kth(model, rng: random.Random) -> pd.DataFrame:
    seq = read_sequences(RAW / "kth" / "00sequences.txt")
    persons = list(range(1, 26))
    shuffled = persons[:]
    rng.shuffle(shuffled)
    fold_of = {p: i % N_FOLDS for i, p in enumerate(shuffled)}

    rows, skipped = [], []
    for p in tqdm(persons, desc="KTH: picking 8 images per person", unit="person"):
        for s in range(1, 5):
            # Alternate the two "standing" sources so both appear for every person and scenario.
            standing_src = ["handwaving", "handclapping"] if (p + s) % 2 == 0 else ["handclapping", "handwaving"]
            for label, sources in (("walking", ["walking"]), ("standing", standing_src)):
                chosen = None
                for src in sources:
                    key = f"person{p:02d}_{src}_d{s}"
                    video = RAW / "kth" / "videos" / src / f"{key}_uncomp.avi"
                    if key not in seq or not video.exists():
                        continue
                    pool = [i - 1 for a, b in seq[key] for i in range(a, b + 1)]
                    cand = rng.sample(pool, min(CANDIDATES_PER_VIDEO, len(pool)))
                    frames = read_frames(video, cand)
                    people = detect(model, [f for _, f in frames])
                    usable = [(i, f, ps[0]) for (i, f), ps in zip(frames, people) if ps and is_usable(ps[0], f.shape)]
                    if usable:
                        chosen = (src, key, *rng.choice(usable), len(usable), len(frames))
                        break
                if chosen is None:
                    skipped.append((p, s, label))
                    continue
                src, key, idx, frame, person, n_ok, n_cand = chosen
                crop, window = square_crop(frame, person.box)
                sample_id = f"kth_p{p:02d}_d{s}_{label}"
                save(OUT / "kth", label, sample_id, crop, frame)
                rows.append({
                    "id": sample_id, "label": label, "source_class": src, "person": p, "scenario": f"d{s}",
                    "group": f"kth_p{p:02d}", "fold": fold_of[p], "video": key, "frame_idx": idx,
                    "usable_candidates": f"{n_ok}/{n_cand}", **person_row(person, window),
                })
    if skipped:
        print(f"  WARNING: no usable frame for {skipped}")
    return pd.DataFrame(rows)


def build_own(model, rng: random.Random) -> pd.DataFrame:
    """Frames from your own fixed-camera recordings, using the segments in <clip>_labels.json.
    These add the views KTH lacks (walking toward/away/sideways, standing side/back). They are
    always training data (fold -1): there is only one person, so they cannot be a fair test."""
    rows = []
    for clip, quota in OWN_QUOTA.items():
        video = RAW / "own" / f"{clip}.mp4"
        labels = RAW / "own" / f"{clip}_labels.json"
        if not (video.exists() and labels.exists()):
            tqdm.write(f"  skip {clip}: video or labels missing")
            continue
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        segs = json.loads(labels.read_text())["segments"]
        for label, n_wanted in quota.items():
            cand = [int(t * fps) for s0, s1, lab in segs if lab == label
                    for t in np.arange(s0 + 0.2, s1 - 0.2, 0.25)]
            frames = read_frames(video, cand)
            usable = [(i, f, ps[0]) for (i, f), ps in zip(frames, detect(model, [f for _, f in frames]))
                      if ps and is_usable(ps[0], f.shape, min_height_frac=0.0, min_height_px=120)]
            pick = [usable[j] for j in np.linspace(0, len(usable) - 1, min(n_wanted, len(usable))).astype(int)] if usable else []
            for i, frame, person in pick:
                crop, window = square_crop(frame, person.box)
                sample_id = f"{clip}_f{i:05d}_{label}"
                save(OUT / "own", label, sample_id, crop, frame)
                rows.append({"id": sample_id, "label": label, "source_class": clip, "person": 0, "scenario": "own",
                             "group": "own", "fold": -1, "video": clip, "frame_idx": i,
                             "usable_candidates": f"{len(usable)}/{len(frames)}", **person_row(person, window)})
            tqdm.write(f"  {clip} {label}: {len(pick)} images from {len(usable)} usable frames")
    return pd.DataFrame(rows)


def build_stock(model) -> pd.DataFrame:
    """Clip labels describe the clip's subject(s), not passers-by. We track everyone and keep only
    tracks visible in at least SUBJECT_MIN_PRESENCE of the frames; brief passers-by are dropped."""
    rows = []
    for name, label, group, _url, licence, author, page, _trim, _crop in tqdm(STOCK, desc="Test clips: tracking people", unit="clip"):
        video = RAW / "stock" / label / name
        cap = cv2.VideoCapture(str(video))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        wanted = set(np.linspace(0.03 * n, 0.97 * n, FRAMES_PER_STOCK_CLIP).astype(int).tolist())

        presence: dict[int, int] = {}
        kept: dict[int, tuple[np.ndarray, list]] = {}
        stream = model.track(str(video), stream=True, persist=False, imgsz=640, conf=0.25, verbose=False,
                             tracker="bytetrack.yaml")
        for i, result in enumerate(stream):
            people = result_to_people(result)
            for p in people:
                if p.track_id is not None:
                    presence[p.track_id] = presence.get(p.track_id, 0) + 1
            if i in wanted:
                kept[i] = (result.orig_img.copy(), people)
        n_seen = max(i for i in kept) + 1 if kept else 1
        subjects = {t for t, c in presence.items() if c >= SUBJECT_MIN_PRESENCE * n_seen}

        for i, (frame, people) in sorted(kept.items()):
            # Tall phone videos: people are often < 25% of frame height, so use an absolute size floor.
            usable = [p for p in people if p.track_id in subjects
                      and is_usable(p, frame.shape, min_height_frac=0.0, min_height_px=STOCK_MIN_PX)]
            for person in usable:
                crop, window = square_crop(frame, person.box)
                sample_id = f"{Path(name).stem}_f{i:05d}_t{person.track_id}"
                save(OUT / "stock_test", label, sample_id, crop, frame)
                rows.append({
                    "id": sample_id, "label": label, "group": group, "video": name, "frame_idx": i,
                    "track_id": person.track_id, "licence": licence, "author": author, "source_page": page,
                    **person_row(person, window),
                })
        tqdm.write(f"  {name}: kept {len(subjects)} of {len(presence)} people, {sum(r['video'] == name for r in rows)} images")
    return pd.DataFrame(rows)


def contact_sheet(df: pd.DataFrame, img_root: Path, path: Path, cols: int = 10, size: int = 96) -> None:
    tiles = []
    for _, r in df.iterrows():
        img = cv2.resize(cv2.imread(str(img_root / "crops" / r["label"] / f"{r['id']}{IMG_EXT}")), (size, size))
        cv2.rectangle(img, (0, 0), (size, 13), (0, 0, 0), -1)
        tag = f"{r['label'][:4]} {r['id'].split('_')[1] if r['id'].startswith('kth') else r['group']}"
        cv2.putText(img, tag, (2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 255, 255), 1)
        tiles.append(img)
    while len(tiles) % cols:
        tiles.append(np.zeros((size, size, 3), np.uint8))
    grid = np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)])
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), grid)


def main() -> None:
    rng = random.Random(SEED)
    model = load_pose_model()
    # Start from a clean output folder so reruns never leave stale images behind.
    for sub in ("kth", "own", "stock_test"):
        if (OUT / sub).exists():
            shutil.rmtree(OUT / sub)
        (OUT / sub).mkdir(parents=True)

    print("Building KTH train/val set ...")
    kth = build_kth(model, rng)
    kth.to_csv(OUT / "kth" / "metadata.csv", index=False)

    print("Adding your own recordings ...")
    own = build_own(model, rng)
    own.to_csv(OUT / "own" / "metadata.csv", index=False)
    if len(own):
        contact_sheet(own, OUT / "own", FIG / "dataset_own.jpg")

    print("Building out-of-domain test set ...")
    stock = build_stock(model)
    stock.to_csv(OUT / "stock_test" / "metadata.csv", index=False)

    for label in ("walking", "standing"):
        contact_sheet(kth[kth.label == label], OUT / "kth", FIG / f"dataset_kth_{label}.jpg")
    contact_sheet(stock, OUT / "stock_test", FIG / "dataset_stock_test.jpg", cols=12)

    summary = {
        "kth": {
            "per_class": kth.label.value_counts().to_dict(),
            "standing_sources": kth[kth.label == "standing"].source_class.value_counts().to_dict(),
            "per_fold": kth.groupby(["fold", "label"]).size().unstack().to_dict(orient="index"),
            "persons": int(kth.person.nunique()),
        },
        "own": {"per_class": own.label.value_counts().to_dict() if len(own) else {}},
        "training_total_per_class": pd.concat([kth, own]).label.value_counts().to_dict(),
        "stock_test": {
            "per_class": stock.label.value_counts().to_dict(),
            "per_clip": stock.groupby("video").size().to_dict(),
        },
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=int))
    print(json.dumps(summary, indent=1, default=int))


if __name__ == "__main__":
    main()
