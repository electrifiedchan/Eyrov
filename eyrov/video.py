"""Video inference: detect, track, and label every person as Standing or Walking.

Per frame:
  1. YOLO26-pose finds each person (box + 17 keypoints); ByteTrack gives each one a stable ID.
  2. Image model: the pose MLP gives P(walking) from this frame alone.
  3. Motion model: from that person's last ~1 s of keypoints, P(walking) from leg movement.
  4. Fusion: the photo model gives the first guess; once ~0.5 s of leg history exists the motion
     model decides ("motion_first"). The older rule, an equal vote of the two, is fusion="equal".
  5. Smoothing: exponential moving average over time, then hysteresis so the label only flips
     when the evidence is clear (P > 0.6 to become Walking, P < 0.4 to become Standing).
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import ROOT
from .features import LOWER_BODY, pose_vector
from .motion import WINDOW_S, MotionModel, window_features
from .pose import is_usable, load_pose_model, result_to_people

MIN_LEG_CONF = 0.5
SMOOTH_TAU_S = 0.4      # time constant of the moving average
UP, DOWN = 0.6, 0.4     # hysteresis thresholds
FORGET_S = 2.0          # drop a track not seen for this long

COLOURS = {"walking": (60, 200, 60), "standing": (0, 165, 255), "unsure": (170, 170, 170)}


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _sigmoid(z: float) -> float:
    return 1 / (1 + math.exp(-z))


# --------------------------------------------------------------------------------------------
# Opening sources: webcam index, file, RTSP/HTTP URL, or YouTube (including live)
# --------------------------------------------------------------------------------------------
def open_source(src: str, max_height: int = 720):
    """Returns (cv2.VideoCapture, is_live, fps)."""
    if src.isdigit():
        cap = cv2.VideoCapture(int(src))
        return cap, True, cap.get(cv2.CAP_PROP_FPS) or 30
    if "youtube.com" in src or "youtu.be" in src:
        import yt_dlp

        fmt = f"bv*[height<={max_height}][vcodec^=avc1]/bv*[height<={max_height}]/b[height<={max_height}]"
        with yt_dlp.YoutubeDL({"format": fmt, "quiet": True, "no_warnings": True}) as ydl:
            info = ydl.extract_info(src, download=False)
        cap = cv2.VideoCapture(info["url"])
        return cap, bool(info.get("is_live")), info.get("fps") or cap.get(cv2.CAP_PROP_FPS) or 30
    if src.startswith(("rtsp://", "rtmp://", "http://", "https://")):
        cap = cv2.VideoCapture(src)
        return cap, True, cap.get(cv2.CAP_PROP_FPS) or 25
    if not Path(src).exists():
        raise FileNotFoundError(src)
    cap = cv2.VideoCapture(src)
    return cap, False, cap.get(cv2.CAP_PROP_FPS) or 25


# --------------------------------------------------------------------------------------------
# Per-person state
# --------------------------------------------------------------------------------------------
@dataclass
class Track:
    history: deque = field(default_factory=lambda: deque())  # (t, kpts) for confident frames
    z_smooth: float | None = None
    last_t: float = 0.0
    state: str = "unsure"
    frames_seen: int = 0


@dataclass
class Detection:
    track_id: int
    box: np.ndarray
    kpts: np.ndarray
    p_image: float | None
    p_motion: float | None
    p_fused: float | None
    p_smooth: float | None
    state: str


class ImageModel:
    """Pose MLP ensemble (one head per training seed), with left/right mirror averaging."""

    def __init__(self, pattern: str = "pose_legs_mlp_seed*.pt"):
        from .models import Head

        paths = sorted((ROOT / "models").glob(pattern))
        if not paths:
            raise FileNotFoundError(f"No image model weights matching models/{pattern}; run scripts/train_eval.py")
        self.heads = [Head.load(p) for p in paths]

    def proba(self, kpts: np.ndarray) -> float:
        x = np.stack([pose_vector(kpts, LOWER_BODY), pose_vector(kpts, LOWER_BODY, mirror=True)])
        return float(np.mean([h.predict_proba(x).mean() for h in self.heads]))


class VideoAnalyzer:
    def __init__(self, imgsz: int = 640, use_image=True, use_motion=True, smooth=True,
                 motion_model: str = "motion_body.json", tracker: str = "bytetrack.yaml",
                 pose_model: str = "yolo26n-pose", conf: float = 0.25, fusion: str = "motion_first"):
        if fusion not in ("motion_first", "equal"):
            raise ValueError("fusion must be 'motion_first' or 'equal'")
        self.fusion = fusion
        # For far-away CCTV views use pose_model="yolo26s-pose", imgsz=1280, conf=0.15: on 12 Abbey Road
        # frames this found 9.2 people per frame against 5.4 with the defaults.
        self.pose = load_pose_model(ROOT / "models" / f"{pose_model}.pt")
        self.imgsz, self.tracker, self.conf = imgsz, tracker, conf
        self.image = ImageModel() if use_image else None
        self.motion = MotionModel.load(ROOT / "models" / motion_model) if use_motion else None
        self.smooth = smooth
        self.tracks: dict[int, Track] = {}

    def reset(self):
        self.tracks.clear()
        self.pose.predictor = None  # forces a fresh tracker on the next call

    def step(self, frame: np.ndarray, t: float) -> list[Detection]:
        result = self.pose.track(frame, persist=True, imgsz=self.imgsz, conf=self.conf, verbose=False,
                                 tracker=self.tracker)[0]
        out = []
        for p in result_to_people(result):
            if p.track_id is None:
                continue
            tr = self.tracks.setdefault(p.track_id, Track())
            dt = t - tr.last_t if tr.frames_seen else 0.0
            tr.last_t, tr.frames_seen = t, tr.frames_seen + 1

            confident = p.leg_conf >= MIN_LEG_CONF and is_usable(p, frame.shape, min_height_frac=0.0,
                                                                 min_height_px=40, edge_margin=0)
            if confident:
                tr.history.append((t, p.kpts))
            while tr.history and t - tr.history[0][0] > WINDOW_S:
                tr.history.popleft()

            p_img = self.image.proba(p.kpts) if (self.image and confident) else None
            p_mot = None
            if self.motion and len(tr.history) >= 2:
                feats = window_features([h[0] for h in tr.history], [h[1] for h in tr.history])
                p_mot = self.motion.proba(feats) if feats else None

            if self.fusion == "motion_first" and p_mot is not None:
                # Walking means moving. Legs apart in one frame can be either class, so once we have
                # enough leg history the motion model decides and the photo model is only the first guess.
                p_fused = p_mot
            else:
                zs = [_logit(q) for q in (p_img, p_mot) if q is not None]
                p_fused = _sigmoid(sum(zs) / len(zs)) if zs else None

            if p_fused is not None:
                z = _logit(p_fused)
                if tr.z_smooth is None or not self.smooth:
                    tr.z_smooth = z
                else:
                    a = 1 - math.exp(-max(dt, 1e-3) / SMOOTH_TAU_S)
                    tr.z_smooth += a * (z - tr.z_smooth)
            p_s = _sigmoid(tr.z_smooth) if tr.z_smooth is not None else None

            if p_s is not None:
                if not self.smooth:
                    tr.state = "walking" if p_s >= 0.5 else "standing"
                elif tr.state != "walking" and p_s > UP:
                    tr.state = "walking"
                elif tr.state != "standing" and p_s < DOWN:
                    tr.state = "standing"
                elif tr.state == "unsure":
                    tr.state = "walking" if p_s >= 0.5 else "standing"

            out.append(Detection(p.track_id, p.box, p.kpts, p_img, p_mot, p_fused, p_s, tr.state))

        for tid in [k for k, v in self.tracks.items() if t - v.last_t > FORGET_S]:
            del self.tracks[tid]
        return out


# --------------------------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------------------------
SKELETON = [(5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def draw(frame: np.ndarray, dets: list[Detection], fps: float | None = None, source_note: str = "") -> np.ndarray:
    img = frame.copy()
    scale = max(img.shape[0] / 720, 0.5)
    th = max(1, int(round(2 * scale)))
    for d in dets:
        c = COLOURS[d.state]
        x1, y1, x2, y2 = d.box.astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), c, th)
        for a, b in SKELETON:
            if d.kpts[a, 2] > 0.3 and d.kpts[b, 2] > 0.3:
                cv2.line(img, tuple(d.kpts[a, :2].astype(int)), tuple(d.kpts[b, :2].astype(int)), c, th)
        if d.state == "unsure" or d.p_smooth is None:
            text = f"#{d.track_id} ..."
        else:
            conf = d.p_smooth if d.state == "walking" else 1 - d.p_smooth
            text = f"#{d.track_id} {d.state.capitalize()} {100 * conf:.0f}%"
        fs = 0.5 * scale
        (tw, tht), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        cv2.rectangle(img, (x1, max(0, y1 - tht - 8)), (x1 + tw + 6, y1), c, -1)
        cv2.putText(img, text, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th)

    n_walk = sum(d.state == "walking" for d in dets)
    n_stand = sum(d.state == "standing" for d in dets)
    hud = f"Walking: {n_walk}   Standing: {n_stand}" + (f"   {fps:.1f} FPS" if fps else "")
    fs = 0.6 * scale
    cv2.rectangle(img, (0, 0), (int(520 * scale), int(34 * scale)), (0, 0, 0), -1)
    cv2.putText(img, hud, (8, int(24 * scale)), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th)
    if source_note:
        cv2.putText(img, source_note, (8, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * scale,
                    (255, 255, 255), max(1, th - 1))
    return img


def run(src: str, save: str | None = None, show: bool = False, max_seconds: float | None = None,
        imgsz: int = 640, max_height: int = 720, csv_path: str | None = None, note: str = "",
        analyzer: VideoAnalyzer | None = None, progress: str | None = None, **kwargs) -> dict:
    """Process a source end-to-end. Returns summary stats. `progress` shows a progress bar with that title."""
    cap, live, src_fps = open_source(src, max_height)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {src}")
    va = analyzer or VideoAnalyzer(imgsz=imgsz, **kwargs)
    va.reset()
    writer, rows = None, []
    bar = None
    if progress:
        from tqdm import tqdm

        total = None if live else int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
        bar = tqdm(total=total, desc=progress, unit="frame")
    t0, n, fps_ema, last = time.monotonic(), 0, None, time.monotonic()
    while True:
        ok, frame = cap.read()
        if not ok:
            if live:
                time.sleep(0.05)
                if time.monotonic() - t0 > 5 and n == 0:
                    break
                continue
            break
        t = time.monotonic() - t0 if live else n / src_fps
        if max_seconds and t > max_seconds:
            break
        dets = va.step(frame, t)
        now = time.monotonic()
        inst = 1 / max(now - last, 1e-6)
        fps_ema = inst if fps_ema is None else 0.9 * fps_ema + 0.1 * inst
        last = now
        vis = draw(frame, dets, fps_ema, note)
        if save:
            if writer is None:
                Path(save).parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(save, cv2.VideoWriter_fourcc(*"mp4v"), src_fps if not live else 15,
                                         (vis.shape[1], vis.shape[0]))
            writer.write(vis)
        if show:
            cv2.imshow("Eyrov - Standing vs Walking (q to quit)", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if csv_path:
            for d in dets:
                rows.append({"frame": n, "t": round(t, 3), "track_id": d.track_id,
                             "x1": d.box[0], "y1": d.box[1], "x2": d.box[2], "y2": d.box[3],
                             "p_image": d.p_image, "p_motion": d.p_motion, "p_fused": d.p_fused,
                             "p_smooth": d.p_smooth, "state": d.state})
        n += 1
        if bar:
            bar.update()
            bar.set_postfix(fps=f"{fps_ema:.0f}", people=len(dets))
    if bar:
        bar.close()
    cap.release()
    if writer:
        writer.release()
    if show:
        cv2.destroyAllWindows()
    if csv_path:
        import pandas as pd

        Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(csv_path, index=False)
    wall = time.monotonic() - t0
    return {"frames": n, "seconds": round(wall, 1), "processing_fps": round(n / max(wall, 1e-6), 1)}
