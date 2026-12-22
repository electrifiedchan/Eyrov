"""Person detection + 2D pose (YOLO26-pose, COCO-17 keypoints) and quality filtering."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import ROOT

# COCO-17 keypoint indices
NOSE, L_SHO, R_SHO, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 0, 5, 6, 11, 12, 13, 14, 15, 16
LEG_KPTS = [L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK]

DEFAULT_WEIGHTS = ROOT / "models" / "yolo26n-pose.pt"


@dataclass
class Person:
    box: np.ndarray            # (4,) x1, y1, x2, y2 in frame pixels
    score: float               # detection confidence
    kpts: np.ndarray           # (17, 3) x, y, conf in frame pixels
    track_id: int | None = None
    extra: dict = field(default_factory=dict)

    @property
    def leg_conf(self) -> float:
        return float(self.kpts[LEG_KPTS, 2].mean())

    @property
    def height(self) -> float:
        return float(self.box[3] - self.box[1])


def load_pose_model(weights: str | Path = DEFAULT_WEIGHTS):
    from ultralytics import YOLO

    weights = Path(weights)
    # Fall back to the hub name so Ultralytics downloads it on first use (e.g. on Colab).
    return YOLO(str(weights) if weights.exists() else weights.name)


def result_to_people(result) -> list[Person]:
    """Convert one Ultralytics result into Person objects, sorted by confidence."""
    if result.boxes is None or len(result.boxes) == 0:
        return []
    boxes = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    kxy = result.keypoints.xy.cpu().numpy()
    kcf = result.keypoints.conf.cpu().numpy()
    ids = result.boxes.id.cpu().numpy().astype(int) if result.boxes.id is not None else [None] * len(boxes)
    people = [
        Person(boxes[i], float(scores[i]), np.concatenate([kxy[i], kcf[i][:, None]], axis=1), ids[i])
        for i in range(len(boxes))
    ]
    return sorted(people, key=lambda p: -p.score)


def is_usable(p: Person, frame_shape, min_leg_conf=0.5, edge_margin=2, min_height_frac=0.25, min_height_px=0) -> bool:
    """Keep a person only if the full body is in frame, large enough, and the legs are reliably localised."""
    h, w = frame_shape[:2]
    x1, y1, x2, y2 = p.box
    inside = x1 > edge_margin and y1 > edge_margin and x2 < w - edge_margin and y2 < h - edge_margin
    big_enough = p.height >= max(min_height_frac * h, min_height_px)
    return inside and big_enough and p.leg_conf >= min_leg_conf


def square_crop(frame: np.ndarray, box: np.ndarray, pad: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """Square crop around the box with padding; pads with edge pixels if it leaves the frame.

    Returns the crop and the crop window (x1, y1, x2, y2) in frame coordinates.
    """
    import cv2

    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + 2 * pad)
    wx1, wy1 = int(round(cx - side / 2)), int(round(cy - side / 2))
    wx2, wy2 = wx1 + int(round(side)), wy1 + int(round(side))
    h, w = frame.shape[:2]
    top, left = max(0, -wy1), max(0, -wx1)
    bottom, right = max(0, wy2 - h), max(0, wx2 - w)
    padded = cv2.copyMakeBorder(frame, top, bottom, left, right, cv2.BORDER_REPLICATE)
    crop = padded[wy1 + top : wy2 + top, wx1 + left : wx2 + left]
    return crop, np.array([wx1, wy1, wx2, wy2])
