"""Motion features from a short history of one person's keypoints (about 1 second).

A single image cannot always tell walking from standing. Over a second, it can: walking legs
swing open and closed, standing legs stay put. The features below are measured relative to the
person's own torso length, so they don't depend on how big the person is in the frame.

Primary features (do not depend on camera motion):
    leg_osc    how much the left-right ankle offset changes over the window
    knee_osc   how much the knee angles change over the window
    leglen_osc how much the left and right hip-to-ankle lengths differ over time. A bending,
               swinging leg looks shorter from any viewpoint, including straight toward the camera,
               where the stride itself is almost invisible.
Extra features (used only in an ablation; a moving or zooming camera fakes them):
    drift      how far the hips travel, in torso lengths per second
    scale_rate how fast the person grows or shrinks in the frame (walking toward/away)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .pose import L_ANK, L_HIP, L_KNEE, L_SHO, R_ANK, R_HIP, R_KNEE, R_SHO

WINDOW_S = 1.0       # length of history used, in seconds
MIN_FRAMES = 6       # need at least this many confident frames in the window
MIN_SPAN_S = 0.5     # and they must cover at least this much time
FEATURES_ALL = ["leg_osc", "knee_osc", "leglen_osc", "drift", "scale_rate"]
FEATURES_BODY = ["leg_osc", "knee_osc", "leglen_osc"]


def _knee_angles(xy: np.ndarray) -> np.ndarray:
    """(T, 17, 2) -> (T, 2) knee angles in degrees."""
    out = []
    for hip, knee, ank in ((L_HIP, L_KNEE, L_ANK), (R_HIP, R_KNEE, R_ANK)):
        v1, v2 = xy[:, hip] - xy[:, knee], xy[:, ank] - xy[:, knee]
        cos = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-6)
        out.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return np.stack(out, 1)


def window_features(times, kpts) -> dict[str, float] | None:
    """times: (T,) seconds, kpts: (T, 17, 3) frame pixels. Returns None if the window is too short."""
    t = np.asarray(times, dtype=np.float64)
    if len(t) < MIN_FRAMES or t[-1] - t[0] < MIN_SPAN_S:
        return None
    xy = np.asarray(kpts, dtype=np.float64)[:, :, :2]
    mid_hip = (xy[:, L_HIP] + xy[:, R_HIP]) / 2
    mid_sho = (xy[:, L_SHO] + xy[:, R_SHO]) / 2
    torso = np.linalg.norm(mid_sho - mid_hip, axis=1) + 1e-6
    span = t[-1] - t[0]

    ank = (xy[:, L_ANK] - xy[:, R_ANK]) / torso[:, None]
    leg_osc = float(np.sqrt(ank[:, 0].var() + ank[:, 1].var()))
    knee_osc = float(_knee_angles(xy).std(0).mean() / 180)
    len_l = np.linalg.norm(xy[:, L_HIP] - xy[:, L_ANK], axis=1)
    len_r = np.linalg.norm(xy[:, R_HIP] - xy[:, R_ANK], axis=1)
    leglen_osc = float(((len_l - len_r) / torso).std())
    drift = float(np.linalg.norm(mid_hip[-1] - mid_hip[0]) / np.median(torso) / span)
    scale_rate = float(abs(np.polyfit(t - t[0], np.log(torso), 1)[0]))
    return {"leg_osc": leg_osc, "knee_osc": knee_osc, "leglen_osc": leglen_osc, "drift": drift,
            "scale_rate": scale_rate}


class MotionModel:
    """Logistic regression on motion features, stored as plain JSON (no pickle)."""

    def __init__(self, features, mean, std, coef, intercept):
        self.features = list(features)
        self.mean, self.std = np.asarray(mean), np.asarray(std)
        self.coef, self.intercept = np.asarray(coef), float(intercept)

    def logit(self, feats: dict[str, float]) -> float:
        x = (np.array([feats[f] for f in self.features]) - self.mean) / self.std
        return float(x @ self.coef + self.intercept)

    def proba(self, feats: dict[str, float]) -> float:
        return float(1 / (1 + np.exp(-self.logit(feats))))

    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray, features, C: float = 1.0, sample_weight=None) -> "MotionModel":
        from sklearn.linear_model import LogisticRegression

        mean, std = X.mean(0), X.std(0) + 1e-9
        lr = LogisticRegression(C=C, max_iter=1000).fit((X - mean) / std, y, sample_weight=sample_weight)
        return cls(features, mean, std, lr.coef_[0], lr.intercept_[0])

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"features": self.features, "mean": self.mean.tolist(),
                                          "std": self.std.tolist(), "coef": self.coef.tolist(),
                                          "intercept": self.intercept}, indent=1))

    @classmethod
    def load(cls, path: Path) -> "MotionModel":
        return cls(**json.loads(Path(path).read_text()))
