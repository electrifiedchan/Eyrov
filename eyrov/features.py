"""Pose features: translation/scale-normalised keypoints plus a few interpretable joint angles.

Scale is the torso length (mid-shoulder to mid-hip), not the box height: raised arms change the box
but not the torso, and KTH "standing" people often have their arms up.
"""

from __future__ import annotations

import numpy as np

from .pose import L_ANK, L_HIP, L_KNEE, L_SHO, R_ANK, R_HIP, R_KNEE, R_SHO

LOWER_BODY = [L_SHO, R_SHO, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK]
ALL_BODY = list(range(17))


def _angle(a, b, c) -> float:
    """Angle at b (degrees) between segments b->a and b->c."""
    v1, v2 = a - b, c - b
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def normalise(kpts: np.ndarray) -> np.ndarray:
    """(17, 3) frame-pixel keypoints -> (17, 2) centred on mid-hip, scaled by torso length."""
    xy = kpts[:, :2].astype(np.float64)
    mid_hip = (xy[L_HIP] + xy[R_HIP]) / 2
    mid_sho = (xy[L_SHO] + xy[R_SHO]) / 2
    torso = np.linalg.norm(mid_sho - mid_hip) + 1e-6
    return (xy - mid_hip) / torso


def engineered(kpts: np.ndarray) -> np.ndarray:
    """Interpretable leg features (mirror-invariant)."""
    n = normalise(kpts)
    knee_l, knee_r = _angle(n[L_HIP], n[L_KNEE], n[L_ANK]), _angle(n[R_HIP], n[R_KNEE], n[R_ANK])
    mid_sho = (n[L_SHO] + n[R_SHO]) / 2
    hip_l, hip_r = _angle(mid_sho, n[L_HIP], n[L_KNEE]), _angle(mid_sho, n[R_HIP], n[R_KNEE])
    return np.array([
        abs(n[L_ANK, 0] - n[R_ANK, 0]),          # horizontal ankle gap (stride width in 2D)
        abs(n[L_ANK, 1] - n[R_ANK, 1]),          # vertical ankle gap (one foot lifted / ahead)
        abs(n[L_KNEE, 0] - n[R_KNEE, 0]),        # horizontal knee gap
        min(knee_l, knee_r) / 180,               # most-bent knee
        abs(knee_l - knee_r) / 180,              # knee asymmetry
        min(hip_l, hip_r) / 180,                 # most-flexed hip
        abs(hip_l - hip_r) / 180,                # hip asymmetry
    ])


def pose_vector(kpts: np.ndarray, joints: list[int] = LOWER_BODY, mirror: bool = False) -> np.ndarray:
    """Feature vector for one person. `mirror=True` flips left/right (for augmentation)."""
    k = kpts.copy()
    if mirror:
        k[:, 0] = -k[:, 0]
        swap = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
        k = k[swap]
    n = normalise(k)[joints].ravel()
    return np.concatenate([n, engineered(k)]).astype(np.float32)
