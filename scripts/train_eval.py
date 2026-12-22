"""Train and compare the image-level classifiers.

Protocol
  * 5-fold cross-validation on KTH (200 images), folds split by person (no identity leakage).
  * Hyper-parameters are fixed in advance (no tuning on the test folds).
  * Each method is then retrained on all 200 KTH images and tested on the out-of-domain
    Wikimedia Commons set (colour, new people, new viewpoints), which is never used for training.

Methods
  zero_shot_siglip2   SigLIP 2 image-text matching, no training
  mobilenet_frame     MobileNetV3 fine-tuned on the full frame (the usual approach)
  mobilenet_crop      same, on the person crop
  dinov3_probe        frozen DINOv3 ViT-S/16 features of the crop + linear head
  pose_legs_mlp       YOLO26 keypoints, torso + legs only, + MLP
  pose_all_mlp        all 17 keypoints (arms included) + MLP  (ablation: do arms leak the label?)

Outputs: reports/results.json, reports/results.md, reports/predictions/*.csv, models/*.pt
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evora import ROOT  # noqa: E402
from evora.features import ALL_BODY, LOWER_BODY, pose_vector  # noqa: E402
from evora.models import (DinoEncoder, Head, ZeroShotSigLIP, finetune_mobilenet,  # noqa: E402
                          mobilenet_proba, train_head)

DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
SEEDS = [0, 1, 2]  # trainable methods are repeated with 3 seeds and their probabilities averaged


def load(*splits: str) -> tuple[pd.DataFrame, list[np.ndarray], list[np.ndarray]]:
    dfs, crops, frames = [], [], []
    for split in splits:
        meta = DATA / split / "metadata.csv"
        if not meta.exists() or meta.stat().st_size < 5:
            continue
        df = pd.read_csv(meta)
        dfs.append(df)
        crops += [cv2.imread(str(DATA / split / "crops" / r.label / f"{r.id}.jpg")) for r in df.itertuples()]
        frames += [cv2.imread(str(DATA / split / "frames" / r.label / f"{r.id}.jpg")) for r in df.itertuples()]
    df = pd.concat(dfs, ignore_index=True)
    df["y"] = (df.label == "walking").astype(int)
    return df, crops, frames


def pose_matrix(df: pd.DataFrame, joints, mirror=False) -> np.ndarray:
    return np.stack([pose_vector(np.array(json.loads(k)), joints, mirror) for k in df.keypoints])


def metrics(y, p) -> dict:
    pred = (p >= 0.5).astype(int)
    return {"acc": accuracy_score(y, pred), "f1": f1_score(y, pred, zero_division=0),
            "auc": roc_auc_score(y, p) if len(set(y)) > 1 else float("nan")}


# Each method: fit(train_idx) -> predictor(test_set) returning P(walking)
class Method:
    name = ""
    trainable = True

    def fit(self, tr: dict, seed: int):  # returns an object passed to predict
        raise NotImplementedError

    def predict(self, model, te: dict) -> np.ndarray:
        raise NotImplementedError


class ZeroShot(Method):
    name, trainable = "zero_shot_siglip2", False

    def __init__(self):
        self.m = ZeroShotSigLIP()

    def fit(self, tr, seed):
        return None

    def predict(self, _, te):
        return self.m.predict_proba(te["crops"])


class MobileNet(Method):
    def __init__(self, key):
        self.key, self.name = key, f"mobilenet_{'frame' if key == 'frames' else 'crop'}"

    def fit(self, tr, seed):
        return finetune_mobilenet(tr[self.key], tr["y"], seed=seed)

    def predict(self, model, te):
        return mobilenet_proba(model, te[self.key])


class DinoProbe(Method):
    name = "dinov3_probe"

    def fit(self, tr, seed):
        return train_head(tr["dino"], tr["y"], hidden=0, lr=1e-2, weight_decay=1e-2, seed=seed)

    def predict(self, head, te):
        return head.predict_proba(te["dino"])


class PoseMLP(Method):
    def __init__(self, key):
        self.key, self.name = key, f"{key}_mlp"

    def fit(self, tr, seed):
        X = np.concatenate([tr[self.key], tr[self.key + "_mirror"]])  # left/right mirror augmentation
        y = np.concatenate([tr["y"], tr["y"]])
        return train_head(X, y, hidden=64, lr=3e-3, weight_decay=1e-2, dropout=0.2, epochs=400, seed=seed)

    def predict(self, head, te):
        return (head.predict_proba(te[self.key]) + head.predict_proba(te[self.key + "_mirror"])) / 2


def prepare(df, crops, frames, dino) -> dict:
    d = {"df": df, "y": df.y.values, "crops": crops, "frames": frames, "dino": dino(crops)}
    for key, joints in (("pose_legs", LOWER_BODY), ("pose_all", ALL_BODY)):
        d[key] = pose_matrix(df, joints)
        d[key + "_mirror"] = pose_matrix(df, joints, mirror=True)
    return d


def subset(d: dict, idx: np.ndarray) -> dict:
    out = {}
    for k, v in d.items():
        if k == "df":
            out[k] = v.iloc[idx].reset_index(drop=True)
        elif isinstance(v, list):
            out[k] = [v[i] for i in idx]
        else:
            out[k] = v[idx]
    return out


def timed_ms(fn, n_images: int) -> float:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.perf_counter()
    fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t) / n_images


def main() -> None:
    (REPORTS / "predictions").mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    tqdm.write("Loading data and encoding DINOv3 features ...")
    dino = DinoEncoder()
    # Training pool: KTH (folds 0-4, split by person) + your own recordings (fold -1, always training).
    kth = prepare(*load("kth", "own"), dino)
    test = prepare(*load("stock_test"), dino)
    folds = kth["df"].fold.values
    cv_folds = sorted(f for f in set(folds) if f >= 0)
    tqdm.write(f"Training pool: {dict(kth['df'].label.value_counts())} "
               f"(of which your recordings: {int((folds == -1).sum())})")

    tqdm.write("Loading zero-shot SigLIP 2 ...")
    methods = [ZeroShot(), MobileNet("frames"), MobileNet("crops"), DinoProbe(), PoseMLP("pose_legs"), PoseMLP("pose_all")]
    n_folds = len(cv_folds)
    bar = tqdm(total=len(methods) * (n_folds + 1), desc="Overall", unit="job", position=0)
    results = {}
    for mi, m in enumerate(methods, 1):
        tqdm.write(f"\n[{mi}/{len(methods)}] {m.name}")
        seeds = SEEDS if m.trainable else [0]

        # 1) person-grouped 5-fold CV on KTH
        oof = np.zeros(len(folds))
        fold_scores = []
        for f in cv_folds:
            bar.set_postfix_str(f"{m.name} fold {f + 1}/{n_folds}")
            tr, te = subset(kth, np.where(folds != f)[0]), subset(kth, np.where(folds == f)[0])
            p = np.mean([m.predict(m.fit(tr, s), te) for s in seeds], axis=0)
            oof[folds == f] = p
            fold_scores.append(metrics(te["y"], p))
            tqdm.write(f"   fold {f + 1}/{n_folds}: accuracy on unseen people = {100 * fold_scores[-1]['acc']:.1f}%")
            bar.update()
        cv = {k: (float(np.mean([s[k] for s in fold_scores])), float(np.std([s[k] for s in fold_scores])))
              for k in fold_scores[0]}

        # 2) retrain on all KTH, test out-of-domain
        bar.set_postfix_str(f"{m.name} final model + outside test")
        fitted = [m.fit(kth, s) for s in seeds]
        bar.update()
        p_test = np.mean([m.predict(model, test) for model in fitted], axis=0)
        ood = metrics(test["y"], p_test)
        per_clip = {g: float(((p_test[test["df"].group == g] >= 0.5) == test["y"][test["df"].group == g]).mean())
                    for g in sorted(test["df"].group.unique())}
        ms = timed_ms(lambda: m.predict(fitted[0], test), len(test["y"]))
        tqdm.write(f"   => home test (KTH, 5 folds): {100 * cv['acc'][0]:.1f}% +/- {100 * cv['acc'][1]:.1f}"
                   f"  |  outside test (new footage): {100 * ood['acc']:.1f}%")

        results[m.name] = {"cv": cv, "cv_folds": fold_scores, "ood": ood, "ood_per_clip": per_clip,
                           "head_ms_per_image": ms}
        pd.DataFrame({"id": kth["df"].id, "y": kth["y"], "fold": folds, "p_walking": oof})[folds >= 0].to_csv(
            REPORTS / "predictions" / f"{m.name}_kth_oof.csv", index=False)
        pd.DataFrame({"id": test["df"].id, "group": test["df"].group, "y": test["y"], "p_walking": p_test}).to_csv(
            REPORTS / "predictions" / f"{m.name}_stock_test.csv", index=False)

        # keep the final models used by the video pipeline
        if isinstance(fitted[0], Head):
            for s, h in zip(seeds, fitted):
                h.save(MODELS / f"{m.name}_seed{s}.pt")
        elif fitted[0] is not None:
            torch.save(fitted[0].state_dict(), MODELS / f"{m.name}_seed0.pt")

    bar.close()
    (REPORTS / "results.json").write_text(json.dumps(results, indent=1))
    rows = ["| Method | KTH 5-fold CV acc (by person) | CV AUC | Out-of-domain acc | OOD F1 | OOD AUC |",
            "|---|---|---|---|---|---|"]
    for name, r in results.items():
        rows.append(f"| {name} | {r['cv']['acc'][0]:.3f} ± {r['cv']['acc'][1]:.3f} | {r['cv']['auc'][0]:.3f} | "
                    f"{r['ood']['acc']:.3f} | {r['ood']['f1']:.3f} | {r['ood']['auc']:.3f} |")
    clips = sorted(next(iter(results.values()))["ood_per_clip"])
    rows += ["", "Out-of-domain accuracy per clip", "", "| Method | " + " | ".join(clips) + " |",
             "|---|" + "---|" * len(clips)]
    for name, r in results.items():
        rows.append(f"| {name} | " + " | ".join(f"{r['ood_per_clip'][c]:.2f}" for c in clips) + " |")
    (REPORTS / "results.md").write_text("\n".join(rows) + "\n")
    print("\n" + "\n".join(rows))


if __name__ == "__main__":
    main()
