"""Development only. No fitting on the bundled medical images."""
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import ExtraTreesClassifier

from ovanet.evaluation.eval_detector import grid_points, polygon_to_mask
from ovanet.outline import outlines
from ovanet.uploads import analyze_upload

ROOT = Path(__file__).resolve().parents[2]


def phantom(seed):
    rng = np.random.default_rng(seed)
    size = (256, 256)
    tissue = cv2.resize(rng.uniform(.16,.85,(14,14)).astype("float32"), size,
                        interpolation=cv2.INTER_CUBIC)
    mask = np.zeros(size, np.uint8)
    for _ in range(rng.integers(2,14)):
        center = tuple(rng.integers(24,232,2))
        radius = int(rng.integers(4,24))
        cv2.ellipse(mask, center, (radius, int(radius*rng.uniform(.55,1))),
                    float(rng.uniform(0,180)), 0, 360, 1, -1)
    tissue[mask > 0] *= rng.uniform(.05,.4)
    # Vary gain, contrast, speckle and blur independently for each phantom.
    tissue *= rng.normal(1,rng.uniform(.2,.7),size)
    tissue = cv2.GaussianBlur(tissue,(7,7),rng.uniform(.6,1.7))
    return np.clip(tissue*rng.uniform(.65,1.25)+rng.uniform(-.04,.08),0,1), mask


def features(a):
    bands = [a]
    for width in (5, 13, 31, 55):
        mean = cv2.blur(a, (width,width))
        spread = np.sqrt(np.maximum(0, cv2.blur(a*a,(width,width))-mean*mean))
        bands.extend([mean, spread, mean-a])
    return np.stack(bands, axis=-1).reshape(a.size,-1)


def train(n, seed=53000):
    rows, targets = [], []
    for i in range(n):
        a, mask = phantom(seed+i)
        idx = np.random.default_rng(i).choice(a.size, 768, replace=False)
        rows.append(features(a)[idx])
        targets.append(mask.ravel()[idx])
    return ExtraTreesClassifier(n_estimators=32, max_depth=12, min_samples_leaf=6,
                                random_state=seed//1000, n_jobs=2).fit(np.vstack(rows), np.concatenate(targets))


def measure(labels, truth):
    """One-to-one mask matching. Empty images never earn free Dice points."""
    predicted = [labels == i for i in np.unique(labels) if i]
    union = np.logical_or.reduce(truth) if truth else np.zeros_like(labels, bool)
    inter = np.count_nonzero(union & (labels > 0))
    mass = int(union.sum() + np.count_nonzero(labels))
    iou = np.zeros((len(predicted), len(truth)))
    for i, p in enumerate(predicted):
        for j, q in enumerate(truth):
            iou[i,j] = (p & q).sum() / (p | q).sum()
    stats = dict(marked=len(truth), proposed=len(predicted), intersection=inter, mass=mass,
                 empty_fp=0 if truth else len(predicted))
    for cutoff in (25, 50):
        valid = iou >= cutoff/100
        ix = linear_sum_assignment(valid.astype(int), maximize=True)
        stats[f"tp{cutoff}"] = int(valid[ix].sum())
    return stats


def run(out, seeds=(53000,)):
    out.mkdir(exist_ok=False, parents=True)
    folder = ROOT/"data/gold_test_annotations"
    models = {}
    for seed in seeds:
        for n in (16, 256):
            model = train(n, seed)
            joblib.dump(model, out/f"textures-{n}-{seed}.joblib")
            models[n, seed] = model
    rows = []
    for path in sorted(folder.glob("*.json")):
        annotation = json.loads(path.read_text())
        scan = analyze_upload((folder/"images"/(path.stem+".jpg")).read_bytes())
        height, width = scan.original.shape[:2]
        assert (width,height) == (annotation["imageWidth"],annotation["imageHeight"])
        truth = [polygon_to_mask(grid_points(s["points"],width,height)).astype(bool)
                 for s in annotation["shapes"] if s["label"].lower().startswith("follicle")]
        a, region = scan.prep.raw, scan.candidates.ovary_mask
        variants = {"viewer":scan.candidates.follicle_labels, "contours":outlines(a,region)}
        x = features(a)
        for (n, seed), model in models.items():
            prob = model.predict_proba(x)[:,1].reshape(a.shape)
            variants[f"synthetic-{n}-{seed}"] = outlines(a, region, prob)
        for name, labels in variants.items():
            rows.append(dict(key=path.stem, method=name, **measure(labels,truth)))
    df = pd.DataFrame(rows)
    df.to_csv(out/"cases.csv",index=False)
    totals = df.groupby("method").sum(numeric_only=True)
    totals["dice"] = 2*totals.intersection/totals.mass
    for k in (25,50):
        totals[f"f1_{k}"] = 2*totals[f"tp{k}"]/(totals.marked+totals.proposed)
    totals.to_csv(out/"metrics.csv")
    print(totals.round(3).to_string())


if __name__ == "__main__":
    run(ROOT/".local/phase53/outlines-v2", (53000, 54000, 55000, 56000, 57000))
