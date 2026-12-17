"""Offline PCOSGen experiment. Never updates website artifacts."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.phase46.prepare import HOME, PACK, splits, verify
from scripts.phase46.train import FROZEN, calibrate, equal_groups, weights


def fit(x, y, groups, train, test):
    if set(groups[train]) & set(groups[test]):
        raise ValueError("Group leakage")
    mass = weights(y[train], groups[train])
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
    return clf.fit(x[train], y[train], standardscaler__sample_weight=mass,
                   logisticregression__sample_weight=mass)


def metrics(frame, grouped=False):
    w = equal_groups(frame.component.to_numpy()) if grouped else None
    tn, fp, fn, tp = confusion_matrix(frame.y, frame.decision, labels=[0, 1], sample_weight=w).ravel()
    sensitivity, specificity = tp/(tp+fn), tn/(tn+fp)
    return dict(n=len(frame), groups=frame.component.nunique(), tn=tn, fp=fp, fn=fn, tp=tp,
                accuracy=(tp+tn)/len(frame), balanced=(sensitivity+specificity)/2,
                precision=tp/(tp+fp) if tp+fp else None, sensitivity=sensitivity,
                specificity=specificity, f1=2*tp/(2*tp+fp+fn),
                auc=roc_auc_score(frame.y, frame.score, sample_weight=w),
                brier=brier_score_loss(frame.y, frame.score, sample_weight=w))


def run(out: Path):
    d = verify(PACK)
    cache = HOME/"features-v1"
    if any((folder/"manifest.sha256").read_text() != FROZEN for folder in (cache, PACK)):
        raise ValueError("Unexpected cohort")
    with np.load(cache/"efficientnet_b0.npz") as f:
        x = (f["x"][:len(d)] + f["flipped"]) / 2
    if x.shape != (len(d), 1280) or not np.isfinite(x).all():
        raise ValueError("Invalid embeddings")
    y, groups = d.y.to_numpy(), d.component.to_numpy()
    out.mkdir(parents=True, exist_ok=False)
    frames = []
    with threadpool_limits(limits=1):
        for fold, train, test in splits(d):
            folder = HOME/("stress-v1" if fold == 3 else "development-v2")
            inner = pd.read_csv(folder/"inner.csv")
            labels = inner[inner.fold == fold].set_index("key").loc[d.key.iloc[train], "inner"].to_numpy()
            if set(labels) != {0, 1, 2}:
                raise ValueError("Invalid inner split")
            margins = np.full(len(d), np.nan)
            for k in range(3):
                tr, va = train[labels != k], train[labels == k]
                model = fit(x, y, groups, tr, va)
                margins[va] = model.decision_function(x[va])
            cfg = calibrate(margins[train], y[train], groups[train])
            model = fit(x, y, groups, train, test)
            joblib.dump((model, cfg), out/f"flip-logistic-v1-{fold}.joblib")
            model, cfg = joblib.load(out/f"flip-logistic-v1-{fold}.joblib")
            p = expit(model.decision_function(x[test])*cfg["slope"] + cfg["offset"])
            target = d.iloc[test][["key", "component", "y"]].copy()
            old = pd.read_csv(folder/"predictions.csv")
            old = old[(old.fold == fold) & (old.model == "efficientnet_b0")]
            prior = target.merge(old, on=["key", "component", "y"], validate="one_to_one")
            if len(prior) != len(test):
                raise ValueError("Mismatched baseline")
            for name, score, decision in (("original", prior.score.to_numpy(), prior.decision.to_numpy()),
                                          ("flip_logistic", p, (p >= cfg["cut"]).astype(int))):
                frames.append(target.assign(model=name, fold=fold, score=score, decision=decision))
    data = pd.concat(frames, ignore_index=True)
    data.to_csv(out/"predictions.csv", index=False)
    rows = []
    for (name, stress), subset in data.groupby(["model", data.fold == 3]):
        for grouped in (False, True):
            rows.append(dict(model=name, split="stress" if stress else "development",
                             unit="group" if grouped else "image", **metrics(subset, grouped)))
    results = pd.DataFrame(rows)
    results.to_csv(out/"metrics.csv", index=False)
    (out/"configuration.json").write_text(json.dumps(dict(manifest=FROZEN, C=1, feature="mean(original,flip)")))
    print(results.round(3).to_string(index=False))


if __name__ == "__main__":
    run(HOME.parent/"phase53"/"appearance-v1")
