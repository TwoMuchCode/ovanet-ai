"""Out-of-fold image-group experiment. Never loads or writes Fusion V2."""
import hashlib
import json
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ovanet.data.texture import texture_vector, VERSION, RADIOMICS_COLS
from scripts.recover_phase2c import OUT, ROOT, SEED, FOLDS

FEATURES = {"majority": ["width"], "metadata": ["width", "height", "brightness", "contrast"],
            "border": ["dark_border", "bright_border"], "texture": RADIOMICS_COLS}


def metrics(y, prob):
    tn, fp, fn, tp = confusion_matrix(y, prob >= 0.5, labels=[0, 1]).ravel()
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, accuracy=(tn + tp) / len(y),
                precision=tp / max(tp + fp, 1), recall=tp / (tp + fn),
                specificity=tn / (tn + fp), f1=2 * tp / (2 * tp + fp + fn),
                auc=roc_auc_score(y, prob), brier=brier_score_loss(y, prob))


def evaluate(data):
    y = (data.target == "Visible").astype(int).to_numpy()
    artifacts = OUT / "reviewed"
    artifacts.mkdir(exist_ok=True)
    config = dict(seed=SEED, threshold=0.5, extractor=VERSION, features=FEATURES,
                  sklearn=sklearn.__version__, folds=FOLDS, C=1, max_iter=2000,
                  manifest_sha256=hashlib.sha256((OUT / "folds.csv").read_bytes()).hexdigest())
    (artifacts / "config.json").write_text(json.dumps(config, indent=2))
    report, calibration = [], []
    predictions = data[["row", "component", "fold"]].copy()
    predictions["actual"] = y
    for name, cols in FEATURES.items():
        prob = np.full(len(y), np.nan)
        x = data[cols].to_numpy(dtype=float)
        for fold in range(FOLDS):
            test = data.fold.to_numpy() == fold
            if set(data.component[test]) & set(data.component[~test]):
                raise ValueError("Component leakage")
            model = (DummyClassifier(strategy="most_frequent") if name == "majority" else
                     make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000, random_state=SEED)))
            model.fit(x[~test], y[~test])
            prob[test] = model.predict_proba(x[test])[:, 1]
            joblib.dump(dict(model=model, columns=cols, config=config, fold=fold),
                        artifacts / f"{name}-{fold}.joblib")
            report.append(dict(model=name, fold=str(fold), **metrics(y[test], prob[test])))
        predictions[name] = prob
        overall = metrics(y, prob)
        # Sample entire groups with replacement, holding the fitted predictions fixed.
        groups = list(data.groupby("component").indices.values())
        rng = np.random.default_rng(SEED)
        scores = []
        for _ in range(500):
            idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
            if len(np.unique(y[idx])) == 2:
                scores.append(roc_auc_score(y[idx], prob[idx]))
        low, high = np.quantile(scores, [.025, .975])
        report.append(dict(model=name, fold="pooled", low=low, high=high, **overall))
        for k in range(5):
            use = np.minimum((prob * 5).astype(int), 4) == k
            if use.any():
                calibration.append(dict(model=name, bin=k, count=use.sum(),
                                        predicted=prob[use].mean(), observed=y[use].mean()))
    predictions.to_csv(artifacts / "predictions.csv", index=False)
    return pd.DataFrame(report), pd.DataFrame(calibration)


if __name__ == "__main__":
    data = pd.read_csv(OUT / "folds.csv")
    with ZipFile(ROOT / "train.zip") as train, ZipFile(ROOT / "test.zip") as test:
        archives = dict(train=train, test=test)
        vectors = []
        for row in data.itertuples():
            content = archives[row.origin].read(row.path)
            if hashlib.sha256(content).hexdigest() != row.sha256:
                raise ValueError("Manifest mismatch")
            vectors.append(texture_vector(content))
        data[RADIOMICS_COLS] = np.stack(vectors)
    report, calibration = evaluate(data)
    dest = ROOT.parents[2] / "experiments/results/phase2c/reviewed"
    dest.mkdir(parents=True, exist_ok=True)
    report.to_csv(dest / "metrics.csv", index=False, float_format="%.6f")
    calibration.to_csv(dest / "calibration.csv", index=False, float_format="%.6f")
    pred = pd.read_csv(OUT / "reviewed/predictions.csv")
    groups = pred.groupby("component").actual.sum().nlargest(2).index
    smaller = pred[~pred.component.isin(groups)]
    summary = pd.DataFrame([dict(model=name, **metrics(smaller.actual, smaller[name]))
                            for name in FEATURES])
    summary.to_csv(dest / "outside_two_largest_positive_groups.csv", index=False, float_format="%.6f")
    print(report[report.fold == "pooled"].round(4).to_string(index=False))
