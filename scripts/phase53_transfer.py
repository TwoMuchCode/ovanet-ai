"""Within-source development after the locked, zero-shot hospital comparison."""
from io import BytesIO

import cv2
import imagehash
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
import torch

from scripts.phase46.features import backbone, embeddings, prepare
from scripts.phase46.prepare import HOME, PACK, verify, sha
from scripts.phase53_external import BASE, source
from scripts.phase53_model import fit, metrics


def components(hashes):
    edges = np.array([[(a ^ b).bit_count() <= 10 for b in hashes] for a in hashes])
    return connected_components(edges, directed=False)[1]


def run():
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    out = BASE/"hospital-development-v1"
    out.mkdir(exist_ok=False)
    scans, records = [], []
    for label, data in source():
        if label not in ("PCO", "Normal"):
            continue
        with Image.open(BytesIO(data)) as im:
            h = int(str(imagehash.phash(im)), 16)
        a = cv2.imdecode(np.frombuffer(data, np.uint8), 0)
        scans.append(prepare(a))
        records.append((sha(data), label == "PCO", h, *a.shape, a.mean(), a.std()))
    frame = pd.DataFrame(records, columns="sha256 y phash h w mean sd".split())
    if len(frame) != 157 or not frame.sha256.is_unique:
        raise ValueError("Changed cohort")
    g = components([int(r[2]) for r in records])
    y = frame.y.to_numpy(int)
    frame["component"] = g
    split = list(StratifiedGroupKFold(4, shuffle=True, random_state=5317).split(scans, y, g))
    for k, (_, te) in enumerate(split):
        frame.loc[te, "fold"] = k
    frame.to_csv(out/"manifest.csv", index=False)
    net = backbone("efficientnet_b0", HOME/"pretrained")
    x = embeddings(net, scans)
    flip = embeddings(net, [np.fliplr(a) for a in scans])
    meta = frame[["h", "w", "mean", "sd"]].to_numpy()
    border = np.stack(scans)
    outer = np.ones((224,224), bool)
    outer[24:-24,24:-24] = False
    edge = border[:,outer]
    features = {"metadata":meta, "border":np.c_[edge.mean(1),edge.std(1),(edge==0).mean(1)],
                "original":x, "flip_mean":(x+flip)/2}
    rows = []
    with threadpool_limits(limits=1):
        for k, (tr, te) in enumerate(split):
            for budget in ("small", "full"):
                # Use one of the three remaining folds or all three.
                train = split[(k+1)%4][1] if budget == "small" else tr
                for name, values in features.items():
                    clf = fit(values,y,g,train,te)
                    joblib.dump(clf, out/f"{name}-{budget}-{k}.joblib")
                    scores = clf.predict_proba(values[te])[:,1]
                    rows.append(frame.iloc[te].assign(model=name, budget=budget, score=scores,
                                                      decision=(scores >= .5).astype(int)))
    pred = pd.concat(rows,ignore_index=True)
    pred.to_csv(out/"predictions.csv",index=False)
    summary = pd.DataFrame([dict(model=name,budget=size,unit="group" if group else "image",
                                 **metrics(part,group))
                            for (name,size),part in pred.groupby(["model","budget"])
                            for group in (False,True)])
    summary.to_csv(out/"metrics.csv",index=False)
    print(frame.groupby("fold").y.agg(["size","sum"]))
    print(summary[summary.unit=="image"].round(3).to_string(index=False))
    check_transfer(out)


def check_transfer(out):
    """Report, without refitting, a same-height slice and reverse source shift."""
    hospital = pd.read_csv(out/"predictions.csv")
    cohort = verify(PACK)
    with np.load(HOME/"features-v1"/"efficientnet_b0.npz") as f:
        x = f["x"][:len(cohort)]
        features = {"original": x, "flip_mean": (x+f["flipped"])/2}
    rows = []
    for name, data in features.items():
        matched = hospital[(hospital.h == 728) & (hospital.model == name) & (hospital.budget == "full")]
        rows.append(dict(model=name, test="height728", **metrics(matched)))
        for fold in range(4):
            clf = joblib.load(out/f"{name}-full-{fold}.joblib")
            scores = clf.predict_proba(data)[:,1]
            predictions = cohort.assign(score=scores, decision=(scores>=.5).astype(int))
            rows.append(dict(model=name, test=f"PCOSGen-{fold}", **metrics(predictions)))
    result = pd.DataFrame(rows)
    result.to_csv(out/"transfer.csv", index=False, mode="x")
    print(result[["model","test","n","sensitivity","specificity","balanced","auc"]].round(3).to_string(index=False))


if __name__ == "__main__":
    run()
