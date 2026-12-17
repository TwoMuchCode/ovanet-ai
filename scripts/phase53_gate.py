"""Offline source-confounding probe. Never install this classifier in the app."""
from io import BytesIO
from zipfile import ZipFile

import cv2
import imagehash
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
import torch

from ovanet.uploads import UploadError, decode, screen, reject_flat_graphics
from ovanet.input_quality import rejection_reason
from scripts.phase46.controls import controls, fresh_controls
from scripts.phase46.features import prepare, backbone, embeddings
from scripts.phase46.prepare import HOME, PACK, verify, sha
from scripts.phase53_model import fit

ROOT = HOME.parent / "phase53"


def eligible(content):
    try:
        bgr = decode(content)
        screen(bgr)
        reject_flat_graphics(bgr)
        if not rejection_reason(bgr):
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    except UploadError:
        pass
    return None


def breast_samples(path):
    with ZipFile(path) as archive:
        info = next(n for n in archive.namelist() if n.endswith("/BUS-UCLM/INFO.csv"))
        table = pd.read_csv(BytesIO(archive.read(info)), sep=";")
        if len(table) != 683:
            raise ValueError("Expected BUS-UCLM v3")
        clean = table[(table[["Doppler", "Marks", "Combined"]] == "No").all(axis=1)]
        # One representative per prefix. No assumption of verified patient IDs.
        for _, group in clean.groupby(clean.Image.str.split("_").str[0]):
            for name in sorted(group.Image):
                data = archive.read(info[:-8] + "images/" + name)
                a = eligible(data)
                if a is not None:
                    yield sha(data), a
                    break


def run():
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    d = verify(PACK)
    representatives = d[d.fold >= 0].sort_values("sha256").drop_duplicates("component")
    rows, images, hashes = [], [], []

    def add(key, a, label):
        value = imagehash.phash(Image.fromarray(a))
        if any(value - v <= 10 for v in hashes):
            return
        hashes.append(value)
        rows.append((key, label))
        images.append(a)

    for r in representatives.itertuples():
        a = eligible((PACK/(r.key+".jpg")).read_bytes())
        if a is not None:
            add(r.sha256, a, 1)
    for key, a in breast_samples(ROOT/"bus3.zip"):
        add(key, a, 0)
    y = np.array([label for _, label in rows])
    if min(np.bincount(y, minlength=2)) < 6:
        raise ValueError("Insufficient groups")
    print("Selected breast / ovarian", np.bincount(y))
    challenges = [(kind, im) for kind, _, content in [*controls(), *fresh_controls()]
                  if (im := eligible(content)) is not None]
    net = backbone("efficientnet_b0", HOME/"pretrained")
    x = embeddings(net, [prepare(im) for im in images + [a for _, a in challenges]])
    size = np.array([[*a.shape] for a in images])
    out = ROOT/"gate-v1"
    out.mkdir(exist_ok=False)
    idx = np.arange(len(y))
    results = pd.DataFrame(rows, columns=["sha256", "ovarian"])
    for name, features in [("dimensions", size), ("efficientnet", x[:len(y)])]:
        prediction = np.zeros_like(y)
        for tr, te in StratifiedKFold(3, shuffle=True, random_state=5301).split(idx, y):
            clf = fit(features, y, idx, tr, te)
            prediction[te] = clf.predict(features[te])
        results[name] = prediction
        print(name, confusion_matrix(y, prediction).tolist())
    results.to_csv(out/"development.csv", index=False)
    final = fit(x, y, idx, idx, idx[:0])
    joblib.dump(final, out/"source-probe-v1.joblib")
    scores = final.predict(x[len(y):])
    challenge = pd.DataFrame({"category": [k for k, _ in challenges], "accepted": scores})
    challenge.to_csv(out/"challenge.csv", index=False)
    print(challenge.groupby("category").accepted.agg(["sum", "size"]))


if __name__ == "__main__":
    run()
