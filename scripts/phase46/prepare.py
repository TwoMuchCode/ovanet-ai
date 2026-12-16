"""Freeze PCOSGen groups from the reviewed graph. No writes under raw or validation_collection."""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import numpy as np
import pandas as pd

SEED = 46017
ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / ".local/phase46"
PACK = HOME / "cohort-v1"
REVIEW = "18ef040bbd0de6de044d4012f10d125b7b83e1c441a0fe69838efc1ac4226b32"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def assign(frame):
    """Balance positive-bearing components first, then negative image counts."""
    counts = pd.crosstab(frame.component, frame.y)
    folds = {}
    load = np.zeros((3, 3), int)
    for k, row in counts.sort_values([1, 0], ascending=False, kind="stable").iterrows():
        j = min(range(3), key=lambda i:tuple(load[i])) if row[1] else load[:, 2].argmin()
        load[j] += [int(row[1] > 0), row[1], row[0]]
        folds[k] = j
    return frame.component.map(folds).to_numpy()


def splits(d):
    for k in range(3):
        va = np.flatnonzero(d.fold.values == k)
        tr = np.flatnonzero((d.fold.values != k) & (d.fold.values >= 0))
        yield k, tr, va
    yield 3, np.flatnonzero(d.fold >= 0), np.flatnonzero(d.fold == -1)


def validate(d):
    if (set(d.fold) != {-1,0,1,2} or set(d.y) != {0,1} or d.sha256.duplicated().any()
            or d.component.isna().any() or d.key.duplicated().any()
            or not d.key.str.fullmatch("scan[0-9]+").all()
            or d.groupby("component").fold.nunique().max() != 1
            or not (d.target == d.y.map({0:"Not-visible",1:"Visible"})).all()):
        raise ValueError("Invalid labels, paths, duplicate or component overlap")
    for _, tr, te in splits(d):
        inner = assign(d.iloc[tr])
        for part in [te] + [tr[inner == k] for k in range(3)]:
            if d.iloc[part].y.nunique() != 2:
                raise ValueError("Insufficient groups for both classes")


def verify(folder=PACK, images=True):
    p = folder / "manifest.csv"
    if sha(p.read_bytes()) != (folder / "manifest.sha256").read_text():
        raise ValueError("Changed manifest")
    d = pd.read_csv(p)
    validate(d)
    for r in d.itertuples() if images else ():
        if sha((folder / (r.key+".jpg")).read_bytes()) != r.sha256:
            raise ValueError("Changed image")
    return d


def prepare():
    raw = ROOT / "data/raw"
    audit = raw / "phase2c/review.csv"
    if sha(audit.read_bytes()) != REVIEW:
        raise ValueError("Review graph changed")
    d = pd.read_csv(audit)
    prefix = d.path.str.extract(r"/(\d+)image")[0]
    ambiguous = d.groupby(prefix).component.transform("nunique").fillna(1) > 1
    d = d[(d.decision != "prior_hold") & ~ambiguous].copy()
    d["y"] = d.target.eq("Visible").astype(int)
    # Reintroduce large components as indivisible blocks, with a label-wise exposure cap.
    d = d.sort_values("sha256").groupby(["component","y"]).head(12).sort_values("row").reset_index(drop=True)
    d["fold"] = -1
    dev = ~d.component.isin([36,3,198])
    d.loc[dev,"fold"] = assign(d[dev])
    d["key"] = [f"scan{i:04}" for i in range(len(d))]
    validate(d)
    PACK.mkdir(parents=True, exist_ok=False)
    with ZipFile(raw/"phase2b/train.zip") as train, ZipFile(raw/"phase2b/test.zip") as test:
        for r in d.itertuples():
            data = {"train":train,"test":test}[r.origin].read(r.path)
            if sha(data) != r.sha256:
                raise ValueError("Archive image mismatch")
            (PACK/(r.key+".jpg")).write_bytes(data)
    d[["key","row","sha256","component","target","y","fold"]].to_csv(PACK/"manifest.csv",index=False,lineterminator="\n")
    (PACK/"manifest.sha256").write_text(sha((PACK/"manifest.csv").read_bytes()))
    data = verify()
    print(pd.crosstab(data.fold,data.y),data.groupby("fold").component.nunique(),
          data[data.y==1].groupby(["fold","component"]).size(),sep="\n")
    print((PACK/"manifest.sha256").read_text())


if __name__ == "__main__":
    prepare()
