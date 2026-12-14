"""PCOSGen image-group benchmark. Inputs and per-image outputs stay ignored."""
import hashlib
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


from scripts.acquire_phase2b import ROOT, RECORDS

OUT = ROOT.parent / "phase2c"
SEED = 42
FOLDS = 3


def center(data):
    with Image.open(BytesIO(data)) as im:
        a = np.asarray(im.convert("L").resize((64, 64)), dtype=np.float32)[8:-8, 8:-8].flatten()
    a -= a.mean()
    return a / max(np.linalg.norm(a), 1e-8)


def components(n, pairs):
    graph = coo_matrix((np.ones(len(pairs)), (pairs.a, pairs.b)), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def assign(frame):
    data = frame.copy()
    data["fold"] = -1
    # Assign largest positive-bearing groups first, three per fold.
    counts = pd.crosstab(data.component, data.target)
    positives = counts[counts.Visible > 0].sort_values("Visible", ascending=False, kind="stable")
    total = np.zeros((FOLDS, 3), dtype=int)
    for g, row in pd.concat([positives, counts[counts.Visible == 0].sort_values(
            "Not-visible", ascending=False, kind="stable")]).iterrows():
        if row.Visible:
            i = min(range(FOLDS), key=lambda f: (total[f, 0], total[f, 1]))
            total[i, 0] += 1
        else:
            i = total[:, 2].argmin()
        total[i, 1:] += [row.Visible, row["Not-visible"]]
        data.loc[data.component == g, "fold"] = i
    if (data.fold < 0).any() or data.groupby("component").fold.nunique().max() != 1:
        raise ValueError("Group leakage")
    if data.fold.nunique() != FOLDS or data.groupby("fold").target.nunique().min() != 2:
        raise ValueError("Insufficient class coverage")
    return data


def recover():
    OUT.mkdir(exist_ok=True)
    d = pd.read_csv(ROOT / "manifest.csv")
    p = pd.read_csv(ROOT / "pairs.csv")
    tel = pd.read_csv(ROOT / "telkom_manifest.csv")
    if len(d) != 4668 or len(tel) != 54 or not d.row.equals(pd.Series(range(len(d)))):
        raise ValueError("Re-run the full Phase 2B audit")
    with ZipFile(ROOT / "train.zip") as train, ZipFile(ROOT / "test.zip") as test:
        archives = dict(train=train, test=test)
        x = np.stack([center(archives[r.origin].read(r.path)) for r in d.itertuples()])
    # Center correlation complements global pHash. Keep all links, including
    # bridges through excluded rows. Never infer a patient ID from a filename.
    a, b = np.where(np.triu(x @ x.T >= 0.80, k=1))
    extra = pd.DataFrame(dict(a=a, b=b))
    # Manual review: the same two large dark structures and adjacent texture
    # recur across these two components, even with different framing.
    manual = pd.DataFrame({"a": [1531], "b": [1627]})
    links = pd.concat([p[["a", "b"]], extra, manual], ignore_index=True)
    d["component"] = components(len(d), links)
    # Fixed review of the 373 initial component representatives and the ten
    # largest positive groups. These IDs refer to the sorted pre-review graph.
    # Hold possible video runs together even when motion defeats hashing.
    runs = [
        [1, 2, 18, 25, 80, 83, 91, 92, 115, 116, 137, 143, 144, 366],
        [4, 7, 8, 51, 53, 67, 78, 338, 344, 348],
        [81, 82, 84, 89, 93, 97, 98],
        [139, 140, 147, 151, 152, 154, 157, 161, 169, 170, 178, 190, 436],
        [106, 163, 175, 186], [119, 120, 130],
        [198, 199, 205, 208, 211, 216, 220, 221, 222, 223, 320, 323],
        [36, *range(227, 256), *range(367, 401), 433, 447],
        [226, 235, 253, 370],
        [56, 74, 79, 99, 131, 135, 141], [50, 70, 124, 126],
        [6, 9, 17, 146, 166, 362], [112, 351, 352, 353, 355, 356, 357],
        [364, 365], [167, 179, 194], [172, 174, 187, 188],
        [414, 420, 430, 445, 449, 458], [452, 454, 464],
    ]
    d["initial"] = d.component
    fingerprint = d[["sha256", "initial"]].to_csv(index=False, lineterminator="\n").encode()
    if hashlib.sha256(fingerprint).hexdigest() != "0a5ef4b76b793d39506f8267692b2b00bfb4215a5b6ea6fadb09753bcbdac4b3":
        raise ValueError("Initial grouping changed. Repeat visual review before applying manual links.")
    for run in runs:
        ids = d.loc[d.initial.isin(run), "component"]
        d.loc[d.component.isin(ids), "component"] = ids.min()
    print("center links", len(extra), "components", d.component.nunique())
    print(d.component.value_counts().head(10))
    eligible = d.status.isin(["candidate", "group_review", "pair_review"]) & (d.reference_distance > 10)
    # Keep any hash overlap with the secondary source on hold.
    remote = [int(v, 16) for v in tel.phash]
    eligible &= d.phash.map(lambda v: min((int(v, 16) ^ h).bit_count() for h in remote) > 10)
    size = d.groupby("component").row.transform("size")
    # Hold entire oversized components, including their excluded bridge frames.
    d["decision"] = np.select([~eligible, size > 50], ["prior_hold", "oversize"], default="include")
    selected = d[d.decision == "include"].copy()
    print(pd.crosstab(selected.status, selected.target), selected.component.nunique())
    print("positive groups", selected[selected.target == "Visible"].component.nunique())
    print(pd.crosstab(selected.origin, selected.target))
    selected = assign(selected)
    if selected.sha256.duplicated().any():
        raise ValueError("Duplicate bytes")
    print(pd.crosstab(selected.fold, selected.target), selected.groupby("fold").component.nunique())
    d.to_csv(OUT / "review.csv", index=False)
    selected.to_csv(OUT / "folds.csv", index=False)
    extra.to_csv(OUT / "center_links.csv", index=False)


if __name__ == "__main__":
    recover()
