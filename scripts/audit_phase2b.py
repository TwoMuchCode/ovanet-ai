"""Run with python -m scripts.audit_phase2b. No splitting, training or raw file changes."""
from collections import defaultdict
import csv
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from scripts.acquire_phase2b import ROOT, RECORDS


def spreadsheet(data):
    with ZipFile(BytesIO(data)) as x:
        def xml(name):
            return ET.fromstring(x.read("xl/" + name + ".xml"))
        strings = ["".join(e.itertext()) for e in xml("sharedStrings")] if "xl/sharedStrings.xml" in x.namelist() else []
        for row in xml("worksheets/sheet1").findall(".//{*}row"):
            cells = {}
            for c in row:
                v = c.findtext("{*}v")
                cells[c.get("r")[0]] = strings[int(v)] if c.get("t") == "s" else v or "".join(c.itertext())
            yield [cells.get(k, "") for k in "ABC"]


def records(kind, archive):
    rows = (spreadsheet(archive.read("class_label.xlsx")) if kind == "train" else
            csv.reader(StringIO(archive.read("class label.csv").decode("utf-8-sig"))))
    labels = defaultdict(set)
    next(rows)
    for row in rows:
        if row and row[0].strip():
            labels[Path(row[0].strip()).name].add(tuple(v.strip() for v in row[1:3]))
    for f in sorted(archive.infolist(), key=lambda f: f.filename):
        if f.is_dir() or not f.filename.startswith("images/"):
            continue
        found = labels.pop(Path(f.filename).name, set())
        pair = next(iter(found)) if len(found) == 1 else ()
        yield f.filename, pair, archive.read(f)
    print(kind, "unmatched label keys", len(labels))


def inspect(data):
    result = dict(sha256=hashlib.sha256(data).hexdigest(), md5=hashlib.md5(data).hexdigest())
    try:
        with Image.open(BytesIO(data)) as im:
            im.verify()
        with Image.open(BytesIO(data)) as im:
            gray = im.convert("L")
            a = np.asarray(gray)
            h, w = a.shape
            edge = np.ones_like(a, dtype=bool)
            y, x = max(1, h // 10), max(1, w // 10)
            edge[y:-y, x:-x] = False
            result.update(width=w, height=h, brightness=a.mean(), contrast=a.std(),
                          dark_border=(a[edge] < 15).mean(), bright_border=(a[edge] > 240).mean(),
                          phash=str(imagehash.phash(gray)))
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        result["phash"] = ""
    return result


def classify(frame):
    """First applicable reason determines the count. Retain all rows for review."""
    frame = frame.copy()
    by_hash = frame.groupby("sha256")
    conflict = (by_hash.general.transform("nunique") > 1) | (by_hash.target.transform("nunique") > 1)
    invalid = (~frame.general.isin(["Appears normal", "Appears abnormal"]) |
               ~frame.target.isin(["Visible", "Not-visible"]) |
               ((frame.general == "Appears normal") & (frame.target == "Visible")))
    frame["status"] = np.select([frame.phash == "", conflict, invalid, frame.sha256.duplicated()],
                                ["unreadable", "conflict", "label_review", "exact_copy"], default="candidate")
    return frame


def group(frame, reference):
    """Conservative links for review, not duplicate or patient assertions."""
    hashes = [int(h, 16) if h else None for h in frame.phash]
    old = [int(h, 16) for h in reference.phash if h]
    parent = list(range(len(hashes)))
    links = []
    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    distances = []
    matches = []
    for i, h in enumerate(hashes):
        near = min((((h ^ x).bit_count(), j) for j, x in enumerate(old)), default=(65, -1)) if h is not None else (65, -1)
        distances.append(near[0])
        matches.append(near[1])
        if h is None:
            continue
        for j in range(i):
            if hashes[j] is None:
                continue
            d = (h ^ hashes[j]).bit_count()
            if d <= 10:
                links.append((i, j, d))
                if d <= 4:
                    parent[root(i)] = root(j)
    frame["group"] = [root(i) for i in parent]
    frame["reference_distance"] = distances
    frame["reference_row"] = matches
    return pd.DataFrame(links, columns=["a", "b", "bits"])


def review(frame, pairs, archives):
    sheet = Image.new("L", (480, 8 * 106))
    selected = []
    for low, high in [(0, 0), (1, 4), (5, 7), (8, 10)]:
        for mixed in (False, True):
            for i, j, bits in pairs[pairs.bits.between(low, high)].itertuples(index=False):
                a, b = frame.loc[i], frame.loc[j]
                if a.sha256 == b.sha256 or (a.target != b.target) != mixed:
                    continue
                for col, row in enumerate([a, b]):
                    with Image.open(BytesIO(archives[row.origin].read(row.path))) as im:
                        sheet.paste(ImageOps.pad(im.convert("L"), (235, 104)), (col * 240, len(selected) * 106))
                selected.append((i, j, bits, mixed))
                break
    sheet.save(ROOT / "review.png")
    print("Review rows", selected)


def audit_telkom(pcos):
    meta = ROOT / "telkom.json"
    if not meta.exists():
        return
    entries = json.loads(meta.read_text(encoding="utf8"))["files"]
    rows = []
    for entry in entries:
        f = entry["dataFile"]
        path = ROOT / str(int(f["id"]))
        if not path.exists():
            continue
        scan = inspect(path.read_bytes())
        if scan["md5"] != f["checksum"]["value"]:
            raise ValueError("Telkom hash mismatch")
        rows.append(dict(file_id=path.name, folder=entry["directoryLabel"], **scan))
    print("Telkom verified", len(rows), "of", len(entries))
    if rows:
        other = pd.DataFrame(rows)
        valid = pcos[pcos.phash != ""]
        group(other, valid.reset_index(drop=True))
        other["reference_row"] = [valid.index[i] if i >= 0 else -1 for i in other.reference_row]
        matches = other[other.reference_distance <= 4]
        print("Telkom distances", matches.reference_distance.value_counts().to_dict())
        print(pd.crosstab(matches.folder, pcos.loc[matches.reference_row, "target"].values))
        comparable = (matches.folder.str.endswith("/pco").values !=
                      (pcos.loc[matches.reference_row, "target"].values == "Visible"))
        print("Different category signals", comparable.sum())
        near = pcos.index.isin(matches.reference_row)
        pcos.loc[near & (pcos.status == "candidate"), "status"] = "telkom_review"
        other.to_csv(ROOT / "telkom_manifest.csv", index=False)
        print("Telkom distinct, unreadable, exact PCOSGen matches, close PCOSGen matches",
              other.sha256.nunique(), (other.phash == "").sum(),
              other.sha256.isin(pcos.sha256).sum(), (other.reference_distance <= 4).sum())


def audit():
    rows = []
    archives = {}
    for kind, (_, checksum) in RECORDS.items():
        path = ROOT / (kind + ".zip")
        if hashlib.md5(path.read_bytes()).hexdigest() != checksum:
            raise ValueError("Unexpected archive")
        archives[kind] = ZipFile(path)
        for name, pair, data in records(kind, archives[kind]):
            general, target = pair if len(pair) == 2 else ("", "")
            rows.append(dict(origin=kind, path=name, general=general, target=target, **inspect(data)))
    frame = classify(pd.DataFrame(rows))
    reference = pd.read_csv(ROOT.parents[1] / "processed/splits.csv", dtype=str)
    pairs = group(frame, reference)
    print("Initial status", pd.crosstab(frame.origin, frame.status))
    print("Conflict hashes", frame[frame.status == "conflict"].sha256.nunique())
    frame.loc[(frame.status == "candidate") & ((frame.reference_distance <= 4) |
              frame.md5.isin(reference.md5)), "status"] = "external_review"
    # An ambiguous link anywhere in a tight component holds the component.
    suspect = frame.loc[~frame.status.isin(["candidate", "exact_copy"]), "group"]
    mixed = frame.groupby("group").target.transform("nunique") > 1
    frame.loc[(frame.status == "candidate") & (frame.group.isin(suspect) | mixed), "status"] = "group_review"
    # Keep visually similar files distinct in the manifest. Hold unresolved pairs.
    diff = frame.sha256.values[pairs.a] != frame.sha256.values[pairs.b]
    flagged = set(pairs.a[diff]) | set(pairs.b[diff])
    frame.loc[(frame.status == "candidate") & frame.index.isin(flagged), "status"] = "pair_review"
    print(frame.status.value_counts(), pd.crosstab(frame.status, frame.target))
    print(frame.groupby(["origin", "target"])[["brightness", "contrast", "dark_border", "bright_border"]].median().to_string())
    print("Shapes", frame.groupby("origin")[["width","height"]].apply(lambda x: len(x.drop_duplicates())))
    print("Groups", frame.group.nunique(), frame.group.value_counts().max())
    print("Kaggle flags", (frame.reference_distance <= 4).sum(), frame.md5.isin(reference.md5).sum())
    audit_telkom(frame)
    frame.loc[(frame.status == "candidate") & (frame.reference_distance <= 10), "status"] = "weak_external_review"
    print("Final", frame.status.value_counts())
    print("Remaining", pd.crosstab(frame[frame.status == "candidate"].origin, frame.target))
    frame.to_csv(ROOT / "manifest.csv", index_label="row")
    pairs.to_csv(ROOT / "pairs.csv", index=False)
    frame[frame.status != "candidate"].to_csv(ROOT / "quarantine.csv", index_label="row")
    review(frame, pairs, archives)
    for archive in archives.values():
        archive.close()
    return frame


if __name__ == "__main__":
    audit()
