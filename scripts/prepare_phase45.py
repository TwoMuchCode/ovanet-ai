"""Local-only validation collections. Never extract an archive member by its path."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
from collections import defaultdict, Counter
import csv
import hashlib
import json
import random
import re

import cv2
import imagehash
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
OLD = RAW / "phase2b"
NEW = RAW / "phase45"
BASE = ROOT / ".local/validation_collection"
FOLDERS = ["Normal", "Polycystic_Appearance", "Other_Abnormalities", "Different_Scanners",
           "Low_Quality_USG", "Unsupported_Images", "Blind_Test", "Research_Results",
           "Review_Required", "Complete_Datasets", "Demonstration"]
F = {i: BASE / f"{i:02}_{name}" for i, name in enumerate(FOLDERS, 1)}
OUT = F[8]
SEED = 45017


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def preserve(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Refusing to overwrite {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(data)


def write(path, rows):
    from io import StringIO
    buf = StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)
    preserve(path, buf.getvalue().encode("utf-8-sig"))


def safe_read(z, info):
    if info.file_size > 32_000_000 or info.flag_bits & 1:
        raise ValueError("Oversized or encrypted member")
    return z.read(info)


def sources():
    pcos = {(r["origin"], r["path"]): r for r in read(OLD / "manifest.csv")}
    for origin in ("train", "test"):
        with ZipFile(OLD / (origin + ".zip")) as z:
            for item in z.infolist():
                if item.filename.lower().endswith(".jpg"):
                    r = pcos.pop((origin, item.filename))
                    yield "PCOSGen", origin, item.filename, r["target"], r["general"], safe_read(z, item), r
    assert not pcos
    for r in read(OLD / "telkom_manifest.csv"):
        origin, label = r["folder"].split("/")
        yield "Telkom", origin, r["file_id"], label, "", (OLD / r["file_id"]).read_bytes(), r
    for r in read(DATA / "annotations/gold_test15_list.csv"):
        name = Path(r["path"]).name
        yield "Reference", "gold15", name, r["label"], "", (DATA / "gold_test_annotations/images" / name).read_bytes(), {}
    for i in range(5):
        buf = BytesIO()
        a = np.zeros((256, 256, 3), dtype=np.uint8)
        if i == 1:
            a[:] = 120
        if i == 2:
            a = a[:64, :64]
        if i == 3:
            a[:, :, 0] = 255
            a[:, :, 1] = np.arange(256)
        if i == 4:
            a[:] = (np.indices((256, 256)).sum(axis=0) % 256)[:, :, None]
        Image.fromarray(a).save(buf, format="PNG")
        yield "Unsupported", "generated", str(i), ["black", "blank", "tiny", "color", "gradient"][i], "", buf.getvalue(), {}


def closest(ph, refs):
    return min(((ph ^ h).bit_count(), i) for h, i in refs)



def incoming(source):
    import openpyxl
    with ZipFile(NEW / (source + ".zip")) as z:
        if source == "Hospital":
            entry = next(i for i in z.infolist() if i.filename.endswith(".xlsx"))
            wb = openpyxl.load_workbook(BytesIO(safe_read(z, entry)), read_only=True, data_only=True)
            values = list(wb.active.values)
            assert values[0][27] == "Diagnosis" and len(values) == 224
            diagnoses = {str(row[0]).strip().upper().removeprefix("P").strip(): str(row[27] or "unknown") for row in values[1:]}
        for item in z.infolist():
            if item.is_dir() or not item.filename.lower().endswith((".jpg", ".png", ".jpeg", ".heic")):
                continue
            parts = item.filename.split("/")
            label = parts[-2]
            if source == "Hospital":
                key = parts[-2].removeprefix("P")
                label = "record_only"
                origin = "private_review"
                general = diagnoses.get(key, "unlinked")
            else:
                origin = parts[-3] if source == "Original" else "unsplit"
                general = ""
                if label not in ("noninfected", "infected", "notinfected"):
                    raise ValueError("Unknown label")
            yield source, origin, item.filename, label, general, safe_read(z, item), {}


def inventory(batch="local"):
    splits = read(DATA / "processed/splits.csv")
    train = [(int(r["phash"], 16), i) for i, r in enumerate(splits) if r["split"] == "train"]
    assert len(train) == 1345
    split = {r["md5"]: r["split"] for r in splits}
    labels = defaultdict(set)
    for r in read(DATA / "processed/manifest.csv"):
        labels[r["md5"]].add(r["label"])
    groups = {r["row"]: r for r in read(RAW / "phase2c/review.csv")}
    rows = []
    seen = {}
    for i, (source, origin, name, label, general, data, meta) in enumerate(sources() if batch == "local" else incoming(batch)):
        sha = digest(data)
        if meta and sha != meta["sha256"]:
            raise ValueError("Source mismatch")
        md5 = hashlib.md5(data).hexdigest()
        uid = f"{source}_{i:05}"
        r = dict(id=uid, source=source, origin=origin, original=name, label=label, general=general,
                 sha256=sha, md5=md5, split=split.get(md5, ""), conflict=len(labels[md5]) > 1,
                 duplicate_of=seen.get(sha, ""), file="", group="", review="", overlap="unresolved")
        rows.append(r)
        seen.setdefault(sha, uid)
        if name.lower().endswith(".heic"):
            dest = F[9] / "Hospital_HEIC" / (uid + ".heic")
            preserve(dest, data)
            r.update(review="Unsupported format", file=dest.relative_to(BASE).as_posix())
            continue
        try:
            with Image.open(BytesIO(data), formats=["JPEG", "PNG"]) as im:
                if im.width * im.height > 24000000:
                    raise ValueError("Too large")
                ext = ".jpg" if im.format == "JPEG" else ".png"
                gray = im.convert("L")
                ph = int(meta.get("phash") or str(imagehash.phash(gray)), 16)
                a = np.asarray(gray)
                border = np.concatenate([a[:20].ravel(), a[-20:].ravel(), a[:, :20].ravel(), a[:, -20:].ravel()])
                r.update(width=im.width, height=im.height, brightness=round(float(a.mean()), 2),
                         contrast=round(float(a.std()), 2), dark_edge=round(float((border < 15).mean()), 3),
                         bright_edge=round(float((border > 220).mean()), 3),
                         sharpness=round(float(cv2.Laplacian(cv2.resize(a, (256, 256)), cv2.CV_64F).var()), 3),
                         phash=f"{ph:016x}")
        except (OSError, ValueError, Image.DecompressionBombError):
            r["review"] = "Unreadable"
            continue
        bits, index = closest(ph, train)
        r.update(train_bits=bits, train_index=index, overlap="exact train" if r["split"] == "train"
                 else "close" if bits <= 4 else "possible" if bits <= 10 else "unresolved")
        if source == "PCOSGen":
            g = groups[meta["row"]]
            r.update(group="P" + g["component"], review=g["decision"], source_row=meta["row"])
        elif source == "Telkom":
            r.update(group="P" + groups[meta["reference_row"]]["component"], review="PCOSGen match")
        else:
            r["group"] = "Hash-" + r["phash"]
        # All output path components come from controlled categories and generated IDs.
        folder = F[6] if source == "Unsupported" else F[10] / source
        if source == "Hospital":
            folder = F[9] / "Hospital"
            r["review"] = "Patient-level record only. Privacy review required."
        for part in (origin, general if source != "Hospital" else "", label):
            if source != "Unsupported" and part:
                if not re.fullmatch(r"[a-zA-Z0-9 _-]+", part):
                    raise ValueError("Unsafe category")
                folder /= part
        path = folder / (uid + ext)
        preserve(path, data)
        r["file"] = path.relative_to(BASE).as_posix()
    return rows

def select(rows):
    rng = random.Random(SEED)
    pool = [r for r in rows if r["source"] == "PCOSGen" and r["review"] == "include" and r["train_bits"] > 10]
    rng.shuffle(pool)
    chosen, hashes, used = [], [], set()

    def pick(n, category, options):
        for r in options:
            ph = int(r["phash"], 16)
            if r["group"] in used or any((ph ^ h).bit_count() <= 10 for h in hashes):
                continue
            hashes.append(ph)
            used.add(r["group"])
            chosen.append(dict(r, category=category))
            n -= 1
            if n == 0:
                break

    pick(10, 5, sorted((r for r in pool if min(r["width"], r["height"]) < 256 or r["sharpness"] < 2
                         or r["contrast"] < 12), key=lambda r: r["sharpness"]))
    pick(10, 4, sorted(pool, key=lambda r: -abs(r["width"] / r["height"] - 1)))
    pick(30, 1, [r for r in pool if r["general"] == "Appears normal"])
    pick(30, 2, [r for r in pool if r["label"] == "Visible"])
    pick(15, 3, [r for r in pool if r["general"] == "Appears abnormal" and r["label"] == "Not-visible"])
    chosen.extend(dict(r, category=6) for r in rows if r["source"] == "Unsupported")
    # Extend the strict group-limited pool with distinct UI examples only.
    eligible = {x["row"] for x in read(RAW / "phase2c/review.csv")
                if x["status"] in ("candidate", "group_review", "pair_review")}
    extra = [r for r in rows if r.get("source_row") in eligible and r["train_bits"] > 10]
    rng.shuffle(extra)
    for category, goal, options in [
        (5, 10, sorted([r for r in extra if min(r["width"], r["height"]) < 256],
                       key=lambda r: r["sharpness"])),
        (2, 30, [r for r in rows if r["source"] == "Telkom" and r["label"] == "pco"] +
                [r for r in extra if r["label"] == "Visible"])]:
        for r in options:
            if sum(c["category"] == category for c in chosen) >= goal:
                break
            ph = int(r["phash"], 16)
            if any((ph ^ h).bit_count() <= 10 for h in hashes):
                continue
            hashes.append(ph)
            chosen.append(dict(r, category=category))
    rng.shuffle(chosen)
    for i, r in enumerate(chosen, 1):
        src = BASE / r["file"]
        manual = F[r["category"]] / src.name
        blind = F[7] / "Final" / f"USG_{i:03}{src.suffix}"
        for dest in (manual, blind):
            preserve(dest, src.read_bytes())
        r.update(manual=manual.relative_to(BASE).as_posix(), blind=blind.name)
    return chosen


def freeze(name, rows):
    path = OUT / name
    write(path, rows)
    preserve(path.with_suffix(".sha256"), digest(path.read_bytes()).encode())


if __name__ == "__main__":
    for folder in F.values():
        folder.mkdir(parents=True, exist_ok=True)
    import sys
    for name in sys.argv[1:]:
        if name not in {"Original", "Hospital", "XAI"}:
            raise ValueError(name)
        freeze(name + ".csv", inventory(name))
        print("Frozen", name, flush=True)
    if sys.argv[1:]:
        sys.exit(0)
    rows = inventory()
    group = select(rows)
    print(Counter(r["category"] for r in group))
    freeze("answers.csv", group)
    freeze("local.csv", rows)
    if not (OUT / "protocol.md").exists():
        preserve(OUT / "protocol.md", (ROOT / "docs/PHASE_4_5.md").read_bytes())
