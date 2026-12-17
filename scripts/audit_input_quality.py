"""Replay incremental quality checks on frozen decisions and run live controls."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

from ovanet.input_quality import rejection_reason
from ovanet.uploads import analyze_upload, decode, UploadError
from scripts.phase46.controls import controls, fresh_controls
from scripts.phase46.prepare import HOME, ROOT, PACK, verify, sha


def replay(item):
    group, path, digest, accepted = item
    data = path.read_bytes()
    if sha(data) != digest:
        raise ValueError("Source checksum mismatch")
    return group, accepted, accepted and not rejection_reason(decode(data))


def stress():
    """Additional software challenges, kept separate from the 75 controls."""
    rng = np.random.default_rng(5207)
    for i in range(10):
        noise = rng.integers(0, 256, (320, 480), dtype=np.uint8)
        yield "JPEG noise", cv2.imencode(".jpg", noise, [cv2.IMWRITE_JPEG_QUALITY, 40+i*6])[1].tobytes()
        for name, image in [
            ("smoothed noise", cv2.GaussianBlur(noise, (7, 7), 1.5)),
            ("framed noise", cv2.copyMakeBorder(noise, 40, 40, 60, 60, cv2.BORDER_CONSTANT)),
        ]:
            yield name, cv2.imencode(".png", image)[1].tobytes()


def accepted(data):
    try:
        analyze_upload(data)
        return True
    except UploadError:
        return False


def main():
    cv2.setNumThreads(1)
    frozen = pd.read_csv(HOME / "website.csv").set_index(["source", "key"])
    assert frozen.index.is_unique
    base = ROOT / ".local/validation_collection"
    entries = []
    for name in ("local", "Original", "XAI", "Hospital"):
        df = pd.read_csv(base/"08_Research_Results"/(name+".csv"))
        for r in df.drop_duplicates("sha256").itertuples():
            if isinstance(r.file, str) and r.file.endswith((".jpg", ".png")):
                entries.append((r.source, base/r.file, r.sha256, frozen.at[(r.source, r.id), "website"]))
    for r in verify().itertuples():
        entries.append(("cohort", PACK/(r.key+".jpg"), r.sha256, frozen.at[("cohort", r.key), "website"]))
    totals = Counter()
    for filename in ("Normal_adult_kidney.jpg", "Ultrasonography_of_sludge_and_gallstones.jpg"):
        if not (HOME / "controls" / filename).is_file():
            raise FileNotFoundError("Restore the local Phase 4.6 controls before running this audit.")
    for group, key, data in [*controls(), *fresh_controls()]:
        before = frozen.at[(group, key), "website"]
        after = accepted(data)
        assert not after or before
        totals[group, before, after] += 1
    print("Live controls rejected:", sum(n for (_, _, ok), n in totals.items() if not ok), "/", totals.total())
    print("Additional challenges (10 each), accepted:", Counter(k for k, data in stress() if accepted(data)))
    assert len(entries) + totals.total() == len(frozen)
    with ThreadPoolExecutor(4) as pool:
        totals.update(pool.map(replay, entries))
    print("Source / total / previous accepted / new accepted")
    for group in sorted({k[0] for k in totals}):
        kept = totals[group, True, True]
        previous = kept + totals[group, True, False]
        print(group, previous + totals[group, False, False], previous, kept)


if __name__ == "__main__":
    main()
