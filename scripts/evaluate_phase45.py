"""Run the production upload entry point on a frozen set. No history writes."""
import os
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory

from scripts.prepare_phase45 import BASE, OUT, digest, read, write, preserve


def analyze(r):
    import cv2
    from ovanet.uploads import analyze_upload, UploadError
    cv2.setNumThreads(1)
    data = (BASE / r["file"]).read_bytes()
    if digest(data) != r["sha256"]:
        raise ValueError("Changed input")
    start = time.perf_counter()
    try:
        scan = analyze_upload(data)
        result = scan.result
        f = result.fusion
        out = dict(status="accepted", band=f.band, score=f.risk_score, model=f.model_version,
                   quality="pass" if result.quality.ok else "flag", warnings=" | ".join(result.quality.reasons),
                   scoring=result.graph.n, viewer=len(scan.candidates.follicles),
                   areas=json.dumps([float(x.area_px) for x in scan.candidates.follicles]),
                   **{k:float(v) for k,v,_ in f.inputs})
    except UploadError as exc:
        out = dict(status="rejected", reason=str(exc))
    except Exception as exc:
        out = dict(status="failure", reason=type(exc).__name__)
    return dict(out, seconds=round(time.perf_counter() - start, 5))


def decision(r):
    if r["status"] != "accepted":
        return r["status"]
    if r["band"] == "MODERATE":
        return "indeterminate"
    if r["source"] not in ("Original", "Reference") or not r["split"] or r["conflict"] == "True":
        return "unscored"
    return "correct" if (r["band"] == "HIGH") == (r["label"] == "infected") else "incorrect"


def frozen(name):
    path = OUT / (name + ".csv")
    if digest(path.read_bytes()) != path.with_suffix(".sha256").read_text():
        raise ValueError("Frozen manifest changed")
    return read(path)


def run(name):
    frozen("answers")
    rows = frozen(name)
    if (OUT / (name + "_results.csv")).exists():
        print(name, "already evaluated")
        return
    unique = {r["sha256"]: r for r in rows if r["file"] and r.get("review") != "Unsupported format"}
    cache = {}
    for prior in ["local", "Original", "Hospital", "XAI"]:
        path = OUT / (prior + "_results.csv")
        if path.exists() and prior != name:
            for item in read(path):
                if item["status"] in ("accepted", "rejected"):
                    cache[item["sha256"]] = {k:v for k,v in item.items() if k not in ("id","sha256","decision","reuse")}
    pending = [r for h,r in unique.items() if h not in cache]
    print(name, len(pending), flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, (r, result) in enumerate(zip(pending, pool.map(analyze, pending, chunksize=12))):
            cache[r["sha256"]] = result
            if i % 500 == 0:
                print(i, flush=True)
    ids = {r["id"] for r in pending}
    result = []
    for r in rows:
        values = cache.get(r["sha256"], dict(status="excluded", reason=r["review"]))
        result.append(dict(id=r["id"], sha256=r["sha256"], reuse=r["id"] not in ids and r["sha256"] in cache,
                           decision=decision({**r, **values}), **values))
    write(OUT / (name + "_results.csv"), result)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        os.environ["OVANET_HISTORY_DB"] = tmp + "/isolated.sqlite3"
        for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[key] = "1"
        for name in sys.argv[1:]:
            run(name)
