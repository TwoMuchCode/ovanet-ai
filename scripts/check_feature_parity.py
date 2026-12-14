"""Read-only replay of the detector from OvaNet's pinned feature-generation commit."""
import hashlib
from pathlib import Path
import subprocess
from types import ModuleType

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from ovanet.fusion.model import FEATURE_COLS, predict
from ovanet.graph import build_graph
from ovanet.pipeline import analyze, analyze_fusion_v2_legacy
from ovanet.preprocessing import preprocess
from ovanet.radiomics import extract

ROOT = Path(__file__).resolve().parents[1]
REV = "8eaa328b1b194eedbb1c7a59220e71e2312a1390"


def replay():
    source = subprocess.check_output(["git", "show", REV + ":ovanet/detector.py"], cwd=ROOT)
    old = ModuleType("historical_detector")
    exec(compile(source, REV + ":ovanet/detector.py", "exec"), old.__dict__)
    data = ROOT / "data"
    table = pd.read_csv(data / "processed/splits.csv").merge(
        pd.read_csv(data / "processed/features_v2.csv"),
        on=["path", "label", "group_id", "split"], validate="one_to_one"
    ).set_index("md5")
    if not table.index.is_unique:
        raise ValueError("Ambiguous reference hashes")

    def vector(rad, graph):
        return np.array([getattr(rad, k[4:]) if k.startswith("rad_") else graph.stats[k[6:]]
                         for k in FEATURE_COLS])

    rows = []
    for path in sorted((data / "gold_test_annotations/images").glob("*.jpg")):
        saved = table.loc[hashlib.md5(path.read_bytes()).hexdigest(), FEATURE_COLS].astype(float)
        prep = preprocess(cv2.imread(str(path)))
        det = old.detect_follicles(prep.raw, enh=prep.enh)
        original = vector(extract(prep.raw, mask=det.ovary_mask),
                          build_graph(det.follicles, det.ovary_mask))
        with Image.open(path) as image:
            current = analyze(np.array(image.convert("L")))
        live = vector(current.radiomics, current.graph)
        legacy = analyze_fusion_v2_legacy(path.read_bytes())
        expected = predict(saved.to_dict())
        rows.append(dict(legacy_match=np.allclose(vector(legacy.radiomics, legacy.graph), saved,
                                                   atol=1e-5, rtol=0),
                         prediction_match=(legacy.fusion.band == expected.band and
                                           abs(legacy.fusion.risk_score - expected.risk_score) < 1e-5),
                         historical_match=np.allclose(original, saved, atol=1e-5, rtol=0),
                         texture_match=np.allclose(live[:5], saved.iloc[:5], atol=1e-5, rtol=0),
                         graph_match=np.allclose(live[5:], saved.iloc[5:], atol=1e-5, rtol=0),
                         band_changed=predict(saved.to_dict()).band != current.fusion.band))
    if not rows:
        raise RuntimeError("No local reference scans")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    checks = replay()
    print(len(checks), "scans")
    print(checks.sum())
    if not checks[["historical_match", "texture_match", "legacy_match", "prediction_match"]].all().all():
        raise SystemExit("Feature mismatch requires investigation")
