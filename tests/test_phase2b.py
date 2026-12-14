from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ovanet.data.texture import texture_vector
from ovanet.fusion.features import RADIOMICS_COLS
from ovanet.pipeline import analyze
from scripts.audit_phase2b import classify, group, inspect


def test_reference_texture_matches_app():
    folder = Path(__file__).resolve().parents[1] / "data/gold_test_annotations/images"
    paths = sorted(folder.glob("*.jpg"))
    assert paths
    for path in paths:
        with Image.open(path) as image:
            live = analyze(np.array(image.convert("L"))).radiomics
        expected = [getattr(live, k[4:]) for k in RADIOMICS_COLS]
        np.testing.assert_allclose(texture_vector(path.read_bytes()), expected, atol=1e-5)


def test_hash_conflicts_hold_all_copies():
    assert inspect(b"invalid")["phash"] == ""
    rows = pd.DataFrame(dict(sha256=list("aabbc"), general=["Appears abnormal"] * 5,
                             target=["Visible", "Not-visible"] + ["Visible"] * 3,
                             phash=["0", "0", "1", "1", ""]))
    result = classify(rows)
    assert result.status.tolist() == ["conflict", "conflict", "candidate", "exact_copy", "unreadable"]


def test_similarity_is_a_link_not_an_exact_copy():
    rows = pd.DataFrame({"phash": ["0", "f", "ff", "ffff", ""]})
    links = group(rows, pd.DataFrame({"phash": ["0"]}))
    assert rows.group.nunique() == 3
    assert rows.group[0] == rows.group[2]
    assert rows.reference_distance.tolist() == [0, 4, 8, 16, 65]
    assert 8 in links.bits.values
