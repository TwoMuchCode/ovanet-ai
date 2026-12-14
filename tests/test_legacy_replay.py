import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ovanet.fusion.model import FEATURE_COLS, predict
from ovanet.pipeline import analyze_fusion_v2_legacy


def test_legacy_reference_parity():
    data = Path(__file__).resolve().parents[1] / "data"
    saved = pd.read_csv(data / "processed/features_v2.csv")
    assert saved.columns[4:].tolist() == FEATURE_COLS
    table = saved.merge(pd.read_csv(data / "processed/splits.csv"),
                        validate="one_to_one").set_index("md5")
    paths = sorted((data / "gold_test_annotations/images").glob("*.jpg"))
    assert len(paths) == 15
    for path in paths:
        content = path.read_bytes()
        row = table.loc[hashlib.md5(content).hexdigest(), FEATURE_COLS].astype(float)
        result = analyze_fusion_v2_legacy(content)
        actual = [getattr(result.radiomics, k[4:]) if k.startswith("rad_")
                  else result.graph.stats[k[6:]] for k in FEATURE_COLS]
        np.testing.assert_allclose(actual, row, rtol=0, atol=1e-5)
        expected = predict(row.to_dict())
        assert result.fusion.band == expected.band
        assert abs(result.fusion.risk_score - expected.risk_score) < 1e-5
        assert "Experimental" in result.warnings[-1]


def test_legacy_invalid_image():
    with pytest.raises(ValueError, match="Unreadable"):
        analyze_fusion_v2_legacy(b"invalid")
