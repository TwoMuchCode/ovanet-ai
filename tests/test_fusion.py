# tests/test_fusion.py
import numpy as np
from ovanet.fusion.model import predict

def test_predict_returns_valid_fusion_result():
    from ovanet.fusion.features import FEATURE_COLS
    result = predict(dict.fromkeys(FEATURE_COLS, 0.0))
    assert 0.0 <= result.risk_score <= 100.0
    assert result.band in ("LOW", "MODERATE", "HIGH")
    assert result.baseline_vote.label.startswith("paper baseline:")
