import pandas as pd
import pytest

from scripts.recover_phase2c import assign, components
from scripts.baselines_phase2c import metrics


def test_linked_frames_stay_in_one_fold():
    links = pd.DataFrame({"a": [0, 1, 4], "b": [1, 2, 5]})
    ids = components(18, links)
    assert ids[0] == ids[2]
    d = pd.DataFrame({"component": ids, "target": ["Visible", "Not-visible"] * 9})
    result = assign(d)
    assert result.fold.nunique() == 3
    assert result.groupby("component").fold.nunique().max() == 1
    assert result.fold.equals(assign(d).fold)


def test_invalid_class_coverage():
    d = pd.DataFrame({"component": range(8), "target": ["Visible"] + ["Not-visible"] * 7})
    with pytest.raises(ValueError, match="class coverage"):
        assign(d)


def test_all_negative_predictions():
    import numpy as np
    result = metrics(np.array([0, 0, 1]), np.zeros(3))
    assert result["tn"] == 2 and result["fn"] == 1
    assert result["recall"] == result["f1"] == 0
    assert result["auc"] == 0.5
