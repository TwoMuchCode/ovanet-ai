import numpy as np
import pandas as pd
import pytest

from scripts.phase53_model import fit, metrics


def test_probe_prevents_group_leakage_and_scales_on_training_only():
    x = np.array([[0.], [1.], [2.], [3.], [100.]])
    y = np.array([0, 0, 1, 1, 0])
    tr, te = np.arange(4), np.array([4])
    with pytest.raises(ValueError, match="Group leakage"):
        fit(x, y, np.array([1, 2, 3, 4, 1]), tr, te)
    clf = fit(x, y, np.arange(5), tr, te)
    assert clf[0].mean_[0] == pytest.approx(1.5)
    assert clf.predict(x[te]).shape == (1,)


def test_group_balancing_counts_repeated_frames_once():
    d = pd.DataFrame(dict(component=[0, 0, 1, 2], y=[0, 0, 0, 1],
                          decision=[0, 0, 1, 1], score=[.1, .1, .8, .9]))
    assert metrics(d)["accuracy"] == .75
    assert metrics(d, True)["accuracy"] == pytest.approx(2/3)
