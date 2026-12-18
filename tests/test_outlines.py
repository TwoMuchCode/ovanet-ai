import cv2
import numpy as np
import pytest

from ovanet.evaluation.eval_detector import grid_points, polygon_to_mask
from ovanet.evaluation.outline_study import measure
from ovanet.outline import boundaries, outlines
from scripts.phase53_transfer import components


def test_nonsquare_annotation_mapping():
    points = grid_points([[200,100], [400,100], [400,200]], 400, 200)
    assert np.allclose(points[0], [128,128], atol=.5)
    assert points.max() == 255
    assert polygon_to_mask(points)[130,200]
    with pytest.raises(ValueError):
        grid_points([], 0, 200)


def test_instances_and_one_to_one_matching():
    raw = np.full((256,256), .55, np.float32)
    for x in (72,144):
        cv2.circle(raw, (x,128), 12, .05, -1)
    original = raw.copy()
    labels = outlines(raw, np.ones_like(raw))
    assert len(boundaries(labels)) == 2
    assert np.array_equal(raw, original)
    target = labels == 1
    values = measure(labels, [target, target])
    assert values["tp50"] == 1
    assert measure(labels, [])["empty_fp"] == 2
    assert not boundaries(outlines(raw, np.zeros_like(raw)))


def test_transitive_groups():
    assert len(set(components([0, 1023, 1048575]))) == 1
