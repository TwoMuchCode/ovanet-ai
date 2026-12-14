# tests/test_pipeline.py
import numpy as np
from PIL import Image
from ovanet.pipeline import analyze
from pathlib import Path

def test_pipeline_on_real_sample():
    data = Path(__file__).resolve().parents[1] / "data"
    sample_path = data / "raw/pcos_primary/data/train/infected/img_0_9172.jpg"
    if not sample_path.exists():
        sample_path = data / "gold_test_annotations/images/img_0_1195.jpg"
    with Image.open(sample_path) as source:
        img = np.array(source.convert("L"))
    result = analyze(img)
    assert result.is_mock is False
    assert 0.0 <= result.fusion.risk_score <= 100.0
    assert result.fusion.model_version == "fusion-v2-radiomics-graph-only"
    assert result.vision.seg_method == "classical"
