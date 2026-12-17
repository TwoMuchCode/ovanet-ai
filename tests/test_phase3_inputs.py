from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from ovanet import uploads
from ovanet.checklist import evaluate_checklist
from ovanet.contracts import ClinicalInput
from ovanet.fusion import model
from ovanet.pipeline import analyze_fusion_v2_legacy

SAMPLES = Path(__file__).resolve().parents[1] / "data/gold_test_annotations/images"


def encoded(a, fmt="PNG"):
    stream = BytesIO()
    Image.fromarray(a).save(stream, format=fmt)
    return stream.getvalue()


def test_invalid_uploads_never_predict(monkeypatch):
    monkeypatch.setattr(uploads, "legacy_from_preprocessed", lambda *_: pytest.fail("prediction ran"))
    gray = np.full((256, 256), 100, np.uint8)
    for content, message in [
        (b"", "empty"), (b"bad", "readable"), (encoded(gray)[:50], "readable"),
        (encoded(gray, "GIF"), "readable"), (b"x" * (uploads.MAX_BYTES + 1), "10 MiB"),
        (encoded(gray[:127]), "128"), (encoded(np.zeros((128, 8193), np.uint8)), "8192"),
        (encoded(np.zeros((3500, 3500), np.uint8)), "megapixels"),
        (encoded(gray), "uniform"), (encoded(gray + np.indices(gray.shape)[0].astype("uint8") % 3), "uniform"),
        (encoded(gray * 0 + 4), "dark"), (encoded(gray * 0 + 251), "bright"),
        (encoded(np.tile(np.arange(256, dtype=np.uint8), (256, 1))), "sharp"),
        (encoded(np.where(gray == 99, 0, np.indices(gray.shape)[0] % 2 * 255).astype("uint8")), "levels"),
        (encoded(np.stack([gray, gray*0, gray*0], axis=2) + np.indices(gray.shape)[0][:,:,None].astype("uint8") % 80), "color"),
    ]:
        with pytest.raises(uploads.UploadError, match=message):
            uploads.analyze_upload(content)


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
@pytest.mark.parametrize("shape", [(128, 128), (320, 450), (600, 350)])
def test_noise_stops_before_detection(monkeypatch, fmt, shape):
    def unexpected(*args, **kwargs):
        pytest.fail("Rejected input reached the detector")

    monkeypatch.setattr(uploads, "detect_follicles", unexpected)
    rng = np.random.default_rng(531)
    for pixels in (rng.integers(0, 256, shape, dtype=np.uint8),
                   rng.normal(100, 25, shape).clip(0, 255).astype(np.uint8)):
        with pytest.raises(uploads.UploadError, match="random noise"):
            uploads.analyze_upload(encoded(pixels, fmt))


def test_noise_with_margins_or_smoothing():
    import cv2
    pixels = np.random.default_rng(61).integers(0, 256, (360, 500), dtype=np.uint8)
    for a in (np.pad(pixels, 55, constant_values=18), cv2.GaussianBlur(pixels, (7, 7), 1.5)):
        with pytest.raises(uploads.UploadError, match="random noise"):
            uploads.analyze_upload(encoded(a))


def test_flat_palette_drawing():
    levels = np.arange(18, 238, 20, dtype=np.uint8)
    chart = np.tile(np.repeat(levels, 19), (250, 1))
    with pytest.raises(uploads.UploadError, match="foreground tones"):
        uploads.analyze_upload(encoded(chart))


def test_quality_warning_and_empty_candidates():
    rng = np.random.default_rng(8)
    raw = rng.integers(10, 25, (128, 128), dtype=np.uint8)
    with pytest.raises(uploads.UploadError):
        uploads.analyze_upload(encoded(raw))
    low = rng.integers(6, 29, (128, 128), dtype=np.uint8)
    low = np.repeat(low[:, ::2], 2, axis=1)
    low[:40] //= 2
    scan = uploads.analyze_upload(encoded(low))
    assert not scan.prep.quality.ok
    assert "Low resolution" in str(scan.result.warnings)
    assert scan.graph.n == len(scan.candidates.follicles) == 0
    assert not scan.graph.edges


def test_active_explanations_and_separation():
    raw = (SAMPLES / "img_0_1195.jpg").read_bytes()
    scan = uploads.analyze_upload(raw)
    r = scan.result
    assert r.detector_version == "8eaa328" and scan.graph.n != r.graph.n
    assert r.fusion == analyze_fusion_v2_legacy(raw).fusion
    names, values, terms = zip(*r.fusion.inputs)
    assert list(names) == model.FEATURE_COLS
    assert values[5] == r.graph.n
    coefs = np.mean([c.estimator.coef_[0] for c in model._model.calibrated_classifiers_], axis=0)
    x = model._scaler.transform(np.asarray([values], dtype=np.float32))
    np.testing.assert_allclose(terms, x[0] * coefs)
    assert r.fusion.risk_score == pytest.approx(100 * model._model.predict_proba(x)[0, 1])


@pytest.mark.parametrize("age,years", [(None, None), (19, 9), (20, 8), (32, None), (22, 25), (12, 0)])
def test_ultrasound_excluded(age, years):
    result = evaluate_checklist(ClinicalInput(age=age, years_since_menarche=years, reproductive_age=True,
                                              professional_pcom=True, amh=99, lh_fsh=99))
    assert not result["adult_context"] and not result["criteria_met"]
    assert len(result["criteria_unknown"]) == 2 and not result["reported_absent"]


def test_adult_history():
    result = evaluate_checklist(ClinicalInput(age=30, years_since_menarche=16, reproductive_age=True,
                                              professional_pcom=True, hyperandrogenism=False))
    assert result["adult_context"]
    assert len(result["criteria_unknown"]) == len(result["reported_absent"]) == len(result["criteria_met"]) == 1


def test_nonfatal_quality_flags():
    ramp = np.tile(np.arange(256, dtype=np.uint8), (256, 1))
    ramp[::2] = np.minimum(ramp[::2], 254) + 1
    mild = uploads.screen(np.repeat(ramp[:, :, None], 3, axis=2))
    assert 2 <= mild.quality.blur_var < 10 and not mild.quality.ok
    for start in [6, 231]:
        a = np.random.default_rng(2).integers(start, start + 16, (256, 256), dtype=np.uint8)
        assert "exposure" in str(uploads.screen(np.repeat(a[:, :, None], 3, axis=2)).quality.reasons)
    color = np.repeat(ramp[:, :, None], 3, axis=2)
    color[:20] = [255, 0, 0]
    assert "Color overlays" in str(uploads.screen(color).quality.reasons)
    with pytest.raises(uploads.UploadError, match="8-bit"):
        uploads.decode(encoded(ramp.astype(np.uint16)))
    with pytest.raises(uploads.UploadError, match="Transparent"):
        uploads.decode(encoded(np.zeros((256, 256, 4), dtype=np.uint8)))


def test_all_active_reference_scores():
    for path in SAMPLES.glob("*.jpg"):
        content = path.read_bytes()
        result = uploads.analyze_upload(content).result
        assert result.fusion.model_version == "fusion-v2-radiomics-graph-only"
        assert result.fusion == analyze_fusion_v2_legacy(content).fusion


def test_flat_graphics_rejected_before_fusion(monkeypatch):
    monkeypatch.setattr(uploads,"legacy_from_preprocessed", lambda *_:pytest.fail("Called Fusion"))
    y, x = np.indices((256,256))
    for im in [(x + y) % 256, (x * 2 + y) % 256]:
        with pytest.raises(uploads.UploadError, match="local detail"):
            uploads.analyze_upload(encoded(im.astype(np.uint8)))
