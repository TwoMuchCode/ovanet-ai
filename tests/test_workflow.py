"""Synthetic inputs exercise application plumbing, never clinical performance."""
from io import BytesIO
from pathlib import Path
import subprocess
import sys

from scripts.synthetic import structured_texture
import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

from ovanet.pipeline import analyze
from ovanet.report import generate_pdf_report


def png(seed):
    buf = BytesIO()
    pixels = np.random.default_rng(seed).integers(0, 256, (256, 256), dtype=np.uint8)
    Image.fromarray(structured_texture(pixels)).save(buf, format="PNG", compress_level=0)
    return buf.getvalue()


def test_inference_from_another_directory(tmp_path):
    subprocess.run([sys.executable, "-c", """
import numpy as np, sys
from ovanet.pipeline import analyze
result = analyze(np.zeros((256, 256), dtype=np.uint8))
assert not result.quality.ok and result.warnings
assert not result.is_mock and result.fusion.model_version.startswith('fusion-v2')
assert 'torch' not in sys.modules
"""], cwd=tmp_path, check=True)


def test_image_to_report():
    result = analyze(np.array(Image.open(BytesIO(png(42)))))
    assert result.graph.n == len(result.vision.follicles)
    assert 0 <= result.fusion.risk_score <= 100
    assert result.fusion.top_features
    pdf = generate_pdf_report(result, "<sample> & test")
    assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")


def test_streamlit_upload_checklist_and_visits():
    app = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app), default_timeout=30).run()
    assert not at.exception and not at.error
    at.file_uploader(key="single").upload("bad.png", b"invalid", "image/png").run()
    assert "readable PNG" in at.error[0].value
    assert not at.get("download_button")
    a, b = png(1), png(2)
    assert a != b and len(a) == len(b)
    at.file_uploader(key="single").clear().upload("sample.png", a, "image/png").run()
    assert not at.exception and not at.error
    assert len(at.get("download_button")) == 1
    assert len(at.tabs) == 5
    at.selectbox(key="cycle").select("Yes")
    at.button[0].click().run()
    assert at.session_state["_checklist"]["criteria_met"]
    at.file_uploader(key="v1").upload("sample.png", a, "image/png")
    at.file_uploader(key="v2").upload("sample.png", b, "image/png").run()
    assert not at.exception and not at.error
    assert len(at.session_state["_cache"]) == 2
    assert any("Demo pair" in m.value for m in at.markdown)
