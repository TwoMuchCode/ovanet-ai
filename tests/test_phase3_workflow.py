from base64 import a85decode
from pathlib import Path
import re
import zlib

from streamlit.testing.v1 import AppTest

from ovanet import uploads
from ovanet.report import generate_pdf_report

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data/gold_test_annotations/images"


def app():
    return AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=30).run()


def test_report_matches_both_detectors():
    scan = uploads.analyze_upload((SAMPLES / "img_0_1195.jpg").read_bytes())
    result = scan.result
    pdf = generate_pdf_report(result, display_count=scan.graph.n)
    assert pdf.startswith(b"%PDF") and pdf.rstrip().endswith(b"%%EOF")
    streams = re.findall(rb"\bstream\r?\n(.*?)endstream", pdf, re.S)
    body = b" ".join(zlib.decompress(a85decode(stream.strip(), adobe=True)) for stream in streams)
    for value in [result.fusion.model_version, result.detector_version, "e9d9555",
                  f"{result.fusion.risk_score:.0f} / 100", "Scoring candidates", "Viewer candidates",
                  f"({result.graph.n})", f"({scan.graph.n})", "clinical probabilities"]:
        assert value.encode() in body
    assert b"Risk Score" not in body


def test_replacement_failure_and_retry(monkeypatch):
    at = app()
    raw = (SAMPLES / "img_0_1195.jpg").read_bytes()
    at.file_uploader(key="single").upload("sample.jpg", raw, "image/jpeg").run()
    assert not at.exception and len(at.get("download_button")) == 1
    result = next(iter(at.session_state["_cache"].values())).result
    assert result.detector_version == "8eaa328"
    at.run()
    assert next(iter(at.session_state["_cache"].values())).result.fusion == result.fusion
    at.file_uploader(key="single").clear().upload("sample.jpg", b"bad", "image/jpeg").run()
    assert at.error and not at.tabs and not at.get("download_button")
    assert not at.session_state["_cache"]

    def fail(*_):
        raise RuntimeError("internal details")
    with monkeypatch.context() as patch:
        patch.setattr(uploads, "legacy_from_preprocessed", fail)
        at.file_uploader(key="single").clear().upload("sample.jpg", raw, "image/jpeg").run()
        assert "Analysis failed" in at.error[0].value
        assert "internal details" not in at.error[0].value
        assert not at.get("download_button") and not at.tabs
    at.run()
    assert not at.exception and len(at.get("download_button")) == 1
    at.file_uploader(key="single").clear().run()
    assert not at.get("download_button") and not at.tabs


def test_eligibility_change_clears_history():
    at = app()
    assert all(w.key != "pcom" for w in at.selectbox)
    at.number_input(key="age").set_value(30)
    at.number_input(key="years").set_value(16.0)
    at.selectbox(key="stage").select("Yes").run()
    at.selectbox(key="pcom").select("Yes")
    at.button[0].click().run()
    assert at.session_state["_checklist"]["adult_context"]
    at.number_input(key="age").set_value(17)
    at.number_input(key="years").set_value(4.0).run()
    assert "_checklist" not in at.session_state
    assert all(w.key != "pcom" for w in at.selectbox)
    at.button[0].click().run()
    assert not at.session_state["_checklist"]["criteria_met"]
    at.button[1].click().run()
    assert "_checklist" not in at.session_state and at.number_input(key="age").value is None
