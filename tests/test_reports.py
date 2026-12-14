from base64 import a85decode
import zlib
import re
from scripts.sample_reports import samples
from ovanet.assessment import snapshot
from ovanet.history import History
from ovanet.report import report, comparison_report
from ovanet.uploads import analyze_upload
from tests.test_workflow import png


def test_rendered_structure():
    docs = dict(samples())
    pages = {key: len(re.findall(rb"/Type\s*/Page\b", pdf)) for key, pdf in docs.items()}
    assert pages["long"] > pages["full"] > pages["short"] >= 2
    assert pages["comparison"] == 3
    assert b"/Subtype /Image" not in docs["short"]
    # ReportLab reuses identical image objects when no candidates are found.
    streams = re.findall(rb"\bstream\r?\n(.*?)endstream", docs["full"], re.S)
    body = b" ".join(zlib.decompress(a85decode(s.strip(), adobe=True)) for s in streams)
    assert len(re.findall(rb"/FormXob\.\w+ Do", body)) == 5
    assert b"Independent clinical checklist" in body and b"Unknown" in body


def test_saved_report_without_inference(tmp_path, monkeypatch):
    scan = analyze_upload(png(13))
    data = snapshot(scan.result, scan=scan)
    path = tmp_path / "history.sqlite"
    History(path).save(data)
    monkeypatch.setattr("ovanet.pipeline.analyze", lambda *args: 1 / 0)
    saved, images = History(path).get(data["id"])
    assert not images and saved["clinical"] is None
    assert report(saved, images).startswith(b"%PDF")
    other = dict(saved, id="other", model="incompatible")
    assert comparison_report(saved, other).startswith(b"%PDF")
