from io import BytesIO
from zipfile import ZipFile

import pytest

from scripts import evaluate_phase45 as evaluation
from scripts import prepare_phase45 as prep
from scripts.report_phase45 import summary


def test_no_archive_path_extraction(tmp_path):
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        archive.writestr("../outside.jpg", b"image")
    with ZipFile(stream) as archive:
        entry = archive.infolist()[0]
        assert prep.safe_read(archive, entry) == b"image"
        entry.file_size = 40_000_000
        with pytest.raises(ValueError):
            prep.safe_read(archive, entry)
    assert not (tmp_path / "outside.jpg").exists()


def test_frozen_inputs_fail_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(prep, "OUT", tmp_path)
    monkeypatch.setattr(evaluation, "OUT", tmp_path)
    prep.freeze("sample.csv", [{"a":"1"}])
    assert evaluation.frozen("sample") == [{"a":"1"}]
    with pytest.raises(ValueError):
        prep.freeze("sample.csv", [{"a":"2"}])
    (tmp_path / "sample.csv").write_text("a\n3")
    with pytest.raises(ValueError):
        evaluation.frozen("sample")


def test_decisions_preserve_source_meaning():
    row = dict(status="accepted", band="HIGH", label="notinfected",
               source="Original", split="test", conflict="False")
    assert evaluation.decision(row) == "incorrect"
    assert evaluation.decision(dict(row, band="LOW")) == "correct"
    assert evaluation.decision(dict(row, band="MODERATE")) == "indeterminate"
    for source in ["XAI", "PCOSGen", "Hospital", "Telkom", "Unsupported"]:
        assert evaluation.decision(dict(row, source=source)) == "unscored"
    assert evaluation.decision(dict(row, status="rejected")) == "rejected"


def test_coverage_and_moderates():
    sample = [dict(status="accepted", label=label, band=band, score=score)
              for label,band,score in [("infected","HIGH",70), ("notinfected","HIGH",60),
                                        ("infected","MODERATE",40)]]
    sample.append(dict(status="rejected"))
    result = summary("test", sample, True)
    assert result["Accuracy"] == .5 and result["AUROC"] == .5
    assert result["Rejection rate"] == .25 and result["Decisive / submitted"] == .5
    assert "Accuracy" not in summary("different target", sample)


def test_real_screening_and_digest(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "BASE", tmp_path)
    content = BytesIO()
    prep.Image.new("L", (256, 256), 127).save(content, format="PNG")
    (tmp_path / "blank.png").write_bytes(content.getvalue())
    row = dict(file="blank.png", sha256=prep.digest(content.getvalue()))
    result = evaluation.analyze(row)
    assert result["status"] == "rejected" and "score" not in result
    with pytest.raises(ValueError):
        evaluation.analyze(dict(row, sha256="modified"))
