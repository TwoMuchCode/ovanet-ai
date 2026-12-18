from base64 import b64encode
from hashlib import sha256

import pytest

from scripts import portfolio_export


def test_unreviewed_video_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(portfolio_export, "LOCAL", tmp_path)
    (tmp_path / "OvaNet.mp4").write_bytes(b"edited")
    with pytest.raises(ValueError, match="SHA256"):
        portfolio_export.render(sha256(b"reviewed").hexdigest())


def test_export_excludes_neighboring_files(tmp_path, monkeypatch):
    monkeypatch.setattr(portfolio_export, "LOCAL", tmp_path)
    movie = b"reviewed video"
    secret = b"private history"
    (tmp_path / "OvaNet.mp4").write_bytes(movie)
    (tmp_path / "assessment.sqlite3").write_bytes(secret)
    html = portfolio_export.render(sha256(movie).hexdigest())
    assert b64encode(movie).decode() in html
    assert "{{" not in html and "default-src 'none'" in html
    assert b64encode(secret).decode() not in html
    assert secret.decode() not in html
    assert html.count("base64,") == 3
    assert not any(tag in html.lower() for tag in ("<script", "<iframe", "<form", "<input"))
