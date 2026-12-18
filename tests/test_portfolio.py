from base64 import b64encode
from hashlib import sha256

import pytest

from scripts.portfolio import portfolio_export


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


def test_narration_requires_its_own_review(tmp_path, monkeypatch):
    monkeypatch.setattr(portfolio_export, "LOCAL", tmp_path)
    (tmp_path / "OvaNet.mp4").write_bytes(b"silent")
    (tmp_path / "OvaNet-Narrated.mp4").write_bytes(b"voice")
    with pytest.raises(ValueError, match="SHA256"):
        portfolio_export.render(sha256(b"silent").hexdigest(), narrated=True)
    page = portfolio_export.render(sha256(b"voice").hexdigest(), narrated=True)
    assert "AI-narrated" in page
    assert b64encode(b"voice").decode() in page


def test_film_export_allowlist_and_transcript(tmp_path, monkeypatch):
    from scripts.portfolio import film_export

    template = film_export.ROOT / "docs/portfolio/film.html"
    monkeypatch.setattr(film_export, "ROOT", tmp_path)
    files = {
        "docs/portfolio/film.html": template.read_bytes(),
        ".local/portfolio/Behind-the-Score.mp4": b"film",
        ".local/film/film.vtt": b"WEBVTT\n\n00:00:00.1 --> 00:00:02.5\nA <script> cue.",
        ".local/film/previews/still-title.jpg": b"approved poster",
        ".local/film/unreviewed.jpg": b"private capture",
        "frontend/public/brand/ovanet-lockup.svg": b"brand",
    }
    for name, content in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    with pytest.raises(ValueError, match="SHA256"):
        film_export.render("unknown")
    html = film_export.render(sha256(b"film").hexdigest())
    assert b64encode(b"private capture").decode() not in html
    assert "A &lt;script&gt; cue." in html
    assert "<script" not in html and "{{" not in html
    assert html.count("base64,") == 4
