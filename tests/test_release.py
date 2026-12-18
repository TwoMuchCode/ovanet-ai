from hashlib import sha256

import pytest

from scripts import release_check as release


def test_staging_rejects_unreviewed_content(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"unreviewed")
    with pytest.raises(ValueError, match="Unexpected showcase"):
        release.stage(source, tmp_path / "destination")
    assert not (tmp_path / "destination").exists()


def test_staging_only_includes_reviewed_page(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.write_bytes(b"showcase")
    monkeypatch.setattr(release, "PAGE_DIGEST", sha256(source.read_bytes()).hexdigest())
    dest = tmp_path / "destination"
    page = release.stage(source, dest)
    assert release.stage(source, dest) == page
    assert list(dest.iterdir()) == [dest / "index.html"]
    private = dest / "history.db"
    private.write_bytes(b"example")
    with pytest.raises(ValueError, match="unexpected contents"):
        release.stage(source, dest)
    assert private.read_bytes() == b"example"


def test_review_flags():
    assert release.classify(".local/review/a.png") == "restricted paths"
    assert release.classify(".env.production") == "restricted paths"
    assert release.classify("data/reference/scan.JPG") == "dataset .jpg"
    assert release.classify("weights/model.joblib") == "model artifacts"
    assert release.TOKEN.search(b"ghp_" + b"A" * 36)
