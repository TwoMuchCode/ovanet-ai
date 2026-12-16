import pytest


@pytest.fixture(autouse=True)
def isolated_history(tmp_path, monkeypatch):
    monkeypatch.setenv("OVANET_HISTORY_DB", str(tmp_path / "app.sqlite3"))
