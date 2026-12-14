import sqlite3
import pytest
from ovanet.assessment import snapshot, comparison, evidence
from ovanet.history import History, HistoryError
from ovanet.uploads import analyze_upload
from tests.test_workflow import png


@pytest.fixture
def scan():
    return analyze_upload(png(3))


def test_history_restart_and_consent(tmp_path, scan):
    path = tmp_path / "store.sqlite"
    store = History(path)
    assert store.search() == []
    d = snapshot(scan.result, scan=scan)
    pics = evidence(scan)
    with pytest.raises(ValueError):
        store.save(d, images=pics)
    assert store.save(d)
    assert not store.save(d, images=pics, consent=True)
    assert History(path).get(d["id"]) == (d, {})
    second = snapshot(scan.result, scan=scan)
    assert store.save(second, consent=True, images=pics)
    assert History(path).get(second["id"]) == (second, pics)
    assert store.delete(second["id"]) == 1
    with store.connection() as db:
        assert db.execute("SELECT count(*) FROM images").fetchone()[0] == 0
        assert db.execute("PRAGMA user_version").fetchone()[0] == 1
    with pytest.raises(ValueError):
        store.clear()
    assert store.clear(confirmed=True) == 1
    assert not store.search()


def test_filters_and_snapshot(tmp_path, scan):
    store = History(tmp_path / "db")
    a, b = (snapshot(scan.result, scan=scan) for _ in range(2))
    b.update(created="2020-01-03T00:00:00+00:00", model="alternate", band="LOW")
    for item in (a, b):
        assert store.save(item)
    a["warnings"].append("later")
    assert "later" not in store.get(a["id"])[0]["warnings"]
    assert store.search(newest=False)[0]["id"] == b["id"]
    assert store.search(text=a["ref"].lower())[0]["id"] == a["id"]
    assert len(store.search(start="2020-01-03", end="2020-01-03", model="alternate", band="LOW")) == 1
    assert not store.search(text="' OR 1=1 --")
    assert not store.search(model="alternate", band="HIGH")
    with pytest.raises(HistoryError):
        store.get("missing")


def test_unknown_version(tmp_path):
    db = tmp_path / "db"
    with sqlite3.connect(db) as conn:
        conn.execute("PRAGMA user_version=99")
    conn.close()
    with pytest.raises(HistoryError, match="version"):
        History(db)


def test_compare_versions(scan):
    a, b = (snapshot(scan.result, scan=scan) for _ in range(2))
    b["score"] += 1
    assert comparison(a, b)[1][0][-1] == pytest.approx(1)
    with pytest.raises(ValueError):
        comparison(a, a)
    for key in ["model", "preprocessing", "viewer", "scoring"]:
        mismatch, rows = comparison(a, dict(b, **{key: "different"}))
        assert mismatch == [key] and all(row[-1] is None for row in rows)
