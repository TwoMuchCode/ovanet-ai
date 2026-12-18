from io import BytesIO

import cv2
from scripts.synthetic import structured_texture
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from ovanet.api import app
from ovanet.assessment import snapshot
from ovanet.uploads import analyze_upload

client = TestClient(app, base_url="http://127.0.0.1", headers={"X-OvaNet": "local"})


def fixture_scan(seed):
    buffer = BytesIO()
    pixels = np.random.default_rng(seed).integers(0, 256, (270, 360), dtype=np.uint8)
    Image.fromarray(structured_texture(pixels)).save(buffer, "PNG")
    return buffer.getvalue()


def test_local_boundary():
    assert client.get("/api/history").headers["cache-control"] == "no-store"
    assert TestClient(app).get("/api/history").status_code == 403
    assert client.get("/api/history", headers={"origin": "https://example.org"}).status_code == 403
    assert client.post("/api/analyze", content=b"bad").status_code == 422
    assert client.post("/api/analyze", content=b"x", headers={"content-length": "11000000"}).status_code == 413
    assert client.post("/api/checklist", json={"age": 121}).status_code == 422
    assert not client.post("/api/checklist", json={"age": 16, "professional_pcom": True}).json()["adult_context"]
    assert client.delete("/api/history").status_code == 422


def test_preload_failure_keeps_history_accessible(monkeypatch):
    def unavailable():
        raise FileNotFoundError()
    monkeypatch.setattr("ovanet.api.model.preload", unavailable)
    with TestClient(app, base_url="http://127.0.0.1", headers={"X-OvaNet": "local"}) as local:
        assert local.get("/api/history").json() == []


def test_noise_has_no_score_or_history():
    pixels = np.random.default_rng(2).integers(0, 256, (320, 450), dtype=np.uint8)
    result = client.post("/api/analyze", content=cv2.imencode(".png", pixels)[1].tobytes())
    assert result.status_code == 422
    assert set(result.json()) == {"detail"}
    assert "random noise" in result.json()["detail"]
    assert client.get("/api/history").json() == []


def test_parity_and_reports():
    ids = []
    clinical = {"age": 31, "years_since_menarche": 15, "reproductive_age": True}
    assert client.post("/api/checklist", json=clinical).json()["adult_context"]
    for seed in (1, 2):
        content = fixture_scan(seed)
        scan = analyze_upload(content)
        expected = snapshot(scan.result, scan=scan)
        response = client.post("/api/analyze", content=content)
        assert response.status_code == 200
        record = response.json()["record"]
        assert isinstance(response.json()["outlines"], list)
        assert "scoring" in response.json()["images"]
        for key in expected.keys() - {"id", "ref", "created"}:
            assert record[key] == expected[key]
        assert len(client.get("/api/history").json()) == len(ids)
        uid = record["id"]
        ids.append(uid)
        live = f"/api/live/{uid}"
        assert client.post(live + "/save", json={"score": 10}).status_code == 422
        options = {} if seed == 1 else {"consent": True, "clinical": clinical}
        assert client.post(live + "/pdf", json=options).content.startswith(b"%PDF")
        assert client.post(live + "/save", json=options).json()["saved"]
        stored = client.get(f"/api/history/{uid}").json()
        assert stored["outlines"] is None
        assert "scoring" not in stored["images"]
        assert bool(stored["images"]) == bool(stored["record"]["clinical"]) == (seed == 2)
        assert client.get(f"/api/history/{uid}/pdf").content.startswith(b"%PDF")
    for source in ("live", "history"):
        pair = dict(first=ids[0], second=ids[1], source=source)
        assert client.post("/api/compare", json=pair).json()["rows"]
        assert client.post("/api/compare/pdf", json=pair).content.startswith(b"%PDF")
    assert client.delete(live).status_code == 204
    assert client.post(live + "/pdf", json={}).status_code == 410
    client.delete(f"/api/history/{ids[0]}")
    assert len(client.get("/api/history").json()) == 1
    client.delete("/api/history?confirm=DELETE%20ALL")
    assert not client.get("/api/history").json()


def test_evidence():
    data = client.get("/api/research").json()
    assert {item["n"] for item in data} == {60, 336}
    assert all(row["precision"] is None for row in data if row["model"] == "majority")
    assert all(sum(b["n"] for b in row["calibration"]) == row["n"] for row in data)
    assert all(row["TN"] + row["FP"] + row["FN"] + row["TP"] == row["n"] for row in data)


def test_private_errors_cannot_be_cached_or_framed():
    for response in (
        client.get("/api/history", headers={"origin": "https://example.org"}),
        client.post("/api/analyze", content=b"x", headers={"content-length": "11000000"}),
        client.post("/api/analyze", content=b"unreadable"),
    ):
        assert response.status_code in (403, 413, 422)
        assert response.headers["cache-control"] == "no-store"
        assert response.headers["x-frame-options"] == "DENY"
        assert response.headers["referrer-policy"] == "no-referrer"


def test_local_app_keeps_private_paths_outside_static_mount():
    for path in ("/.local/assessments.sqlite3", "/weights/fusion_v2.joblib",
                 "/data/processed/manifest.csv", "/.env", "/.git/config"):
        assert client.get(path).status_code == 404
    assert client.get("/api/history", headers={"host": "invalid.example"}).status_code == 400
