from pathlib import Path

from streamlit.testing.v1 import AppTest

from ovanet.history import History
from tests.test_workflow import png


def start():
    path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    return AppTest.from_file(str(path), default_timeout=60).run()


def test_save_and_reopen():
    at = start()
    at.file_uploader(key="single").upload("noise.png", png(12), "image/png").run()
    db = History()
    assert not db.search() and not at.checkbox(key="_save_images").value
    at.selectbox(key="cycle").select("Yes")
    at.button[0].click().run()
    assert not at.checkbox(key="_include_clinical").value
    at.checkbox(key="_include_clinical").check()
    at.checkbox(key="_save_images").check()
    at.button(key="save_record").click().run()
    assert not at.exception and not at.error
    row, = db.search()
    saved, images = db.get(row["id"])
    assert len(images) == 5 and "Yes" in saved["clinical"]["fields"].values()
    at.selectbox(key="cycle").select("No").run()
    assert db.get(row["id"])[0] == saved and db.search() == [row]
    fresh = start()
    next(box for box in fresh.selectbox if box.label == "Open assessment").select(row["ref"]).run()
    assert not fresh.exception and not fresh.error
    assert len(fresh.get("download_button")) == 1


def test_storage_failure_does_not_block_live_pdf(tmp_path, monkeypatch):
    monkeypatch.setenv("OVANET_HISTORY_DB", str(tmp_path))
    at = start()
    at.file_uploader(key="single").upload("noise.png", png(12), "image/png").run()
    assert not at.exception and "history is unavailable" in at.error[0].value
    assert len(at.get("download_button")) == 1
