"""Local, single-user SQLite history. PDFs never touch the server filesystem."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3

from ovanet.assessment import SCHEMA, VIEWS

DEFAULT = Path(__file__).resolve().parents[1] / ".local" / "assessments.sqlite3"


class HistoryError(Exception):
    pass


class History:
    def __init__(self, path=None):
        self.path = Path(path or os.environ.get("OVANET_HISTORY_DB") or DEFAULT)
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                db.execute("""CREATE TABLE assessments(
                    id TEXT PRIMARY KEY NOT NULL CHECK(length(id)=36),
                    ref TEXT UNIQUE NOT NULL, created TEXT NOT NULL,
                    model TEXT NOT NULL, band TEXT NOT NULL CHECK(band IN ('LOW','MODERATE','HIGH')),
                    score REAL NOT NULL CHECK(score BETWEEN 0 AND 100),
                    payload TEXT NOT NULL CHECK(json_valid(payload)))""")
                db.execute("""CREATE TABLE images(
                    assessment TEXT NOT NULL REFERENCES assessments(id) ON DELETE CASCADE,
                    view TEXT NOT NULL, png BLOB NOT NULL,
                    PRIMARY KEY(assessment,view))""")
                db.execute("CREATE INDEX by_time ON assessments(created)")
                db.execute("PRAGMA user_version=1")
            elif version != SCHEMA:
                raise HistoryError("Unsupported history version. Open it with a compatible OvaNet release.")

    @contextmanager
    def connection(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(self.path, timeout=3)
            try:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA foreign_keys=ON")
                db.execute("PRAGMA secure_delete=ON")
                with db:
                    yield db
            finally:
                db.close()
        except (sqlite3.Error, OSError) as exc:
            raise HistoryError("Local history is unavailable. Check disk space, permissions and database access.") from exc

    def save(self, data, *, images=None, consent=False):
        if images and (not consent or not set(images).issubset(VIEWS)):
            raise ValueError("Image storage requires explicit consent and supported views.")
        if data["schema"] != SCHEMA:
            raise HistoryError("Unsupported snapshot version.")
        with self.connection() as db:
            inserted = db.execute("""INSERT INTO assessments VALUES(?,?,?,?,?,?,?)
                                   ON CONFLICT(id) DO NOTHING""",
                                  (data["id"], data["ref"], data["created"], data["model"],
                                   data["band"], data["score"], json.dumps(data, allow_nan=False)))
            if inserted.rowcount == 0:
                return False
            db.executemany("INSERT INTO images VALUES(?,?,?)",
                           [(data["id"], view, png) for view, png in (images or {}).items()])
        return True

    def search(self, text="", start=None, end=None, model=None, band=None, newest=True):
        sql = """SELECT id, ref, created, model, score, band,
                 json_extract(payload, '$.quality.ok') AS quality_ok,
                 EXISTS(SELECT 1 FROM images WHERE assessment=assessments.id) AS has_images
                 FROM assessments WHERE instr(upper(ref),upper(?))>0"""
        params = [text.strip()]
        for clause, value in [("substr(created,1,10)>=?", start), ("substr(created,1,10)<=?", end),
                              ("model=?", model), ("band=?", band)]:
            if value is not None:
                sql += " AND " + clause
                params.append(str(value))
        sql += " ORDER BY created " + ("DESC" if newest else "ASC")
        with self.connection() as db:
            return [dict(row) for row in db.execute(sql, params)]

    def get(self, uid):
        with self.connection() as db:
            db.execute("BEGIN")
            row = db.execute("SELECT payload FROM assessments WHERE id=?", (uid,)).fetchone()
            if not row:
                raise HistoryError("Assessment no longer available. Refresh history.")
            data = json.loads(row[0])
            if data.get("schema") != SCHEMA:
                raise HistoryError("Unsupported assessment version.")
            pictures = dict(db.execute("SELECT view,png FROM images WHERE assessment=?", (uid,)))
            return data, pictures

    def delete(self, uid):
        with self.connection() as db:
            return db.execute("DELETE FROM assessments WHERE id=?", (uid,)).rowcount

    def clear(self, *, confirmed=False):
        if confirmed is not True:
            raise ValueError("Confirm deletion of all saved assessments.")
        with self.connection() as db:
            return db.execute("DELETE FROM assessments").rowcount
