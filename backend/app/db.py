"""SQLite persistence (stdlib sqlite3): students, prediction history, uploaded datasets."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from backend.app import settings
from ml.schema import FEATURES

SCHEMA = """
CREATE TABLE IF NOT EXISTS students (
    id                        INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id                TEXT NOT NULL UNIQUE,
    name                      TEXT NOT NULL,
    study_hours_per_week      REAL,
    attendance_pct            REAL,
    previous_marks            REAL,
    assignments_completed_pct REAL,
    sleep_hours_per_day       REAL,
    extracurricular_level     TEXT,
    family_income_category    TEXT,
    source                    TEXT NOT NULL DEFAULT 'manual',
    created_at                TEXT NOT NULL,
    updated_at                TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS predictions (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id          TEXT NOT NULL,
    student_name        TEXT NOT NULL,
    inputs              TEXT NOT NULL,          -- JSON of the 7 canonical features
    predicted_result    TEXT NOT NULL CHECK (predicted_result IN ('Pass', 'At Risk')),
    probability_at_risk REAL NOT NULL,
    confidence          REAL NOT NULL,
    risk_level          TEXT NOT NULL,
    contributions       TEXT,                   -- JSON list
    recommendations     TEXT,                   -- JSON list
    model_name          TEXT,
    model_version       TEXT,
    latency_ms          REAL,
    source              TEXT NOT NULL DEFAULT 'form',
    created_at          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_predictions_student ON predictions(student_id);
CREATE INDEX IF NOT EXISTS idx_predictions_created ON predictions(created_at);
CREATE TABLE IF NOT EXISTS datasets (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    filename     TEXT NOT NULL,
    stored_path  TEXT NOT NULL,
    n_rows       INTEGER,
    n_columns    INTEGER,
    profile      TEXT,
    has_target   INTEGER,
    validation   TEXT,                          -- JSON validation report
    mapping      TEXT,                          -- JSON mapping info
    uploaded_at  TEXT NOT NULL
);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect() -> sqlite3.Connection:
    settings.DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.DATABASE_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def session():
    conn = connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with session() as conn:
        conn.executescript(SCHEMA)


def row_to_dict(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    d = dict(row)
    for k in ("inputs", "contributions", "recommendations", "validation", "mapping"):
        if k in d and isinstance(d[k], str):
            d[k] = json.loads(d[k])
    return d


# ---------------------------------------------------------------- students
def upsert_student(conn, student_id: str, name: str, features: dict, source: str) -> None:
    ts = now()
    cols = ", ".join(FEATURES)
    placeholders = ", ".join("?" for _ in FEATURES)
    updates = ", ".join(f"{f}=excluded.{f}" for f in FEATURES)
    conn.execute(
        f"INSERT INTO students (student_id, name, {cols}, source, created_at, updated_at) "
        f"VALUES (?, ?, {placeholders}, ?, ?, ?) "
        f"ON CONFLICT(student_id) DO UPDATE SET name=excluded.name, {updates}, updated_at=excluded.updated_at",
        [student_id, name, *[features.get(f) for f in FEATURES], source, ts, ts])


def insert_student(conn, student_id: str, name: str, features: dict, source: str) -> None:
    ts = now()
    cols = ", ".join(FEATURES)
    placeholders = ", ".join("?" for _ in FEATURES)
    conn.execute(f"INSERT INTO students (student_id, name, {cols}, source, created_at, updated_at) "
                 f"VALUES (?, ?, {placeholders}, ?, ?, ?)",
                 [student_id, name, *[features.get(f) for f in FEATURES], source, ts, ts])


def get_student(conn, student_id: str) -> dict | None:
    return row_to_dict(conn.execute("SELECT * FROM students WHERE student_id = ?", [student_id]).fetchone())


LATEST_PREDICTION_SQL = """
SELECT p.* FROM predictions p
JOIN (SELECT student_id, MAX(id) AS max_id FROM predictions GROUP BY student_id) last
  ON p.id = last.max_id
"""


def list_students(conn, search: str = "", result: str = "", limit: int = 50, offset: int = 0,
                  sort: str = "created_at", order: str = "desc") -> tuple[list[dict], int]:
    sortable = {"created_at": "s.created_at", "name": "s.name", "student_id": "s.student_id",
                "attendance_pct": "s.attendance_pct", "previous_marks": "s.previous_marks",
                "study_hours_per_week": "s.study_hours_per_week",
                "probability_at_risk": "lp.probability_at_risk"}
    col = sortable.get(sort, "s.created_at")
    direction = "ASC" if order.lower() == "asc" else "DESC"
    where, args = [], []
    if search:
        where.append("(s.name LIKE ? OR s.student_id LIKE ?)")
        args += [f"%{search}%", f"%{search}%"]
    if result in ("Pass", "At Risk"):
        where.append("lp.predicted_result = ?")
        args.append(result)
    elif result == "Not predicted":
        where.append("lp.id IS NULL")
    where_sql = ("WHERE " + " AND ".join(where)) if where else ""
    base = (f"FROM students s LEFT JOIN ({LATEST_PREDICTION_SQL}) lp ON lp.student_id = s.student_id "
            f"{where_sql}")
    total = conn.execute(f"SELECT COUNT(*) {base}", args).fetchone()[0]
    rows = conn.execute(
        f"SELECT s.*, lp.predicted_result AS latest_result, lp.probability_at_risk AS latest_probability_at_risk, "
        f"lp.confidence AS latest_confidence, lp.created_at AS latest_prediction_at "
        f"{base} ORDER BY {col} IS NULL, {col} {direction} LIMIT ? OFFSET ?", [*args, limit, offset]).fetchall()
    return [dict(r) for r in rows], total


# ---------------------------------------------------------------- predictions
def insert_prediction(conn, rec: dict) -> int:
    cur = conn.execute(
        "INSERT INTO predictions (student_id, student_name, inputs, predicted_result, probability_at_risk, "
        "confidence, risk_level, contributions, recommendations, model_name, model_version, latency_ms, source, "
        "created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [rec["student_id"], rec["student_name"], json.dumps(rec["inputs"]), rec["predicted_result"],
         rec["probability_at_risk"], rec["confidence"], rec["risk_level"], json.dumps(rec["contributions"]),
         json.dumps(rec["recommendations"]), rec["model_name"], rec["model_version"], rec["latency_ms"],
         rec["source"], rec.get("created_at") or now()])
    return cur.lastrowid


def list_predictions(conn, limit: int = 20, offset: int = 0, student_id: str | None = None) -> tuple[list, int]:
    where, args = ("WHERE student_id = ?", [student_id]) if student_id else ("", [])
    total = conn.execute(f"SELECT COUNT(*) FROM predictions {where}", args).fetchone()[0]
    rows = conn.execute(f"SELECT * FROM predictions {where} ORDER BY id DESC LIMIT ? OFFSET ?",
                        [*args, limit, offset]).fetchall()
    return [row_to_dict(r) for r in rows], total
