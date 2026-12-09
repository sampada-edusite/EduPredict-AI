"""Dataset management: upload + mapping + validation, activation for training, batch prediction."""
from __future__ import annotations

import json
import re
import uuid

import pandas as pd

from backend.app import db
from ml import config
from ml.mapping import map_dataset, read_any_csv
from ml.validation import validate_frame


def safe_filename(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.rsplit("/", 1)[-1].rsplit("\\", 1)[-1])[:60]
    return stem if stem.lower().endswith(".csv") else f"{stem}.csv"


def inspect_file(path) -> dict:
    raw = read_any_csv(path)
    params = config.load_params()
    mapped, info = map_dataset(raw, "auto", source_name="upl",
                               assumed_school_days=params["data"]["uci_assumed_school_days"])
    report = validate_frame(mapped, unavailable=info["unavailable_features"],
                            require_target=bool(info["has_target"]), min_rows=1)
    preview = mapped.head(8).astype(object).where(mapped.head(8).notna(), None).to_dict(orient="records")
    return {"raw_columns": list(raw.columns), "n_rows": int(len(raw)), "n_columns": int(raw.shape[1]),
            "mapping": info, "validation": report, "preview": preview}


def save_upload(filename: str, content: bytes) -> dict:
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    stored = config.UPLOAD_DIR / f"{uuid.uuid4().hex[:8]}_{safe_filename(filename)}"
    stored.write_bytes(content)
    try:
        result = inspect_file(stored)
    except Exception:
        stored.unlink(missing_ok=True)
        raise
    with db.session() as conn:
        cur = conn.execute(
            "INSERT INTO datasets (filename, stored_path, n_rows, n_columns, profile, has_target, validation, "
            "mapping, uploaded_at) VALUES (?,?,?,?,?,?,?,?,?)",
            [filename, str(stored.relative_to(config.ROOT).as_posix()), result["n_rows"], result["n_columns"],
             result["mapping"]["profile"], int(bool(result["mapping"]["has_target"])),
             json.dumps(result["validation"]), json.dumps(result["mapping"]), db.now()])
        result["id"] = cur.lastrowid
    result["filename"] = filename
    return result


def builtin_datasets() -> list[dict]:
    params = config.load_params()
    out = []
    for key, path, desc, real in (
        ("uci", config.RAW_DIR / "uci", "UCI Student Performance (Cortez & Silva, 2008) - CC BY 4.0. "
         "Real, anonymised records of two Portuguese schools; mapped to the EduPredict schema.", True),
        ("synthetic", config.SYNTHETIC_DIR, "SYNTHETIC development dataset - generated rows, NOT real students. "
         "Covers all 7 input fields.", False),
    ):
        files = sorted(p for p in path.glob("*.csv")) if path.exists() else []
        rows = sum(len(pd.read_csv(p, sep=None, engine="python")) for p in files) if files else 0
        out.append({"key": key, "name": "UCI Student Performance" if real else "Synthetic development dataset",
                    "description": desc, "real_data": real, "files": [p.name for p in files], "n_rows": rows,
                    "dvc_tracked": (path.parent / f"{path.name}.dvc").exists(),
                    "active": params["data"]["source"] == key})
    return out


def set_training_source(source: str, upload_file: str = "") -> None:
    """Edit params.yaml in place (keeps comments) - DVC then re-runs the affected stages."""
    text = config.PARAMS_FILE.read_text(encoding="utf-8")
    text = re.sub(r"(?m)^(  source:).*$", rf"\1 {source}", text, count=1)
    text = re.sub(r"(?m)^(  upload_file:).*$", f'\\1 "{upload_file}"', text, count=1)
    config.PARAMS_FILE.write_text(text, encoding="utf-8", newline="\n")
