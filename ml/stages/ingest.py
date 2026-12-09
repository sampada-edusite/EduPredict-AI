"""Stage 1 - Data ingestion: read the configured source and map it to the canonical schema."""
from __future__ import annotations

import hashlib
import json

import pandas as pd

from ml import config
from ml.mapping import map_dataset, read_any_csv
from ml.pipeline_status import track_stage
from ml.synthetic import generate

INGEST_REPORT = config.REPORTS_DIR / "ingest_report.json"
SYNTHETIC_FILE = config.SYNTHETIC_DIR / "synthetic_dev_students.csv"


def _md5(path) -> str:
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def load_source(params: dict, logger) -> tuple[pd.DataFrame, dict]:
    source = params["data"]["source"]
    files: list[str] = []
    if source == "uci":
        frames, infos = [], []
        for name, fname in (("uci-mat", "student-mat.csv"), ("uci-por", "student-por.csv")):
            path = config.RAW_DIR / "uci" / fname
            if not path.exists():
                raise FileNotFoundError(f"{path} not found - run: python scripts/download_uci_dataset.py")
            raw = read_any_csv(path)
            mapped, info = map_dataset(raw, "uci_student_performance", source_name=name,
                                       assumed_school_days=params["data"]["uci_assumed_school_days"])
            mapped["data_source"] = f"UCI Student Performance ({fname})"
            frames.append(mapped)
            infos.append(info)
            files.append(str(path.relative_to(config.ROOT)))
            logger.info("Read %s: %d rows -> mapped with profile %s", fname, len(raw), info["profile"])
        df, info = pd.concat(frames, ignore_index=True), infos[0]
        info["dataset"] = "UCI Student Performance (Cortez & Silva, 2008) - CC BY 4.0 - real, anonymised"
    elif source == "synthetic":
        if not SYNTHETIC_FILE.exists():
            config.SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)
            generate().to_csv(SYNTHETIC_FILE, index=False)
            logger.info("Synthetic dataset was missing - generated %s", SYNTHETIC_FILE)
        raw = read_any_csv(SYNTHETIC_FILE)
        df, info = map_dataset(raw, "canonical", source_name="syn")
        df["data_source"] = "SYNTHETIC (development only - not real students)"
        info["dataset"] = "SYNTHETIC development dataset - NOT real student records"
        files.append(str(SYNTHETIC_FILE.relative_to(config.ROOT)))
    elif source == "upload":
        path = config.ROOT / params["data"]["upload_file"]
        if not params["data"]["upload_file"] or not path.exists():
            raise FileNotFoundError(f"upload_file not found: {path}")
        raw = read_any_csv(path)
        df, info = map_dataset(raw, "auto", source_name="upl",
                               assumed_school_days=params["data"]["uci_assumed_school_days"])
        df["data_source"] = f"Uploaded dataset ({path.name})"
        info["dataset"] = f"Uploaded: {path.name}"
        files.append(str(path.relative_to(config.ROOT)))
    else:
        raise ValueError(f"Unknown data.source '{source}'")
    info["source"] = source
    info["files"] = {f: _md5(config.ROOT / f) for f in files}
    return df, info


def main() -> None:
    config.ensure_dirs()
    with track_stage("ingest") as log:
        params = config.load_params()
        df, info = load_source(params, log)
        df.to_csv(config.INGESTED_FILE, index=False)
        info["n_rows"] = int(len(df))
        info["columns"] = list(df.columns)
        INGEST_REPORT.write_text(json.dumps(info, indent=2), encoding="utf-8", newline="\n")
        log.info("Ingested %d rows from source '%s'", len(df), info["source"])
        log.info("Unavailable features in this source: %s", info["unavailable_features"])


if __name__ == "__main__":
    main()
