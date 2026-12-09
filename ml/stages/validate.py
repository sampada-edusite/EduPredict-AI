"""Stage 2 - Data validation: schema, types, ranges, categories, labels.  Fails the pipeline on errors."""
from __future__ import annotations

import json

import pandas as pd

from ml import config
from ml.pipeline_status import track_stage
from ml.stages.ingest import INGEST_REPORT
from ml.validation import validate_frame


def main() -> None:
    with track_stage("validate") as log:
        df = pd.read_csv(config.INGESTED_FILE)
        ingest_info = json.loads(INGEST_REPORT.read_text(encoding="utf-8"))
        report = validate_frame(df, unavailable=ingest_info.get("unavailable_features", []))
        config.VALIDATION_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")
        for c in report["checks"]:
            log.info("%-40s %s  %s", c["check"], "PASS" if c["passed"] else c["severity"].upper(), c["detail"])
        for w in report["warnings"]:
            log.warning(w)
        if not report["passed"]:
            raise ValueError("Data validation failed: " + "; ".join(report["errors"]))
        log.info("Validation passed (%d rows, %d usable features)", report["n_rows"],
                 len(report["available_features"]))


if __name__ == "__main__":
    main()
