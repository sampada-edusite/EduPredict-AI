"""Stage 4 - Feature engineering + feature store.

* Profiles the engineered features (computed on the TRAIN split only).
* Exports the canonical features to the Feast offline source (parquet) together with
  an entity/label table, runs `feast apply`, and materialises to the online store.
"""
from __future__ import annotations

import json
import subprocess
import sys

import pandas as pd

from ml import config
from ml import feature_store as fs
from ml.features import FeatureEngineer
from ml.pipeline_status import track_stage
from ml.schema import ENTITY_ID, FEATURES, POSITIVE_CLASS, TARGET


def engineered_profile(train: pd.DataFrame, features: list[str]) -> dict:
    eng = FeatureEngineer(features).fit(train[features])
    X = eng.transform(train[features])
    y = (train[TARGET] == POSITIVE_CLASS).astype(float)
    out = {}
    for f in eng.engineered_:
        col = X[f]
        out[f] = {"mean": round(float(col.mean()), 3), "std": round(float(col.std()), 3),
                  "missing": int(col.isna().sum()),
                  "corr_with_at_risk": round(float(col.corr(y)), 3) if col.std() > 0 else None}
    return out


def main() -> None:
    config.ensure_dirs()
    with track_stage("featurize") as log:
        params = config.load_params()
        train = pd.read_csv(config.TRAIN_FILE)
        test = pd.read_csv(config.TEST_FILE)
        usable = [f for f in FEATURES if train[f].notna().any()]
        report = {"base_features": usable,
                  "engineered_features": engineered_profile(train, usable)}
        log.info("Engineered features (train split): %s", report["engineered_features"])

        both = pd.concat([train.assign(split="train"), test.assign(split="test")], ignore_index=True)
        feats = fs.to_feature_frame(both, ts=fs.SNAPSHOT_TS)
        feats.to_parquet(config.FEATURE_PARQUET, index=False)
        entity = both[[ENTITY_ID, TARGET, "split"] + (["group_key"] if "group_key" in both else [])].copy()
        entity[ENTITY_ID] = entity[ENTITY_ID].astype(str)
        entity["event_timestamp"] = fs.SNAPSHOT_TS + pd.Timedelta(days=1)
        entity.to_parquet(fs.ENTITY_FILE, index=False)
        log.info("Wrote %d feature rows to %s", len(feats), config.FEATURE_PARQUET.relative_to(config.ROOT))

        report["feature_store"] = {"enabled": bool(params["feature_store"]["enabled"])}
        if params["feature_store"]["enabled"]:
            feast_exe = [sys.executable, "-m", "feast.cli.cli"]
            (config.FEATURE_REPO_DIR / "data").mkdir(exist_ok=True)
            res = subprocess.run([*feast_exe, "apply"], cwd=config.FEATURE_REPO_DIR,
                                 capture_output=True, text=True)
            log.info("feast apply:\n%s%s", res.stdout, res.stderr[-2000:])
            if res.returncode != 0:
                raise RuntimeError("feast apply failed (see log)")
            store = fs.get_store()
            store.materialize(start_date=(fs.SNAPSHOT_TS - pd.Timedelta(days=1)).to_pydatetime(),
                              end_date=(fs.SNAPSHOT_TS + pd.Timedelta(days=1)).to_pydatetime())
            sample = fs.online_features(feats[ENTITY_ID].head(2).tolist())
            log.info("Online store check (2 students): %s", sample)
            report["feature_store"].update({
                "feature_view": fs.FEATURE_VIEW, "entity": ENTITY_ID,
                "rows_materialized": int(len(feats)), "online_check_ok": all(r["found"] for r in sample),
            })
        config.FEATURE_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
