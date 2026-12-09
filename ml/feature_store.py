"""Thin helpers around the Feast feature store (offline + online retrieval)."""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from ml import config
from ml.schema import ENTITY_ID, FEATURES

FEATURE_VIEW = "student_academic_features"
FEATURE_REFS = [f"{FEATURE_VIEW}:{f}" for f in FEATURES]
# The historical datasets carry no observation dates, so every record is stored as one
# snapshot with this fixed timestamp (keeps the point-in-time join reproducible).
SNAPSHOT_TS = pd.Timestamp("2025-01-01T00:00:00Z")
ENTITY_FILE = config.FEATURES_DIR / "entity_labels.parquet"


def get_store():
    from feast import FeatureStore  # imported lazily: Feast is optional for the API
    return FeatureStore(repo_path=str(config.FEATURE_REPO_DIR))


def available() -> bool:
    try:
        import feast  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return (config.FEATURE_REPO_DIR / "data" / "registry.db").exists()


def to_feature_frame(df: pd.DataFrame, ts: pd.Timestamp | None = None) -> pd.DataFrame:
    out = df[[ENTITY_ID, *FEATURES]].copy()
    out[ENTITY_ID] = out[ENTITY_ID].astype(str)
    for f in FEATURES:
        if out[f].dtype == object or str(out[f].dtype).startswith("str"):
            out[f] = out[f].astype("object").where(out[f].notna(), None)
        else:
            out[f] = out[f].astype("float64")
    ts = ts if ts is not None else pd.Timestamp(datetime.now(timezone.utc))
    out["event_timestamp"] = ts
    out["created_timestamp"] = pd.Timestamp(datetime.now(timezone.utc))
    return out


def historical_features(entity_df: pd.DataFrame) -> pd.DataFrame:
    """Offline retrieval with a point-in-time join (used to build the training set)."""
    store = get_store()
    return store.get_historical_features(entity_df=entity_df, features=FEATURE_REFS).to_df()


def online_features(student_ids: list[str]) -> list[dict]:
    store = get_store()
    res = store.get_online_features(features=FEATURE_REFS,
                                    entity_rows=[{ENTITY_ID: s} for s in student_ids]).to_dict()
    rows = []
    for i, sid in enumerate(student_ids):
        row = {f: res[f][i] for f in FEATURES}
        found = any(v is not None for v in row.values())
        rows.append({ENTITY_ID: sid, **row, "found": found})
    return rows


def push_online(df: pd.DataFrame) -> None:
    """Write fresh feature values (e.g. a student added in the app) to the online store."""
    store = get_store()
    store.write_to_online_store(FEATURE_VIEW, to_feature_frame(df))
