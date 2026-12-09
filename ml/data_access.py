"""Loads a train/test split - through the Feast offline store when enabled, else from CSV."""
from __future__ import annotations

import pandas as pd

from ml import config
from ml import feature_store as fs
from ml.schema import ENTITY_ID, TARGET


def load_split(split: str, logger=None) -> tuple[pd.DataFrame, str]:
    params = config.load_params()
    if params["feature_store"]["enabled"]:
        entity = pd.read_parquet(fs.ENTITY_FILE)
        entity = entity[entity["split"] == split].reset_index(drop=True)
        df = fs.historical_features(entity)
        df = df.sort_values(ENTITY_ID).reset_index(drop=True)
        source = f"Feast offline store (feature view '{fs.FEATURE_VIEW}', point-in-time join)"
    else:
        df = pd.read_csv(config.TRAIN_FILE if split == "train" else config.TEST_FILE)
        df[ENTITY_ID] = df[ENTITY_ID].astype(str)
        df = df.sort_values(ENTITY_ID).reset_index(drop=True)
        source = "CSV (data/processed)"
    if logger:
        logger.info("Loaded %s split: %d rows from %s", split, len(df), source)
    if df[TARGET].isna().any():
        raise ValueError(f"{split} split has rows without a label")
    return df, source
