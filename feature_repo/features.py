"""Feast feature definitions for EduPredict AI.

The feature view's schema is generated from ml/schema.py, so the feature store,
the training pipeline and the prediction API always share one input schema.
"""
import sys
from datetime import timedelta
from pathlib import Path

from feast import Entity, FeatureView, Field, FileSource, ValueType
from feast.types import Float64, String

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.schema import CATEGORICAL_FEATURES, ENTITY_ID, NUMERIC_FEATURES  # noqa: E402

student = Entity(
    name="student",
    join_keys=[ENTITY_ID],
    value_type=ValueType.STRING,
    description="A student, identified by student_id",
)

student_features_source = FileSource(
    name="student_features_source",
    path=str(ROOT / "data" / "features" / "student_features.parquet"),
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
)

student_academic_features = FeatureView(
    name="student_academic_features",
    entities=[student],
    ttl=timedelta(days=3650),
    schema=[Field(name=f, dtype=Float64) for f in NUMERIC_FEATURES]
    + [Field(name=f, dtype=String) for f in CATEGORICAL_FEATURES],
    online=True,
    source=student_features_source,
    tags={"team": "edupredict", "schema": "ml/schema.py"},
)
