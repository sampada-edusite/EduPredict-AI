import os
import tempfile
from pathlib import Path

import pytest

# Use a throw-away database: must be set before the app is imported
_TMP = Path(tempfile.mkdtemp(prefix="edupredict-test-"))
os.environ["EDUPREDICT_DB_PATH"] = str(_TMP / "test.db")
os.environ["EDUPREDICT_ENABLE_FEAST_ONLINE"] = "false"  # don't write test students to the feature store
os.environ["EDUPREDICT_ALLOW_PIPELINE_RUN"] = "false"   # tests must not retrain


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from backend.app.main import app
    with TestClient(app) as c:
        yield c
