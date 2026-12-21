"""Production entry point: one service that serves the REST API under /api and the built React app.

    uvicorn backend.app.serve:app --host 0.0.0.0 --port 8000

Why a separate entry point?  In development the API (port 8000) and the Vite dev server (port 5173) run
separately.  In production a single URL is simpler and needs no CORS: the API lives under ``/api`` (so
API paths such as ``/students`` never clash with the React page ``/students``) and every other path
returns the React app, which then handles its own routing.

The development entry point (``backend.app.main:app``) is unchanged.
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse

from backend.app import db
from backend.app.main import app as api
from backend.app.model_service import model_service
from ml.config import ROOT

log = logging.getLogger("edupredict.serve")
FRONTEND_DIST = Path(os.getenv("EDUPREDICT_FRONTEND_DIST", ROOT / "frontend" / "dist")).resolve()


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Starlette does not run the lifespan of a mounted sub-application, so start-up happens here
    db.init_db()
    if not model_service.load():
        log.warning("Model not loaded: %s", model_service.error)
    yield


app = FastAPI(title="EduPredict AI", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
app.mount("/api", api)  # Swagger UI stays available at /api/docs


@app.get("/{path:path}", include_in_schema=False)
def spa(path: str):
    """Static files from the React build; any other path gets index.html (client-side routing)."""
    if not FRONTEND_DIST.is_dir():
        return JSONResponse({"detail": "Frontend build not found - run `npm run build` in frontend/",
                             "api": "/api/docs"}, status_code=404)
    candidate = (FRONTEND_DIST / path).resolve()
    if path and candidate.is_file() and candidate.is_relative_to(FRONTEND_DIST):
        # hashed asset names never change, so they can be cached for a long time
        headers = {"Cache-Control": "public, max-age=31536000, immutable"} if path.startswith("assets/") else {}
        return FileResponse(candidate, headers=headers)
    return FileResponse(FRONTEND_DIST / "index.html", headers={"Cache-Control": "no-cache"})
