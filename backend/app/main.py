"""EduPredict AI - FastAPI application.

Run from the project root:  uvicorn backend.app.main:app --reload --port 8000
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app import db, settings
from backend.app.model_service import model_service
from backend.app.routers import core, mlops

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
log = logging.getLogger("edupredict")


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_db()
    if not model_service.load():
        log.warning("Model not loaded: %s", model_service.error)
    yield


app = FastAPI(
    title="EduPredict AI API",
    description="Student performance prediction (Pass / At Risk) with an MLOps pipeline "
                "(DVC, Feast, MLflow).",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_handler(_: Request, exc: RequestValidationError):
    errors = [{"field": ".".join(str(p) for p in e["loc"] if p != "body"), "message": e["msg"]}
              for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": "Validation failed", "errors": errors})


@app.exception_handler(Exception)
async def unhandled_handler(_: Request, exc: Exception):
    log.exception("Unhandled error: %s", exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


app.include_router(core.router)
app.include_router(mlops.router)


@app.get("/", include_in_schema=False)
def root():
    return {"name": "EduPredict AI API", "docs": "/docs", "health": "/health"}
