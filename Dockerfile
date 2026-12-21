# EduPredict AI - production image: React app + FastAPI API + trained model in ONE container.
#
#   docker build -t edupredict-ai .
#   docker run -p 8000:8000 edupredict-ai          ->  http://localhost:8000   (API docs: /api/docs)
#
# Before building, export the model you want to ship:  python scripts/export_model_bundle.py

# ---------- stage 1: build the React frontend
FROM node:22-alpine AS frontend
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
# the API is served by the same container under /api
ENV VITE_API_BASE_URL=/api
RUN npm run build

# ---------- stage 2: Python runtime (serving dependencies only - no DVC / MLflow / Feast)
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

COPY requirements-deploy.txt ./
RUN pip install -r requirements-deploy.txt

COPY ml/ ml/
COPY backend/ backend/
COPY params.yaml ./
COPY deploy/ deploy/
COPY reports/*.json reports/
COPY models/metadata.json models/metadata.json
COPY data/samples/ data/samples/
# the exported champion model and the genuine records of the pipeline run that produced it
RUN cp deploy/model_bundle/model.joblib deploy/model_bundle/registry.json models/ \
 && mkdir -p logs/pipeline data/uploads /data \
 && cp deploy/model_bundle/logs/*.log logs/pipeline/ \
 && cp deploy/model_bundle/pipeline_status.json reports/pipeline_status.json
COPY --from=frontend /app/frontend/dist frontend/dist

# production settings (override them in the hosting dashboard if needed)
ENV EDUPREDICT_MODEL_SOURCE=local \
    EDUPREDICT_ALLOW_PIPELINE_RUN=false \
    EDUPREDICT_ENABLE_FEAST_ONLINE=false \
    EDUPREDICT_DB_PATH=/data/edupredict.db \
    EDUPREDICT_CORS_ORIGINS=""

RUN useradd --create-home --uid 1000 app && chown -R app /app /data
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/api/health')"
# hosting platforms pass the port in $PORT
CMD ["sh", "-c", "uvicorn backend.app.serve:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
