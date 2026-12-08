# Image de service : API FastAPI + modèle/explainer versionnés (bundle MLflow)
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# libgomp1 : runtime OpenMP requis par XGBoost ; curl : healthcheck
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src/ src/
COPY data/ data/
COPY monitoring/ monitoring/

# Bundle reproductible construit dans l'image (données versionnées + graine fixe).
# Le contrôle de classement SHAP est évalué contre la baseline approuvée.
RUN python -m src.train --no-figures \
    && mkdir -p logs/audit \
    && useradd --create-home --uid 10001 appuser \
    && chown -R appuser /app

USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
