"""API FastAPI : probabilité de maladie coronarienne + top-3 facteurs SHAP.

Lancement :
    uvicorn src.app:app --reload        (http://127.0.0.1:8000 , docs : /docs)

Garanties MLOps / conformité :
- le modèle et l'explainer sont chargés depuis le bundle MLflow versionné ;
- **auto-contrôle au démarrage** : l'explainer chargé doit reproduire les SHAP
  de référence enregistrés à l'entraînement et respecter l'additivité avec le
  modèle servi, sinon le service refuse de démarrer (fail-safe) ;
- chaque prédiction est tracée dans un **journal d'audit JSONL pseudonymisé**
  (HMAC de la référence patient, aucune donnée directement identifiante),
  avec les versions exactes du modèle et de l'explainer ; ce journal alimente
  le monitoring de dérive SHAP (``monitoring/drift_report.py``).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Literal

import mlflow.xgboost
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from src import config
from src.explain import additivity_error, expected_value, global_importance, load_explainer, shap_matrix, top_factors

logger = logging.getLogger("api")

DISCLAIMER = (
    "Outil d'aide à la décision à visée pédagogique, non certifié comme dispositif médical. "
    "Ne remplace pas le jugement clinique ; la décision finale appartient au médecin."
)
SELF_CHECK_TOL = 1e-4
_audit_lock = threading.Lock()


# --------------------------------------------------------------------------- #
# Schémas d'entrée / sortie (validation clinique des plages)
# --------------------------------------------------------------------------- #
EXAMPLE_PATIENT = {
    "age": 63, "sex": 1, "cp": 4, "trestbps": 145, "chol": 233, "fbs": 1, "restecg": 2,
    "thalach": 150, "exang": 0, "oldpeak": 2.3, "slope": 3, "ca": 0, "thal": 6,
}


class PatientFeatures(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": EXAMPLE_PATIENT})

    age: int = Field(..., ge=18, le=100, description="Âge (années)")
    sex: Literal[0, 1] = Field(..., description="0 = femme, 1 = homme")
    cp: Literal[1, 2, 3, 4] = Field(..., description="Douleur thoracique : 1 typique, 2 atypique, 3 non angineuse, 4 asymptomatique")
    trestbps: float = Field(..., ge=80, le=220, description="Pression artérielle systolique au repos (mmHg)")
    chol: float = Field(..., ge=100, le=600, description="Cholestérol sérique (mg/dl)")
    fbs: Literal[0, 1] = Field(..., description="Glycémie à jeun > 120 mg/dl")
    restecg: Literal[0, 1, 2] = Field(..., description="ECG de repos : 0 normal, 1 anomalie ST-T, 2 HVG")
    thalach: float = Field(..., ge=60, le=220, description="Fréquence cardiaque maximale à l'effort (bpm)")
    exang: Literal[0, 1] = Field(..., description="Angine induite par l'effort")
    oldpeak: float = Field(..., ge=0, le=7, description="Sous-décalage du segment ST à l'effort (mm)")
    slope: Literal[1, 2, 3] = Field(..., description="Pente ST : 1 ascendante, 2 plate, 3 descendante")
    ca: Literal[0, 1, 2, 3] | None = Field(None, description="Vaisseaux colorés en fluoroscopie (optionnel)")
    thal: Literal[3, 6, 7] | None = Field(None, description="Thallium : 3 normal, 6 défaut fixe, 7 réversible (optionnel)")


class PredictRequest(PatientFeatures):
    patient_ref: str | None = Field(
        None, max_length=64, description="Référence pseudonyme du dossier (hachée HMAC, jamais stockée en clair)")


class Factor(BaseModel):
    rank: int
    feature: str
    label: str
    value: float | None
    value_display: str
    shap_value: float
    direction: str


class PredictResponse(BaseModel):
    request_id: str
    timestamp: str
    probability: float
    prediction: int
    risk_level: str
    decision_threshold: float
    top_factors: list[Factor]
    base_value: float
    explanation_space: str = "log-odds"
    model_name: str
    model_version: str
    explainer_version: str
    disclaimer: str = DISCLAIMER


class BatchRequest(BaseModel):
    patients: list[PredictRequest] = Field(..., min_length=1, max_length=500)


# --------------------------------------------------------------------------- #
# Bundle modèle + explainer
# --------------------------------------------------------------------------- #
class ModelBundle:
    """Charge le modèle et l'explainer MLflow et vérifie leur cohérence."""

    def __init__(self) -> None:
        if not config.METADATA_PATH.exists():
            raise RuntimeError("Bundle introuvable : exécutez d'abord `python -m src.train`.")
        self.metadata = json.loads(config.METADATA_PATH.read_text(encoding="utf-8"))
        self.model = mlflow.xgboost.load_model(str(config.MODEL_DIR))
        self.explainer = load_explainer(str(config.EXPLAINER_DIR))
        self.base_value = expected_value(self.explainer)
        self.self_check = self._self_check()

    def _self_check(self) -> dict:
        ref = pd.read_csv(config.SHAP_REFERENCE_PATH)
        X = ref[config.FEATURES]
        sv = shap_matrix(self.explainer, X)
        recorded = ref[[f"shap_{f}" for f in config.FEATURES]].to_numpy()
        max_shap_diff = float(np.max(np.abs(sv - recorded)))
        add_err = additivity_error(self.explainer, self.model, X, sv)
        proba_diff = float(np.max(np.abs(self.model.predict_proba(X)[:, 1] - ref["proba"].to_numpy())))
        result = {"max_shap_diff": max_shap_diff, "additivity_error": add_err, "max_proba_diff": proba_diff,
                  "n_reference": len(ref)}
        if max(max_shap_diff, add_err, proba_diff) > SELF_CHECK_TOL:
            raise RuntimeError(f"Auto-contrôle explainer/modèle en échec : {result}")
        result["status"] = "passed"
        return result

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        proba = self.model.predict_proba(X[config.FEATURES])[:, 1]
        sv = shap_matrix(self.explainer, X)
        return proba, sv


def risk_level(p: float) -> str:
    if p < 0.35:
        return "faible"
    if p < 0.65:
        return "modéré"
    return "élevé"


# --------------------------------------------------------------------------- #
# Journal d'audit pseudonymisé
# --------------------------------------------------------------------------- #
def _salt() -> bytes:
    return os.getenv("AUDIT_SALT", "dev-salt-a-remplacer-en-production").encode()


def pseudonymize(value: str | None) -> str | None:
    if not value:
        return None
    return hmac.new(_salt(), value.encode(), hashlib.sha256).hexdigest()[:32]


def write_audit(record: dict) -> None:
    path = config.AUDIT_LOG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with _audit_lock, open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- #
# Application
# --------------------------------------------------------------------------- #
STATE: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    STATE["bundle"] = ModelBundle()
    logger.info("Modèle v%s / explainer v%s chargés, auto-contrôle : %s",
                STATE["bundle"].metadata["model"]["version"],
                STATE["bundle"].metadata["explainer"]["version"], STATE["bundle"].self_check["status"])
    yield
    STATE.clear()


app = FastAPI(
    title="Heart Risk XAI API",
    description="Prédiction explicable du risque de maladie coronarienne (XGBoost + SHAP TreeExplainer, MLflow).",
    version="1.0.0",
    lifespan=lifespan,
)


def _bundle() -> ModelBundle:
    if "bundle" not in STATE:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    return STATE["bundle"]


def _predict(requests: list[PredictRequest]) -> list[PredictResponse]:
    bundle = _bundle()
    t0 = time.perf_counter()
    rows = [r.model_dump(exclude={"patient_ref"}) for r in requests]
    X = pd.DataFrame(rows, columns=config.FEATURES).astype(float)
    proba, sv = bundle.predict(X)
    latency = (time.perf_counter() - t0) * 1000 / len(requests)
    meta = bundle.metadata
    responses = []
    for i, req in enumerate(requests):
        p = float(proba[i])
        factors = top_factors(sv[i], X.iloc[i])
        resp = PredictResponse(
            request_id=str(uuid.uuid4()),
            timestamp=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            probability=round(p, 4),
            prediction=int(p >= config.DECISION_THRESHOLD),
            risk_level=risk_level(p),
            decision_threshold=config.DECISION_THRESHOLD,
            top_factors=[Factor(**f) for f in factors],
            base_value=round(bundle.base_value, 4),
            model_name=meta["model"]["name"],
            model_version=str(meta["model"]["version"]),
            explainer_version=str(meta["explainer"]["version"]),
        )
        canonical = json.dumps(rows[i], sort_keys=True)
        write_audit({
            "request_id": resp.request_id,
            "timestamp": resp.timestamp,
            "model_version": resp.model_version,
            "explainer_version": resp.explainer_version,
            "model_sha256": meta["model"]["sha256"][:16],
            "explainer_sha256": meta["explainer"]["sha256"][:16],
            "patient_ref_hmac": pseudonymize(req.patient_ref),
            "input_sha256": hashlib.sha256(canonical.encode()).hexdigest()[:32],
            "features": rows[i],
            "probability": resp.probability,
            "prediction": resp.prediction,
            "shap": {f: round(float(sv[i, j]), 6) for j, f in enumerate(config.FEATURES)},
            "top3": [f["feature"] for f in factors],
            "latency_ms": round(latency, 2),
        })
        responses.append(resp)
    return responses


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(config.ROOT / "src" / "static" / "index.html")


@app.get("/health", tags=["service"])
def health() -> dict:
    bundle = _bundle()
    return {
        "status": "ok",
        "model_version": bundle.metadata["model"]["version"],
        "explainer_version": bundle.metadata["explainer"]["version"],
        "self_check": bundle.self_check,
    }


@app.get("/model-info", tags=["service"])
def model_info() -> dict:
    meta = _bundle().metadata
    keys = ("created_at", "run_id", "model", "explainer", "data", "metrics", "fairness", "shap",
            "decision_threshold", "versions", "git_commit")
    return {k: meta.get(k) for k in keys}


@app.get("/explain/global", tags=["explicabilité"])
def explain_global() -> dict:
    ref = pd.read_csv(config.SHAP_REFERENCE_PATH)
    sv = ref[[f"shap_{f}" for f in config.FEATURES]].to_numpy()
    imp = global_importance(sv)
    return {
        "base_value": _bundle().base_value,
        "explanation_space": "log-odds",
        "global_importance": [
            {"feature": f, "label": config.FEATURE_META[f]["label"], "mean_abs_shap": round(v, 4)}
            for f, v in imp.items()
        ],
    }


@app.post("/predict", response_model=PredictResponse, tags=["prédiction"])
def predict(request: PredictRequest) -> PredictResponse:
    """Probabilité de maladie coronarienne + top-3 facteurs SHAP du patient."""
    return _predict([request])[0]


@app.post("/predict/batch", response_model=list[PredictResponse], tags=["prédiction"])
def predict_batch(request: BatchRequest) -> list[PredictResponse]:
    return _predict(request.patients)


@app.get("/audit/{request_id}", tags=["traçabilité"])
def audit(request_id: str) -> dict:
    """Retrouve l'enregistrement d'audit (pseudonymisé) d'une prédiction."""
    path = config.AUDIT_LOG_PATH
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if request_id in line:
                    record = json.loads(line)
                    if record.get("request_id") == request_id:
                        return record
    raise HTTPException(status_code=404, detail="request_id inconnu")
