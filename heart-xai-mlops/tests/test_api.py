"""Tests de l'API FastAPI : contrat /predict, validation clinique, audit pseudonymisé."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import config
from src.app import EXAMPLE_PATIENT, app
from src.explain import top_factors


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    original = config.AUDIT_LOG_PATH
    config.AUDIT_LOG_PATH = tmp_path_factory.mktemp("audit") / "predictions.jsonl"
    with TestClient(app) as c:
        yield c
    config.AUDIT_LOG_PATH = original


def test_health_reports_versions_and_self_check(client, trained_bundle):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["self_check"]["status"] == "passed"
    assert body["model_version"] == trained_bundle["model"]["version"]
    assert body["explainer_version"] == trained_bundle["explainer"]["version"]


def test_predict_returns_probability_and_top3(client):
    r = client.post("/predict", json=EXAMPLE_PATIENT)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert body["prediction"] == int(body["probability"] >= config.DECISION_THRESHOLD)
    assert body["risk_level"] in {"faible", "modéré", "élevé"}
    factors = body["top_factors"]
    assert len(factors) == 3
    assert len({f["feature"] for f in factors}) == 3
    magnitudes = [abs(f["shap_value"]) for f in factors]
    assert magnitudes == sorted(magnitudes, reverse=True)
    for f in factors:
        assert f["feature"] in config.FEATURES
        assert f["direction"] in {"augmente le risque", "diminue le risque"}
        assert (f["shap_value"] > 0) == (f["direction"] == "augmente le risque")
    assert "disclaimer" in body and body["model_version"] and body["explainer_version"]


def test_api_top3_matches_versioned_explainer(client, reference):
    """Les facteurs renvoyés par l'API = ceux de l'explainer enregistré à l'entraînement."""
    shap_cols = [f"shap_{f}" for f in config.FEATURES]
    for i in range(5):
        row = reference.iloc[i]
        payload = {f: (None if pd.isna(row[f]) else (float(row[f]) if f in ("trestbps", "chol", "thalach", "oldpeak")
                                                     else int(row[f]))) for f in config.FEATURES}
        body = client.post("/predict", json=payload).json()
        expected = top_factors(row[shap_cols].to_numpy(dtype=float), row)
        assert [f["feature"] for f in body["top_factors"]] == [f["feature"] for f in expected]
        assert body["probability"] == pytest.approx(row["proba"], abs=1e-4)


def test_optional_exams_can_be_missing(client):
    payload = {**EXAMPLE_PATIENT, "ca": None, "thal": None}
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    assert np.isfinite(r.json()["probability"])


@pytest.mark.parametrize("override", [{"age": 150}, {"cp": 9}, {"oldpeak": -1}, {"chol": 0}, {"sex": 2}])
def test_out_of_range_inputs_rejected(client, override):
    assert client.post("/predict", json={**EXAMPLE_PATIENT, **override}).status_code == 422


def test_missing_required_field_rejected(client):
    payload = dict(EXAMPLE_PATIENT)
    payload.pop("thalach")
    assert client.post("/predict", json=payload).status_code == 422


def test_audit_log_is_pseudonymized_and_traceable(client):
    raw_ref = "IPP-2026-000123"
    body = client.post("/predict", json={**EXAMPLE_PATIENT, "patient_ref": raw_ref}).json()
    content = config.AUDIT_LOG_PATH.read_text(encoding="utf-8")
    assert raw_ref not in content, "la référence patient ne doit jamais être stockée en clair"
    record = client.get(f"/audit/{body['request_id']}").json()
    assert record["patient_ref_hmac"] and record["patient_ref_hmac"] != raw_ref
    assert record["model_version"] == body["model_version"]
    assert record["explainer_version"] == body["explainer_version"]
    assert set(record["shap"]) == set(config.FEATURES)
    assert record["top3"] == [f["feature"] for f in body["top_factors"]]
    assert client.get("/audit/inconnu").status_code == 404


def test_batch_prediction(client):
    r = client.post("/predict/batch", json={"patients": [EXAMPLE_PATIENT, {**EXAMPLE_PATIENT, "age": 40}]})
    assert r.status_code == 200
    assert len(r.json()) == 2


def test_model_info_and_global_explanation(client):
    info = client.get("/model-info").json()
    assert info["shap"]["top3"] and info["data"]["sha256"]
    glob = client.get("/explain/global").json()
    assert len(glob["global_importance"]) == len(config.FEATURES)
    assert [g["feature"] for g in glob["global_importance"]][:3] == info["shap"]["top3"]


def test_audit_lines_are_valid_json(client):
    for line in config.AUDIT_LOG_PATH.read_text(encoding="utf-8").splitlines():
        json.loads(line)
