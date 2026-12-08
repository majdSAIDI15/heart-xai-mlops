"""Cohérence de l'explainer SHAP versionné avec l'enregistrement d'entraînement.

L'explainer est un actif MLOps : une fois rechargé depuis MLflow, il doit
reproduire **exactement** les explications enregistrées au moment de
l'entraînement (valeurs locales, valeur de base, classement global), rester
lié au modèle servi (additivité) et ne contenir aucune donnée patient.
"""

from __future__ import annotations

import os
import subprocess
import sys

import mlflow
import mlflow.shap
import mlflow.xgboost
import numpy as np
import pytest
import shap

from src import config
from src.explain import (
    additivity_error,
    expected_value,
    file_digest,
    global_importance,
    model_margin,
    shap_matrix,
    top_factors,
)

ATOL_SHAP = 1e-5
SHAP_COLS = [f"shap_{f}" for f in config.FEATURES]


@pytest.fixture(scope="module")
def explainer():
    return mlflow.shap.load_explainer(str(config.EXPLAINER_DIR))


@pytest.fixture(scope="module")
def model():
    return mlflow.xgboost.load_model(str(config.MODEL_DIR))


@pytest.fixture(scope="module")
def recomputed(explainer, reference) -> np.ndarray:
    return shap_matrix(explainer, reference[config.FEATURES])


def test_explainer_saved_with_mlflow_shap_flavor():
    mlmodel = (config.EXPLAINER_DIR / "MLmodel").read_text(encoding="utf-8")
    assert "shap:" in mlmodel, "l'explainer doit être sérialisé avec le flavor officiel mlflow.shap"


def test_loaded_explainer_type_and_base_value(explainer, recorded_summary):
    assert isinstance(explainer, shap.TreeExplainer)
    assert expected_value(explainer) == pytest.approx(recorded_summary["base_value"], abs=1e-6)


def test_local_shap_values_match_training_record(recomputed, reference):
    recorded = reference[SHAP_COLS].to_numpy()
    assert recomputed.shape == recorded.shape
    np.testing.assert_allclose(recomputed, recorded, atol=ATOL_SHAP, rtol=0)


def test_local_accuracy_additivity(explainer, model, reference, recomputed):
    """base_value + Σ SHAP = marge (log-odds) du modèle servi, patient par patient."""
    assert additivity_error(explainer, model, reference, recomputed) < 1e-4
    np.testing.assert_allclose(model_margin(model, reference), reference["margin"], atol=1e-5)


def test_explainer_bound_to_served_model(explainer, model, reference, recomputed):
    """La probabilité reconstruite depuis les SHAP = probabilité servie par l'API."""
    margin = expected_value(explainer) + recomputed.sum(axis=1)
    proba_from_shap = 1.0 / (1.0 + np.exp(-margin))
    np.testing.assert_allclose(proba_from_shap, model.predict_proba(reference[config.FEATURES])[:, 1], atol=1e-5)


def test_global_ranking_matches_training_record(recomputed, recorded_summary):
    importance = global_importance(recomputed)
    assert list(importance) == recorded_summary["ranking"]
    assert list(importance)[: config.TOP_K] == recorded_summary["ranking"][: config.TOP_K]
    for feat, value in recorded_summary["global_importance"].items():
        assert importance[feat] == pytest.approx(value, abs=1e-6)


def test_patient_level_top3_identical(recomputed, reference):
    recorded = reference[SHAP_COLS].to_numpy()
    for i in range(len(reference)):
        x = reference.iloc[i]
        got = [f["feature"] for f in top_factors(recomputed[i], x)]
        exp = [f["feature"] for f in top_factors(recorded[i], x)]
        assert got == exp, f"top-3 différent pour le patient de référence #{i}"


def test_explainer_embeds_no_patient_data(explainer):
    """Mode tree_path_dependent : pas de jeu de fond -> aucune donnée patient dans l'artefact."""
    assert getattr(explainer, "data", None) is None
    assert explainer.feature_perturbation == "tree_path_dependent"


def test_artifact_digests_match_metadata(trained_bundle):
    """Intégrité : les artefacts servis sont bien ceux tracés à l'entraînement."""
    assert file_digest(config.EXPLAINER_DIR) == trained_bundle["explainer"]["sha256"]
    assert file_digest(config.MODEL_DIR) == trained_bundle["model"]["sha256"]


def test_explainer_artifact_is_self_contained(tmp_path, reference):
    """L'artefact se recharge dans un processus vierge, hors du dépôt (code embarqué via code_paths)."""
    script = (
        "import sys, contextlib, io, numpy as np, pandas as pd, mlflow.shap\n"
        "assert not any('heart-xai-mlops' in p for p in sys.path[1:] if p)\n"
        "with contextlib.redirect_stdout(io.StringIO()):\n"
        f"    e = mlflow.shap.load_explainer({str(config.EXPLAINER_DIR)!r})\n"
        f"X = pd.read_csv({str(config.SHAP_REFERENCE_PATH)!r})[{config.FEATURES!r}]\n"
        "print(type(e).__name__, float(np.abs(e.shap_values(X)).sum()))\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    name, total = out.stdout.strip().splitlines()[-1].split()
    assert name == "PersistentTreeExplainer"
    expected = float(np.abs(reference[SHAP_COLS].to_numpy()).sum())
    assert float(total) == pytest.approx(expected, rel=1e-6)


def test_registry_explainer_reproduces_bundle(trained_bundle, reference, recomputed):
    """L'explainer enregistré dans le run MLflow est identique au bundle exporté."""
    db = config.ROOT / "mlflow.db"
    if not db.exists():
        pytest.skip("pas de tracking MLflow local (ex. image Docker)")
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    run_explainer = mlflow.shap.load_explainer(f"runs:/{trained_bundle['run_id']}/explainer")
    np.testing.assert_allclose(shap_matrix(run_explainer, reference[config.FEATURES]), recomputed, atol=ATOL_SHAP)
