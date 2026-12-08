"""Tests des statistiques de dérive (PSI, KS) et du rapport de dérive SHAP."""

from __future__ import annotations

import numpy as np
import pytest

from monitoring.drift_report import compute_drift, ks, psi, psi_critical, psi_pvalue, score_frame
from src import config


@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(0)


def test_psi_zero_for_identical_distributions(rng):
    x = rng.normal(size=2000)
    assert psi(x, x) == pytest.approx(0.0, abs=1e-9)


def test_psi_small_for_same_distribution(rng):
    assert psi(rng.normal(size=5000), rng.normal(size=5000)) < 0.02


def test_psi_large_for_shifted_distribution(rng):
    assert psi(rng.normal(size=2000), rng.normal(loc=1.0, size=2000)) > config.PSI_ALERT


def test_psi_handles_discrete_and_constant_values():
    ref = np.array([0, 0, 0, 1, 1, 2] * 20, dtype=float)
    assert np.isfinite(psi(ref, ref[::-1]))
    assert np.isfinite(psi(np.ones(50), np.ones(40)))
    assert psi(np.ones(50), np.zeros(40)) > config.PSI_ALERT


def test_psi_treats_missingness_shift_as_drift(rng):
    x = rng.normal(size=500)
    y = x.copy()
    y[::10] = np.nan  # un examen soudain non renseigné pour 10 % des patients
    assert psi(x, y) > config.PSI_ALERT
    assert psi(y, y.copy()) == pytest.approx(0.0, abs=1e-9)


def test_psi_significance_accounts_for_sample_size():
    assert psi_pvalue(0.15, 50, 50, 10) > 0.01       # petit échantillon : non significatif
    assert psi_pvalue(0.15, 5000, 5000, 10) < 1e-6   # grand échantillon : significatif
    assert psi_critical(76, 76, 10) > psi_critical(1000, 1000, 10)


def test_ks_statistic(rng):
    d, p = ks(rng.normal(size=1000), rng.normal(size=1000))
    assert p > 0.01
    d, p = ks(rng.normal(size=1000), rng.normal(loc=0.5, size=1000))
    assert d > 0.15 and p < 1e-6


def test_no_false_alert_on_new_patients_of_same_population(reference):
    """Patients jamais vus de la même population (test Cleveland ré-échantillonné) : pas d'alerte."""
    rng = np.random.default_rng(123)
    statuses = []
    for _ in range(10):
        batch = reference[config.FEATURES].iloc[rng.integers(0, len(reference), 150)]
        statuses.append(compute_drift(reference, score_frame(batch))["status"])
    assert "ALERT" not in statuses


def test_no_drift_on_reference_itself(reference):
    result = compute_drift(reference, reference)
    assert result["status"] == "OK"
    assert result["shap_drift_score"] == pytest.approx(0.0, abs=1e-9)
    assert result["ranking_agreement"]["topk_identical"] == 1.0


def test_measurement_drift_on_key_feature_raises_alert(reference):
    """Sous-estimation de 70 % du sous-décalage ST et +25 bpm de FC max : le modèle change d'avis."""
    drifted = reference[config.FEATURES].copy()
    drifted["oldpeak"] = drifted["oldpeak"] * 0.3
    drifted["thalach"] = (drifted["thalach"] + 25).clip(upper=220)
    scored = score_frame(drifted)
    flips = ((scored["proba"] >= 0.5) != (reference["proba"] >= 0.5)).mean()
    assert flips > 0.05  # des décisions s'inversent...
    result = compute_drift(reference, scored)
    assert result["status"] == "ALERT"  # ...et la dérive des explications le signale
    top2 = [r["feature"] for r in sorted(result["shap"], key=lambda r: -r["psi"])[:2]]
    assert set(top2) == {"oldpeak", "thalach"}  # ...et désigne les bonnes variables
    # Pas d'assertion sur le statut par variable : la p-valeur KS au seuil de 1 % est sensible aux
    # écarts flottants Windows/Linux (constaté en CI) ; l'ampleur de la dérive, elle, est robuste.
    assert {r["feature"]: r for r in result["shap"]}["oldpeak"]["psi"] > config.PSI_ALERT
    assert result["shap_drift_score"] > 0.05


def test_irrelevant_feature_drift_has_low_shap_impact(reference, recorded_summary):
    """Une dérive sur la variable la moins utilisée par le modèle pèse peu dans le score SHAP."""
    least = recorded_summary["ranking"][-1]
    drifted = reference[config.FEATURES].copy()
    if config.FEATURE_META[least]["kind"] == "num":
        drifted[least] = drifted[least] * 1.5
    else:
        drifted[least] = drifted[least].max()
    result = compute_drift(reference, score_frame(drifted))
    raw = {r["feature"]: r["psi"] for r in result["features"]}
    assert raw[least] > config.PSI_ALERT              # la variable brute dérive fortement...
    assert result["shap_drift_score"] < config.PSI_WARNING  # ...mais pas le raisonnement du modèle
