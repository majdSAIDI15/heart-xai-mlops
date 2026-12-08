"""Tests de la couche données et du contrôle de classement SHAP (gate CI)."""

from __future__ import annotations

import copy

import numpy as np

from src import config, data
from src.shap_gate import evaluate_gate, load_baseline


def test_cleveland_schema_and_target():
    df = data.load_site("cleveland")
    assert len(df) == 303
    assert set(config.FEATURES + [config.TARGET]) <= set(df.columns)
    assert set(df[config.TARGET].unique()) == {0, 1}
    assert 0.40 < df[config.TARGET].mean() < 0.50
    assert data.validate_schema(df) == []


def test_impossible_zero_values_become_missing():
    df = data.load_site("switzerland")
    assert (df["chol"] == 0).sum() == 0
    assert df["chol"].isna().mean() > 0.9  # le site suisse ne mesurait pas le cholestérol


def test_split_is_stratified_disjoint_and_reproducible():
    df = data.load_site("cleveland")
    X_tr, X_te, y_tr, y_te = data.split(df)
    X_tr2, X_te2, _, _ = data.split(df)
    assert set(X_tr.index).isdisjoint(X_te.index)
    assert list(X_te.index) == list(X_te2.index)
    assert abs(y_tr.mean() - y_te.mean()) < 0.03


def test_data_fingerprint_is_traced(trained_bundle):
    assert trained_bundle["data"]["sha256"] == data.file_sha256(data.raw_path("cleveland"))


def _current(recorded_summary):
    return copy.deepcopy(recorded_summary["global_importance"]), copy.deepcopy(recorded_summary["clinical_direction"])


def test_gate_passes_on_approved_baseline(recorded_summary):
    baseline = load_baseline()
    assert baseline is not None, "baseline SHAP approuvée manquante (monitoring/baseline/shap_baseline.json)"
    imp, dirs = _current(recorded_summary)
    result = evaluate_gate(imp, dirs, baseline)
    assert result["passed"], result


def test_gate_blocks_reordered_explanations(recorded_summary):
    baseline = load_baseline()
    imp, dirs = _current(recorded_summary)
    feats = list(imp)
    values = list(imp.values())
    shuffled = dict(zip(feats[::-1], values))  # classement inversé
    shuffled = dict(sorted(shuffled.items(), key=lambda kv: -kv[1]))
    result = evaluate_gate(shuffled, dirs, baseline)
    assert not result["passed"]
    assert not result["checks"]["top3_same_set"]["passed"]


def test_gate_blocks_sensitive_attribute_in_top3(recorded_summary):
    baseline = load_baseline()
    imp, dirs = _current(recorded_summary)
    imp["sex"] = max(imp.values()) * 2
    imp = dict(sorted(imp.items(), key=lambda kv: -kv[1]))
    assert not evaluate_gate(imp, dirs, baseline)["checks"]["no_sensitive_top3"]["passed"]


def test_gate_blocks_clinically_implausible_direction(recorded_summary):
    baseline = load_baseline()
    imp, dirs = _current(recorded_summary)
    dirs["oldpeak"] = -abs(dirs["oldpeak"])  # « plus d'ischémie = moins de risque » : implausible
    result = evaluate_gate(imp, dirs, baseline)
    assert not result["checks"]["clinical_direction"]["passed"]


def test_gate_blocks_broken_additivity(recorded_summary):
    baseline = load_baseline()
    imp, dirs = _current(recorded_summary)
    assert not evaluate_gate(imp, dirs, baseline, additivity_error=0.5)["checks"]["additivity"]["passed"]
    assert np.isfinite(evaluate_gate(imp, dirs, baseline)["agreement"]["kendall_tau"])
