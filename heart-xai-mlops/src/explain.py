"""Utilitaires SHAP partagés par l'entraînement, l'API, les tests et le monitoring.

Choix de conception :
- ``shap.TreeExplainer`` en mode *tree_path_dependent* : aucun jeu de fond
  (background) n'est requis, donc **aucune donnée patient n'est embarquée
  dans l'explainer sérialisé** (point important pour la confidentialité).
- Les valeurs SHAP sont exprimées en **log-odds** (sortie brute XGBoost) :
  propriété d'additivité exacte ``base_value + somme(SHAP) = marge du modèle``.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from scipy.stats import kendalltau, spearmanr
from shap._serializable import Deserializer, Serializer

from src import config

_BLOCK = "heart_xai.PersistentTreeExplainer"


class PersistentTreeExplainer(shap.TreeExplainer):
    """``shap.TreeExplainer`` à sérialisation symétrique, compatible ``mlflow.shap``.

    Avec shap 0.49, ``Explainer.save`` écrit un champ ``data`` que
    ``Explainer.load`` ne relit pas pour un TreeExplainer, et sérialise
    l'ensemble d'arbres interne au lieu du modèle d'origine : l'explainer
    enregistré par ``mlflow.shap`` ne peut alors pas être rechargé. Cette
    sous-classe sérialise le **modèle d'origine** et les **paramètres du
    constructeur**, puis reconstruit un explainer strictement identique au
    chargement (vérifié par ``tests/test_shap_consistency.py``).
    """

    def __init__(self, model, feature_names=None, model_output="raw", feature_perturbation="tree_path_dependent"):
        super().__init__(model, feature_names=feature_names, model_output=model_output,
                         feature_perturbation=feature_perturbation)
        self._init_args = {"feature_names": list(feature_names) if feature_names is not None else None,
                           "model_output": model_output, "feature_perturbation": feature_perturbation}
        self._sync_expected_value()

    def _sync_expected_value(self) -> None:
        """Aligne la valeur de base sur le terme de biais TreeSHAP natif d'XGBoost.

        Détecté par ``test_shap_consistency`` : avec shap 0.49 + XGBoost 3, la
        valeur de base exposée avant tout calcul vaut ``logit(base_score)``
        (−0,168) alors que les SHAP calculés s'additionnent à partir du biais
        réel (−0,150). Ce biais est constant en mode tree_path_dependent.
        """
        if getattr(self.model, "model_type", None) != "xgboost":
            return
        import xgboost

        booster = self.model.original_model
        booster = booster.get_booster() if hasattr(booster, "get_booster") else booster
        row = xgboost.DMatrix(np.full((1, booster.num_features()), np.nan), feature_names=booster.feature_names)
        self.expected_value = float(booster.predict(row, pred_contribs=True)[0, -1])

    def save(self, out_file, model_saver=None, masker_saver=None):  # noqa: ARG002 (signature shap)
        pickle.dump(type(self), out_file)
        with Serializer(out_file, _BLOCK, version=0) as s:
            s.save("model", self.model.original_model)
            for key, value in self._init_args.items():
                s.save(key, value)

    @classmethod
    def load(cls, in_file, model_loader=None, masker_loader=None, instantiate=True):  # noqa: ARG003
        if instantiate:
            return cls._instantiated_load(in_file, model_loader=model_loader, masker_loader=masker_loader)
        kwargs = {}
        with Deserializer(in_file, _BLOCK, min_version=0, max_version=0) as s:
            kwargs["model"] = s.load("model")
            for key in ("feature_names", "model_output", "feature_perturbation"):
                kwargs[key] = s.load(key)
        return kwargs


def build_explainer(model) -> PersistentTreeExplainer:
    return PersistentTreeExplainer(model, feature_names=config.FEATURES)


def load_explainer(uri: str):
    """Charge l'explainer via ``mlflow.shap`` (en masquant les ``print`` de débogage de shap 0.49)."""
    import mlflow.shap

    with contextlib.redirect_stdout(io.StringIO()):
        return mlflow.shap.load_explainer(uri)


def expected_value(explainer) -> float:
    ev = explainer.expected_value
    return float(np.ravel(ev)[0])


def shap_matrix(explainer, X: pd.DataFrame) -> np.ndarray:
    """Matrice SHAP (n_patients, n_variables) en log-odds."""
    values = explainer.shap_values(X[config.FEATURES])
    if isinstance(values, list):  # compat. anciennes versions multi-sorties
        values = values[-1]
    return np.asarray(values, dtype=float)


def model_margin(model, X: pd.DataFrame) -> np.ndarray:
    """Sortie brute (log-odds) du booster XGBoost."""
    return np.asarray(model.predict(X[config.FEATURES], output_margin=True), dtype=float)


def additivity_error(explainer, model, X: pd.DataFrame, sv: np.ndarray | None = None) -> float:
    """Écart max à la propriété d'additivité (précision locale) de SHAP."""
    sv = shap_matrix(explainer, X) if sv is None else sv
    recon = sv.sum(axis=1) + expected_value(explainer)
    return float(np.max(np.abs(recon - model_margin(model, X))))


def global_importance(sv: np.ndarray) -> dict[str, float]:
    """Importance globale = moyenne des |SHAP|, triée décroissante."""
    imp = np.abs(sv).mean(axis=0)
    order = np.argsort(-imp)
    return {config.FEATURES[i]: float(imp[i]) for i in order}


def ranking(importance: dict[str, float]) -> list[str]:
    return list(importance.keys())


def ranking_agreement(ref: dict[str, float], cur: dict[str, float]) -> dict[str, float]:
    """Accord de classement entre deux importances globales."""
    feats = config.FEATURES
    a = np.array([ref[f] for f in feats])
    b = np.array([cur[f] for f in feats])
    k = config.TOP_K
    top_ref, top_cur = set(ranking(ref)[:k]), set(ranking(cur)[:k])
    return {
        "kendall_tau": float(kendalltau(a, b).statistic),
        "spearman_rho": float(spearmanr(a, b).statistic),
        "topk_jaccard": len(top_ref & top_cur) / len(top_ref | top_cur),
        "topk_identical": float(ranking(ref)[:k] == ranking(cur)[:k]),
    }


def clinical_direction(sv: np.ndarray, X: pd.DataFrame) -> dict[str, float]:
    """Corrélation de Spearman entre valeur clinique et contribution SHAP."""
    out = {}
    for feat in config.EXPECTED_SHAP_DIRECTION:
        j = config.FEATURES.index(feat)
        x = X[feat].to_numpy(dtype=float)
        mask = ~np.isnan(x)
        out[feat] = float(spearmanr(x[mask], sv[mask, j]).statistic)
    return out


def describe_value(feature: str, value) -> str:
    meta = config.FEATURE_META[feature]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "non renseigné"
    if meta["kind"] == "cat":
        return meta["codes"].get(int(value), str(value))
    unit = f" {meta['unit']}" if meta["unit"] else ""
    return f"{value:g}{unit}"


def top_factors(sv_row: np.ndarray, x_row: pd.Series, k: int = config.TOP_K) -> list[dict]:
    """Top-k facteurs SHAP d'un patient, triés par |contribution| décroissante."""
    order = np.argsort(-np.abs(sv_row))[:k]
    factors = []
    for rank, j in enumerate(order, start=1):
        feat = config.FEATURES[j]
        raw = x_row[feat]
        value = None if pd.isna(raw) else float(raw)
        contrib = float(sv_row[j])
        factors.append({
            "rank": rank,
            "feature": feat,
            "label": config.FEATURE_META[feat]["label"],
            "value": value,
            "value_display": describe_value(feat, value),
            "shap_value": round(contrib, 4),
            "direction": "augmente le risque" if contrib > 0 else "diminue le risque",
        })
    return factors


def file_digest(path: Path) -> str:
    """Empreinte SHA-256 d'un fichier ou d'un dossier (ordre stable, caches Python exclus)."""
    h = hashlib.sha256()
    if Path(path).is_dir():
        files = sorted(p for p in Path(path).rglob("*")
                       if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc")
    else:
        files = [Path(path)]
    for p in files:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()
