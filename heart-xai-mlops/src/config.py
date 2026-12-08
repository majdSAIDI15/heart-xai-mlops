"""Configuration centrale du pipeline MLOps explicable (risque cardiaque).

Toutes les constantes partagées (chemins, noms MLflow, schéma clinique des
variables, seuils de monitoring) sont regroupées ici pour garantir une source
de vérité unique entre l'entraînement, l'API, les tests et le monitoring.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Chemins
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
UCI_BASE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease"

# Fichiers sources UCI (Cleveland = jeu d'entraînement ; autres sites = dérive réelle)
SITES = {
    "cleveland": "processed.cleveland.data",
    "hungarian": "processed.hungarian.data",
    "switzerland": "processed.switzerland.data",
    "va": "processed.va.data",
}
TRAIN_SITE = "cleveland"

# Bundle de service exporté au format MLflow (portable, utilisé par l'API / Docker)
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", ROOT / "artifacts"))
MODEL_DIR = ARTIFACTS_DIR / "model"
EXPLAINER_DIR = ARTIFACTS_DIR / "explainer"
REFERENCE_DIR = ARTIFACTS_DIR / "reference"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
SHAP_REFERENCE_PATH = REFERENCE_DIR / "shap_reference.csv"
GLOBAL_IMPORTANCE_PATH = REFERENCE_DIR / "shap_global_importance.json"

# Journal d'audit des prédictions (JSON Lines, pseudonymisé)
AUDIT_LOG_PATH = Path(os.getenv("AUDIT_LOG_PATH", ROOT / "logs" / "audit" / "predictions.jsonl"))

# --------------------------------------------------------------------------- #
# MLflow
# --------------------------------------------------------------------------- #
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///" + (ROOT / "mlflow.db").as_posix())
MLFLOW_ARTIFACT_ROOT = (ROOT / "mlruns").as_uri()
EXPERIMENT_NAME = "heart-risk-xai"
REGISTERED_MODEL_NAME = "heart-risk-xgboost"
REGISTERED_EXPLAINER_NAME = "heart-risk-shap-explainer"
CHAMPION_ALIAS = "champion"

# --------------------------------------------------------------------------- #
# Modélisation
# --------------------------------------------------------------------------- #
SEED = 42
TEST_SIZE = 0.25
DECISION_THRESHOLD = 0.5
XGB_PARAMS = {
    "n_estimators": 200,
    "max_depth": 3,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 2,
    "reg_lambda": 1.0,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "n_jobs": 1,  # déterminisme inter-plateformes (Windows local / Linux CI)
    "random_state": SEED,
}

# --------------------------------------------------------------------------- #
# Schéma clinique des 13 variables (ordre = ordre du modèle)
# --------------------------------------------------------------------------- #
FEATURES: list[str] = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]
TARGET = "target"

FEATURE_META: dict[str, dict] = {
    "age": {"label": "Âge", "unit": "ans", "kind": "num", "range": (18, 100)},
    "sex": {"label": "Sexe", "unit": "", "kind": "cat", "codes": {0: "femme", 1: "homme"}},
    "cp": {
        "label": "Type de douleur thoracique", "unit": "", "kind": "cat",
        "codes": {1: "angine typique", 2: "angine atypique", 3: "douleur non angineuse", 4: "asymptomatique"},
    },
    "trestbps": {"label": "Pression artérielle au repos", "unit": "mmHg", "kind": "num", "range": (80, 220)},
    "chol": {"label": "Cholestérol sérique", "unit": "mg/dl", "kind": "num", "range": (100, 600)},
    "fbs": {"label": "Glycémie à jeun > 120 mg/dl", "unit": "", "kind": "cat", "codes": {0: "non", 1: "oui"}},
    "restecg": {
        "label": "ECG au repos", "unit": "", "kind": "cat",
        "codes": {0: "normal", 1: "anomalie ST-T", 2: "hypertrophie VG"},
    },
    "thalach": {"label": "Fréquence cardiaque max. à l'effort", "unit": "bpm", "kind": "num", "range": (60, 220)},
    "exang": {"label": "Angine induite par l'effort", "unit": "", "kind": "cat", "codes": {0: "non", 1: "oui"}},
    "oldpeak": {"label": "Sous-décalage ST à l'effort", "unit": "mm", "kind": "num", "range": (0.0, 7.0)},
    "slope": {
        "label": "Pente du segment ST à l'effort", "unit": "", "kind": "cat",
        "codes": {1: "ascendante", 2: "plate", 3: "descendante"},
    },
    "ca": {"label": "Vaisseaux colorés (fluoroscopie)", "unit": "", "kind": "cat", "codes": {0: "0", 1: "1", 2: "2", 3: "3"}},
    "thal": {
        "label": "Scintigraphie au thallium", "unit": "", "kind": "cat",
        "codes": {3: "normale", 6: "défaut fixe", 7: "défaut réversible"},
    },
}

# Plausibilité clinique attendue : signe de la corrélation (valeur, SHAP)
# Connaissances cardiologiques établies, utilisées comme garde-fou en CI.
EXPECTED_SHAP_DIRECTION: dict[str, int] = {
    "ca": +1,        # plus de vaisseaux atteints -> risque accru
    "oldpeak": +1,   # sous-décalage ST plus marqué -> ischémie
    "exang": +1,     # angine d'effort -> risque accru
    "thalach": -1,   # meilleure FC max à l'effort -> risque moindre
    "age": +1,
}

# --------------------------------------------------------------------------- #
# Monitoring de dérive
# --------------------------------------------------------------------------- #
PSI_BINS = 10
PSI_WARNING = 0.10   # seuils usuels (Siddiqi, credit scoring)
PSI_ALERT = 0.25
KS_PVALUE = 0.01
TOP_K = 3
# Résolution minimale des classes du PSI des SHAP (log-odds) : 0,05 ≈ 5 % de variation de l'odds
SHAP_PSI_MIN_WIDTH = 0.05
