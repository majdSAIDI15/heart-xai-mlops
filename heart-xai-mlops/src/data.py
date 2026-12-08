"""Chargement, validation et préparation du jeu UCI Heart Disease.

- Cleveland (303 patients) sert à l'entraînement / la référence.
- Hongrie, Suisse et VA Long Beach servent de *sites de déploiement* pour
  étudier une dérive clinique réelle (populations et pratiques différentes).

Règles de qualité appliquées (identiques à l'entraînement et en production) :
- '?' -> valeur manquante (NaN), gérée nativement par XGBoost ;
- valeurs physiologiquement impossibles (cholestérol = 0, PA = 0) -> NaN ;
- cible binaire : ``num > 0`` (présence d'une sténose > 50 %).
"""

from __future__ import annotations

import hashlib
import logging
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config

logger = logging.getLogger(__name__)

RAW_COLUMNS = config.FEATURES + ["num"]

# Valeurs impossibles cliniquement -> manquantes (codage "0 = non mesuré" de certains sites)
IMPOSSIBLE_ZERO = ["chol", "trestbps"]


def raw_path(site: str = config.TRAIN_SITE) -> Path:
    return config.RAW_DIR / config.SITES[site]


def download_site(site: str, force: bool = False) -> Path:
    """Télécharge un fichier UCI si absent (les fichiers sont versionnés dans le dépôt)."""
    path = raw_path(site)
    if path.exists() and not force:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{config.UCI_BASE_URL}/{config.SITES[site]}"
    logger.info("Téléchargement %s", url)
    urllib.request.urlretrieve(url, path)  # noqa: S310 (URL fixe, source publique UCI)
    return path


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def clean(df: pd.DataFrame, keep_num: bool = False) -> pd.DataFrame:
    """Applique les règles de qualité de données et construit la cible binaire."""
    df = df.copy()
    for col in config.FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in IMPOSSIBLE_ZERO:
        df.loc[df[col] == 0, col] = np.nan
    if "num" in df.columns:
        df["num"] = pd.to_numeric(df["num"])
        df[config.TARGET] = (df["num"] > 0).astype(int)
        if not keep_num:
            df = df.drop(columns="num")
    return df


def load_site(site: str = config.TRAIN_SITE, keep_num: bool = False) -> pd.DataFrame:
    """Charge un site UCI nettoyé (13 variables + ``target``, + ``num`` si demandé)."""
    path = download_site(site)
    df = pd.read_csv(path, header=None, names=RAW_COLUMNS, na_values="?")
    df = clean(df, keep_num=keep_num)
    df.insert(0, "site", site)
    return df.reset_index(drop=True)


def load_all_sites() -> pd.DataFrame:
    return pd.concat([load_site(s) for s in config.SITES], ignore_index=True)


def validate_schema(df: pd.DataFrame) -> list[str]:
    """Contrôles de schéma simples ; retourne la liste des anomalies détectées."""
    issues: list[str] = []
    missing_cols = [c for c in config.FEATURES if c not in df.columns]
    if missing_cols:
        issues.append(f"colonnes manquantes: {missing_cols}")
        return issues
    for col, meta in config.FEATURE_META.items():
        s = df[col].dropna()
        if meta["kind"] == "num":
            lo, hi = meta["range"]
            n_out = int(((s < lo) | (s > hi)).sum())
            if n_out:
                issues.append(f"{col}: {n_out} valeur(s) hors plage [{lo}, {hi}]")
        else:
            bad = sorted(set(s.astype(int)) - set(meta["codes"]))
            if bad:
                issues.append(f"{col}: codes inconnus {bad}")
    if config.TARGET in df.columns and not set(df[config.TARGET].unique()) <= {0, 1}:
        issues.append("cible non binaire")
    return issues


def split(df: pd.DataFrame, test_size: float = config.TEST_SIZE, seed: int = config.SEED):
    """Découpage stratifié train / test (le test sert de fenêtre de référence)."""
    X = df[config.FEATURES]
    y = df[config.TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
