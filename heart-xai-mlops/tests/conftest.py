"""Fixtures partagées : garantit qu'un bundle entraîné existe avant les tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def trained_bundle() -> dict:
    """Entraîne le modèle si le bundle MLflow n'existe pas encore (exécution autonome de pytest)."""
    if not config.METADATA_PATH.exists():
        from src import train

        train.main(["--no-figures"])
    return json.loads(config.METADATA_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def reference() -> pd.DataFrame:
    return pd.read_csv(config.SHAP_REFERENCE_PATH)


@pytest.fixture(scope="session")
def recorded_summary() -> dict:
    return json.loads(config.GLOBAL_IMPORTANCE_PATH.read_text(encoding="utf-8"))
