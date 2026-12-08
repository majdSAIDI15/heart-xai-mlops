"""Simule du trafic clinique vers l'API pour alimenter le journal d'audit.

Les patients sont tirés d'un site UCI et envoyés à ``/predict`` :
    python monitoring/simulate_traffic.py --site cleveland --n 100           # API en processus (TestClient)
    python monitoring/simulate_traffic.py --site va --n 150 --url http://127.0.0.1:8000

Les dossiers incomplets sur des champs obligatoires sont rejetés par l'API
(HTTP 422) : le taux de rejet est lui-même un indicateur de qualité de données.
Enchaîner ensuite : ``python monitoring/drift_report.py --window 150``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.data import load_site, split  # noqa: E402

FLOAT_FIELDS = {"trestbps", "chol", "thalach", "oldpeak"}


def to_payload(row: pd.Series, ref: str) -> dict:
    payload = {}
    for f in config.FEATURES:
        v = row[f]
        if pd.isna(v):
            payload[f] = None
        else:
            payload[f] = float(v) if f in FLOAT_FIELDS else int(v)
    payload["patient_ref"] = ref
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--site", choices=list(config.SITES), default="cleveland")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--url", default=None, help="URL d'une API déjà lancée (sinon TestClient en processus)")
    args = parser.parse_args(argv)

    df = load_site(args.site)
    if args.site == config.TRAIN_SITE:
        # Production sans dérive = nouveaux patients de la même population : patients du test,
        # jamais vus à l'entraînement (les patients d'entraînement ont des SHAP « in-sample »).
        _, X_test, _, _ = split(df)
        df = df.loc[X_test.index]
    rng = np.random.default_rng(args.seed)
    sample = df.iloc[rng.integers(0, len(df), args.n)].reset_index(drop=True)

    if args.url:
        import httpx

        client = httpx.Client(base_url=args.url, timeout=10)
        ctx = None
    else:
        from fastapi.testclient import TestClient

        from src.app import app

        ctx = TestClient(app)
        client = ctx.__enter__()

    ok = rejected = 0
    try:
        for i, row in sample.iterrows():
            r = client.post("/predict", json=to_payload(row, f"{args.site.upper()}-{args.seed}-{i:05d}"))
            if r.status_code == 200:
                ok += 1
            else:
                rejected += 1
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)
    print(f"{ok} prédictions journalisées, {rejected} dossiers rejetés par la validation "
          f"({100 * rejected / max(1, ok + rejected):.1f} %) -> {config.AUDIT_LOG_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
