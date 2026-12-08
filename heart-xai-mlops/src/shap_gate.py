"""Contrôle de classement SHAP (« SHAP ranking gate ») exécuté en CI.

Un modèle candidat n'est promu que si ses explications globales restent
cohérentes avec la baseline approuvée (``monitoring/baseline/shap_baseline.json``) :

1. ``top3_same_set``      : mêmes 3 facteurs globaux principaux ;
2. ``kendall_tau``        : accord de classement global >= seuil ;
3. ``no_sensitive_top3``  : aucun attribut sensible (sexe) dans le top-3 ;
4. ``clinical_direction`` : le sens des effets respecte la connaissance
   cardiologique (ex. sous-décalage ST élevé -> risque accru) ;
5. ``additivity``         : base + somme(SHAP) = sortie du modèle (explainer lié au bon modèle).

Usage :
    python -m src.shap_gate                    # évalue, code retour 1 si échec
    python -m src.shap_gate --update-baseline  # approuve la référence courante (acte humain tracé)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

from src import config
from src.explain import ranking_agreement

BASELINE_PATH = config.ROOT / "monitoring" / "baseline" / "shap_baseline.json"
RULES = {
    "min_kendall_tau": 0.60,
    "sensitive_attributes": ["sex"],
    "max_additivity_error": 1e-4,
    "min_abs_direction_rho": 0.10,
}


def load_baseline() -> dict | None:
    if BASELINE_PATH.exists():
        return json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    return None


def evaluate_gate(importance: dict, directions: dict, baseline: dict,
                  additivity_error: float = 0.0, rules: dict = RULES) -> dict:
    k = config.TOP_K
    base_rank = list(baseline["global_importance"])
    cand_rank = list(importance)
    agreement = ranking_agreement(baseline["global_importance"], importance)
    checks: dict[str, dict] = {
        "top3_same_set": {
            "passed": set(base_rank[:k]) == set(cand_rank[:k]),
            "baseline": base_rank[:k], "candidate": cand_rank[:k],
        },
        "kendall_tau": {
            "passed": agreement["kendall_tau"] >= rules["min_kendall_tau"],
            "value": round(agreement["kendall_tau"], 4), "threshold": rules["min_kendall_tau"],
        },
        "no_sensitive_top3": {
            "passed": not set(rules["sensitive_attributes"]) & set(cand_rank[:k]),
            "sensitive": rules["sensitive_attributes"],
        },
        "additivity": {
            "passed": additivity_error <= rules["max_additivity_error"],
            "value": additivity_error, "threshold": rules["max_additivity_error"],
        },
    }
    dir_detail = {}
    for feat, expected in config.EXPECTED_SHAP_DIRECTION.items():
        rho = directions.get(feat, 0.0)
        ok = (rho * expected) >= rules["min_abs_direction_rho"]
        dir_detail[feat] = {"rho": round(rho, 3), "expected_sign": expected, "passed": ok}
    checks["clinical_direction"] = {"passed": all(d["passed"] for d in dir_detail.values()), "detail": dir_detail}
    return {
        "passed": all(c["passed"] for c in checks.values()),
        "checks": checks,
        "agreement": agreement,
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def to_markdown(result: dict) -> str:
    icon = {True: "✅", False: "❌"}
    lines = [f"## Contrôle de classement SHAP : {icon[result['passed']]} "
             f"{'VALIDÉ' if result['passed'] else 'REFUSÉ'}", "", "| Contrôle | Résultat | Détail |", "|---|---|---|"]
    for name, c in result["checks"].items():
        detail = {k: v for k, v in c.items() if k not in ("passed", "detail")}
        if "detail" in c:
            detail = {f: d["rho"] for f, d in c["detail"].items()}
        lines.append(f"| `{name}` | {icon[c['passed']]} | `{json.dumps(detail, ensure_ascii=False)}` |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--update-baseline", action="store_true", help="approuver la référence SHAP courante")
    parser.add_argument("--approved-by", default=os.getenv("USERNAME", os.getenv("USER", "unknown")))
    args = parser.parse_args(argv)

    if not config.GLOBAL_IMPORTANCE_PATH.exists():
        print("Référence SHAP absente : lancez d'abord `python -m src.train`.", file=sys.stderr)
        return 2
    current = json.loads(config.GLOBAL_IMPORTANCE_PATH.read_text(encoding="utf-8"))
    metadata = json.loads(config.METADATA_PATH.read_text(encoding="utf-8")) if config.METADATA_PATH.exists() else {}

    if args.update_baseline:
        BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
        baseline = {
            "global_importance": current["global_importance"],
            "ranking": current["ranking"],
            "clinical_direction": current["clinical_direction"],
            "approved_by": args.approved_by,
            "approved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model_version": metadata.get("model", {}).get("version"),
            "explainer_version": metadata.get("explainer", {}).get("version"),
            "data_sha256": metadata.get("data", {}).get("sha256"),
        }
        BASELINE_PATH.write_text(json.dumps(baseline, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Baseline SHAP approuvée -> {BASELINE_PATH}")
        return 0

    baseline = load_baseline()
    if baseline is None:
        print("Aucune baseline : exécutez `python -m src.shap_gate --update-baseline`.", file=sys.stderr)
        return 2
    add_err = float(metadata.get("shap", {}).get("additivity_max_error", 0.0))
    result = evaluate_gate(current["global_importance"], current["clinical_direction"], baseline, add_err)
    report = to_markdown(result)
    print(report)
    out = config.ARTIFACTS_DIR / "shap_gate_report.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(report)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
