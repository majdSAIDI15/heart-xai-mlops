"""Monitoring de dérive des explications SHAP : PSI + Kolmogorov-Smirnov.

Compare la distribution des valeurs SHAP (et, pour contraste, des variables
brutes et des probabilités prédites) entre la **fenêtre de référence**
enregistrée à l'entraînement et une **fenêtre courante** de production.

Sources possibles pour la fenêtre courante :
    python monitoring/drift_report.py                      # journal d'audit de l'API (défaut)
    python monitoring/drift_report.py --site va            # patients d'un autre hôpital UCI
    python monitoring/drift_report.py --current-csv f.csv  # CSV de variables cliniques
Options :
    --window 200       ne garder que les N dernières prédictions du journal
    --fail-on alert    code retour 2 si alerte (1 si avertissement avec --fail-on warning)
    --no-evidently     ne pas générer le rapport HTML Evidently

Sorties (``monitoring/reports/``) : drift_report.json / .md, figure PNG,
evidently_shap_drift.html.

Statistiques :
- PSI = Σ (q_i − p_i)·ln(q_i/p_i) sur 10 classes définies par les quantiles de
  la référence. Sous H0, PSI·(1/n + 1/m)⁻¹ ~ χ²(B−1) (Yurdakul, 2018) : on en
  déduit une p-valeur qui protège contre les fausses alertes des petits
  échantillons cliniques ;
- KS : statistique D et p-valeur du test à deux échantillons (scipy) ;
- score global de dérive SHAP = Σ w_j·min(PSI*_j, 1), où PSI* = PSI − (B−1)(1/n+1/m)
  est corrigé du biais d'échantillonnage (espérance sous H0), pondéré par la part
  d'importance de référence (mean|SHAP|) : une dérive sur une variable dont le
  modèle se sert peu compte peu, contrairement au PSI des variables brutes ;
- alerte si score >= 0,25 ou si une variable *influente* (poids >= 1/2p) voit
  ses contributions dériver fortement (PSI >= 0,25 et significatif).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, ks_2samp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.explain import global_importance, load_explainer, ranking_agreement, shap_matrix  # noqa: E402

REPORTS_DIR = ROOT / "monitoring" / "reports"
SHAP_COLS = [f"shap_{f}" for f in config.FEATURES]
STATUS_ORDER = {"OK": 0, "WARNING": 1, "ALERT": 2}
MATERIAL_WEIGHT = 0.5 / len(config.FEATURES)
PSI_CAP = 1.0


# --------------------------------------------------------------------------- #
# Statistiques de dérive
# --------------------------------------------------------------------------- #
def _clean(a) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    return a[~np.isnan(a)]


def _psi_core(reference, current, bins: int = config.PSI_BINS, eps: float = 1e-4,
              min_width: float = 0.0) -> tuple[float, int]:
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    if len(ref) == 0 or len(cur) == 0:
        return float("nan"), 1
    ref_nan, cur_nan = np.isnan(ref), np.isnan(cur)
    r, c = ref[~ref_nan], cur[~cur_nan]
    inner = np.unique(np.quantile(r, np.linspace(0, 1, bins + 1)[1:-1])) if len(r) else np.array([])
    if min_width > 0 and len(inner) > 1:  # résolution minimale : fusion des classes trop étroites
        kept = [inner[0]]
        for edge in inner[1:]:
            if edge - kept[-1] >= min_width:
                kept.append(edge)
        inner = np.asarray(kept)
    n_bins = len(inner) + 1
    p = np.bincount(np.searchsorted(inner, r, side="right"), minlength=n_bins) / len(ref)
    q = np.bincount(np.searchsorted(inner, c, side="right"), minlength=n_bins) / len(cur)
    if ref_nan.any() or cur_nan.any():  # la valeur manquante est une classe à part entière
        p = np.append(p, ref_nan.mean())
        q = np.append(q, cur_nan.mean())
        n_bins += 1
    p = np.clip(p, eps, None)
    q = np.clip(q, eps, None)
    p, q = p / p.sum(), q / q.sum()
    return float(np.sum((q - p) * np.log(q / p))), n_bins


def psi(reference, current, bins: int = config.PSI_BINS, eps: float = 1e-4, min_width: float = 0.0) -> float:
    """Population Stability Index avec classes = quantiles de la référence.

    Robuste aux distributions discrètes (bornes dupliquées fusionnées) ; les
    valeurs manquantes forment une classe dédiée (une hausse brutale de la
    non-saisie d'un examen est une dérive) ; un lissage ``eps`` évite log(0).
    ``min_width`` impose une largeur minimale aux classes : pour les SHAP
    (log-odds), un écart inférieur à 0,05 n'a pas de portée clinique et ne
    doit pas faire changer un patient de classe.
    """
    return _psi_core(reference, current, bins, eps, min_width)[0]


def psi_n_bins(reference, current=None, bins: int = config.PSI_BINS, min_width: float = 0.0) -> int:
    return _psi_core(reference, reference if current is None else current, bins, min_width=min_width)[1]


def psi_pvalue(value: float, n_ref: int, n_cur: int, n_bins: int) -> float:
    """p-valeur asymptotique du PSI sous H0 (absence de dérive)."""
    if np.isnan(value) or n_bins < 2:
        return float("nan")
    scale = 1.0 / n_ref + 1.0 / n_cur
    return float(chi2.sf(value / scale, df=n_bins - 1))


def psi_critical(n_ref: int, n_cur: int, n_bins: int, alpha: float = config.KS_PVALUE) -> float:
    """Seuil PSI significatif au niveau alpha pour ces tailles d'échantillon."""
    return float(chi2.ppf(1 - alpha, df=max(n_bins - 1, 1)) * (1.0 / n_ref + 1.0 / n_cur))


def ks(reference, current) -> tuple[float, float]:
    ref, cur = _clean(reference), _clean(current)
    if len(ref) == 0 or len(cur) == 0:
        return float("nan"), float("nan")
    res = ks_2samp(ref, cur)
    return float(res.statistic), float(res.pvalue)


def feature_status(value: float, pvalue: float, ks_pvalue: float = float("nan"),
                   alpha: float = config.KS_PVALUE / len(config.FEATURES), ks_alpha: float = config.KS_PVALUE) -> str:
    """Classe une dérive : seuil d'usage (0,10 / 0,25) ET double confirmation statistique.

    - p-valeur χ² du PSI < 1 % / 13 (Bonferroni sur les 13 variables) ;
    - p-valeur KS < 1 % : le KS, sans discrétisation, écarte les artefacts du
      découpage en classes (contributions SHAP en grappes, ex. ``cp``, ``exang``).
    """
    if np.isnan(value) or (not np.isnan(pvalue) and pvalue >= alpha):
        return "stable"
    if not np.isnan(ks_pvalue) and ks_pvalue >= ks_alpha:
        return "stable"
    if value >= config.PSI_ALERT:
        return "alerte"
    if value >= config.PSI_WARNING:
        return "surveillance"
    return "stable"


def drift_table(ref: pd.DataFrame, cur: pd.DataFrame, columns: list[str], names: list[str] | None = None,
                weights: dict[str, float] | None = None, min_width: float = 0.0) -> pd.DataFrame:
    rows = []
    for col, name in zip(columns, names or columns):
        value, nb = _psi_core(ref[col], cur[col], min_width=min_width)
        n_ref, n_cur = len(ref), len(cur)
        pval = psi_pvalue(value, n_ref, n_cur, nb) if n_ref and n_cur else float("nan")
        d, ks_p = ks(ref[col], cur[col])
        rows.append({
            "feature": name, "psi": value, "n_bins": nb, "psi_pvalue": pval, "ks_stat": d, "ks_pvalue": ks_p,
            "missing_ref": float(ref[col].isna().mean()), "missing_cur": float(cur[col].isna().mean()),
            "weight": (weights or {}).get(name, np.nan), "status": feature_status(value, pval, ks_p),
        })
    return pd.DataFrame(rows)


def psi_excess(psis, n_bins, n_ref: int, n_cur: int) -> np.ndarray:
    """PSI corrigé du biais d'échantillonnage : max(0, PSI − (B−1)(1/n + 1/m)).

    Sous H0, E[PSI] ≈ (B−1)(1/n + 1/m) : avec 76 patients de référence et
    80 courants, un PSI de ~0,2 est attendu *sans aucune dérive*. Seul l'excès
    par rapport à ce niveau est une dérive.
    """
    p = np.nan_to_num(np.asarray(psis, dtype=float), nan=0.0)
    bias = (np.asarray(n_bins, dtype=float) - 1) * (1.0 / n_ref + 1.0 / n_cur)
    return np.maximum(0.0, p - bias)


def shap_drift_score(psis, weights, n_bins=None, n_ref: int | None = None, n_cur: int | None = None,
                     cap: float = PSI_CAP) -> float:
    """Score agrégé de dérive des explications : Σ w_j · min(PSI*_j, cap), Σ w_j = 1.

    w_j = part de l'importance SHAP de référence portée par la variable j ;
    PSI* = PSI corrigé du biais d'échantillonnage (si n_bins, n_ref, n_cur sont
    fournis). La saturation (cap = 1 : distributions quasi disjointes) empêche
    une variable peu influente mais entièrement décalée de dominer le score.
    """
    p = np.nan_to_num(np.asarray(psis, dtype=float), nan=0.0)
    if n_bins is not None and n_ref and n_cur:
        p = psi_excess(p, n_bins, n_ref, n_cur)
    w = np.asarray(weights, dtype=float)
    return float(np.sum(w * np.minimum(p, cap)) / np.sum(w))


_THRESHOLD_CACHE: dict = {}


def bootstrap_threshold(ref: pd.DataFrame, n_cur: int, weights: np.ndarray, n_boot: int = 200,
                        q: float = 0.99, seed: int = 0) -> float:
    """Seuil de surveillance calibré : quantile q du score S sans dérive, par double bootstrap.

    Une pseudo-référence (taille n_ref) et une pseudo-fenêtre (taille n_cur) sont tirées
    indépendamment de la référence : on reproduit ainsi le bruit des **deux** échantillons,
    comme pour de vrais nouveaux patients (tirer la fenêtre seule sous-estimerait le seuil).
    """
    vals = ref[SHAP_COLS].to_numpy(dtype=float)
    key = (len(ref), n_cur, round(float(vals.sum()), 6), n_boot, q)
    if key not in _THRESHOLD_CACHE:
        rng = np.random.default_rng(seed)
        scores = []
        for _ in range(n_boot):
            idx_r = rng.integers(0, len(ref), len(ref))
            idx_c = rng.integers(0, len(ref), n_cur)
            res = [_psi_core(vals[idx_r, j], vals[idx_c, j], min_width=config.SHAP_PSI_MIN_WIDTH)
                   for j in range(vals.shape[1])]
            scores.append(shap_drift_score([v for v, _ in res], weights, [b for _, b in res], len(ref), n_cur))
        _THRESHOLD_CACHE[key] = float(np.quantile(scores, q))
    return _THRESHOLD_CACHE[key]


def weighted_score(table: pd.DataFrame, n_ref: int, n_cur: int) -> float:
    w = table["weight"].fillna(0).to_numpy()
    if np.sum(w) <= 0:
        w = np.ones(len(table))
    return shap_drift_score(table["psi"].to_numpy(), w, table["n_bins"].to_numpy(), n_ref, n_cur)


# --------------------------------------------------------------------------- #
# Rapport complet
# --------------------------------------------------------------------------- #
def compute_drift(ref: pd.DataFrame, cur: pd.DataFrame) -> dict:
    """``ref`` et ``cur`` contiennent les 13 variables, ``shap_*`` et ``proba``."""
    ref_imp = global_importance(ref[SHAP_COLS].to_numpy())
    total = sum(ref_imp.values())
    weights = {f: v / total for f, v in ref_imp.items()}
    cur_imp = global_importance(cur[SHAP_COLS].to_numpy())

    shap_tab = drift_table(ref, cur, SHAP_COLS, config.FEATURES, weights, min_width=config.SHAP_PSI_MIN_WIDTH)
    feat_tab = drift_table(ref, cur, config.FEATURES, config.FEATURES, {f: 1 / len(config.FEATURES) for f in config.FEATURES})
    pred_tab = drift_table(ref, cur, ["proba"])
    agreement = ranking_agreement(ref_imp, cur_imp)

    shap_score = weighted_score(shap_tab, len(ref), len(cur))
    top_ref = list(ref_imp)[: config.TOP_K]
    # Variable « influente » : porte au moins la moitié de l'importance moyenne (1 / 2p)
    material = shap_tab["weight"] >= MATERIAL_WEIGHT
    material_alert = shap_tab.loc[material & (shap_tab["status"] == "alerte"), "feature"].tolist()
    drifting = shap_tab.loc[shap_tab["status"] != "stable", "feature"].tolist()
    reasons = []
    status = "OK"
    if shap_score >= config.PSI_ALERT:
        status = "ALERT"
        reasons.append(f"score de dérive SHAP pondéré {shap_score:.2f} >= {config.PSI_ALERT}")
    if material_alert:
        status = "ALERT"
        reasons.append(f"contributions SHAP de variables influentes fortement modifiées : {material_alert}")
    calibrated = bootstrap_threshold(ref, len(cur), np.array([weights[f] for f in config.FEATURES]))
    if status == "OK" and (shap_score >= config.PSI_WARNING or shap_score > calibrated or drifting):
        status = "WARNING"
        if shap_score > calibrated:
            reasons.append(f"score SHAP {shap_score:.3f} au-delà du seuil calibré sans dérive (q99 = {calibrated:.3f})")
        if drifting:
            reasons.append(f"dérive significative d'une variable peu influente : {drifting}")
    top_cur = list(cur_imp)[: config.TOP_K]
    if set(top_ref) != set(top_cur) and len(cur) >= 30:
        # Nouvelle composition du top-3 : changement de raisonnement -> escalade
        status = "ALERT" if status != "OK" else "WARNING"
        reasons.append(f"la composition du top-3 global a changé : {top_ref} -> {top_cur}")
    elif top_ref != top_cur:
        # Simple permutation (importances proches, ex. cp 0,88 / thal 0,87) : information, sans escalade
        reasons.append(f"ordre du top-3 permuté (information) : {top_ref} -> {top_cur}")

    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_reference": len(ref),
        "n_current": len(cur),
        "status": status,
        "reasons": reasons,
        "shap_drift_score": shap_score,
        "shap_threshold_calibrated": calibrated,
        "feature_drift_score": weighted_score(feat_tab, len(ref), len(cur)),
        "max_shap_psi": float(shap_tab["psi"].max()),
        "max_feature_psi": float(feat_tab["psi"].max()),
        "prediction_psi": float(pred_tab["psi"].iloc[0]),
        "mean_proba_reference": float(ref["proba"].mean()),
        "mean_proba_current": float(cur["proba"].mean()),
        "ranking_agreement": agreement,
        "top3_reference": top_ref,
        "top3_current": list(cur_imp)[: config.TOP_K],
        "material_features": shap_tab.loc[material, "feature"].tolist(),
        "importance_reference": ref_imp,
        "importance_current": cur_imp,
        "psi_critical_alpha_0.01": psi_critical(len(ref), len(cur), config.PSI_BINS),
        "shap": shap_tab.to_dict(orient="records"),
        "features": feat_tab.to_dict(orient="records"),
    }
    if config.TARGET in cur.columns and cur[config.TARGET].notna().all() and cur[config.TARGET].nunique() == 2:
        from src.train import compute_metrics
        result["performance_current"] = compute_metrics(cur[config.TARGET].to_numpy(), cur["proba"].to_numpy())
        result["performance_reference"] = compute_metrics(ref[config.TARGET].to_numpy(), ref["proba"].to_numpy())
    return result


# --------------------------------------------------------------------------- #
# Chargement des fenêtres
# --------------------------------------------------------------------------- #
def load_reference() -> pd.DataFrame:
    if not config.SHAP_REFERENCE_PATH.exists():
        raise SystemExit("Référence SHAP absente : lancez `python -m src.train`.")
    return pd.read_csv(config.SHAP_REFERENCE_PATH)


_BUNDLE: dict = {}


def load_bundle():
    """Modèle + explainer versionnés (bundle MLflow), chargés une seule fois."""
    if not _BUNDLE:
        import mlflow.xgboost

        _BUNDLE["model"] = mlflow.xgboost.load_model(str(config.MODEL_DIR))
        _BUNDLE["explainer"] = load_explainer(str(config.EXPLAINER_DIR))
    return _BUNDLE["model"], _BUNDLE["explainer"]


def score_frame(X: pd.DataFrame) -> pd.DataFrame:
    """Calcule probas + SHAP avec le modèle et l'explainer **versionnés** (bundle MLflow)."""
    model, explainer = load_bundle()
    out = X.reset_index(drop=True).copy()
    out["proba"] = model.predict_proba(out[config.FEATURES])[:, 1]
    sv = shap_matrix(explainer, out)
    for j, f in enumerate(config.FEATURES):
        out[f"shap_{f}"] = sv[:, j]
    return out


def load_audit(path: Path, window: int | None = None) -> tuple[pd.DataFrame, dict]:
    """Charge le journal d'audit et vérifie l'intégrité de l'explainer en production."""
    if not path.exists():
        raise SystemExit(f"Journal d'audit introuvable : {path}")
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if window:
        records = records[-window:]
    rows = []
    for r in records:
        row = dict(r["features"])
        row["proba"] = r["probability"]
        row.update({f"shap_{f}": r["shap"][f] for f in config.FEATURES})
        rows.append(row)
    logged = pd.DataFrame(rows)
    # Intégrité : l'explainer versionné reproduit-il les SHAP journalisés ?
    rescored = score_frame(logged[config.FEATURES])
    diff = float(np.max(np.abs(rescored[SHAP_COLS].to_numpy() - logged[SHAP_COLS].to_numpy())))
    versions = sorted({(r["model_version"], r["explainer_version"]) for r in records})
    integrity = {"max_shap_replay_diff": diff, "replay_ok": diff < 1e-3, "versions_seen": versions}
    return logged, integrity


# --------------------------------------------------------------------------- #
# Sorties
# --------------------------------------------------------------------------- #
def plot_report(result: dict, path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    from src.viz import PALETTE, save, set_style

    set_style()
    shap_df = pd.DataFrame(result["shap"]).set_index("feature")
    feat_df = pd.DataFrame(result["features"]).set_index("feature")
    order = list(result["importance_reference"])
    labels = [config.FEATURE_META[f]["label"] for f in order]
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.barh(y + 0.2, feat_df.loc[order, "psi"], height=0.4, color=PALETTE["slate"], alpha=0.55, label="PSI variable brute")
    colors = [PALETTE["heart"] if s == "alerte" else PALETTE["amber"] if s == "surveillance" else PALETTE["teal"]
              for s in shap_df.loc[order, "status"]]
    ax.barh(y - 0.2, shap_df.loc[order, "psi"], height=0.4, color=colors, label="PSI contribution SHAP")
    ax.axvline(config.PSI_WARNING, color=PALETTE["amber"], ls="--", lw=1)
    ax.axvline(config.PSI_ALERT, color=PALETTE["heart"], ls="--", lw=1)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("PSI (pointillés : 0,10 surveillance / 0,25 alerte)")
    ax.set_title(f"{title} — statut : {result['status']}")
    ax.legend(loc="lower right")
    save(fig, path)


def to_markdown(result: dict, title: str) -> str:
    badge = {"OK": "🟢 OK", "WARNING": "🟠 SURVEILLANCE", "ALERT": "🔴 ALERTE"}[result["status"]]
    lines = [
        f"## Rapport de dérive SHAP — {title}", "",
        f"**Statut : {badge}**  ·  référence n={result['n_reference']}  ·  courant n={result['n_current']}", "",
        "| Indicateur | Valeur |", "|---|---|",
        f"| Score de dérive SHAP (Σ w·min(PSI*,1), PSI* corrigé du biais) | {result['shap_drift_score']:.3f} |",
        f"| Seuil de surveillance calibré (bootstrap q99, n={result['n_current']}) | {result['shap_threshold_calibrated']:.3f} |",
        f"| Score de dérive variables brutes (PSI* moyen) | {result['feature_drift_score']:.3f} |",
        f"| PSI des probabilités prédites | {result['prediction_psi']:.3f} |",
        f"| Proba. moyenne réf. → courante | {result['mean_proba_reference']:.3f} → {result['mean_proba_current']:.3f} |",
        f"| Kendall τ importance globale | {result['ranking_agreement']['kendall_tau']:.3f} |",
        f"| Top-3 réf. → courant | {', '.join(result['top3_reference'])} → {', '.join(result['top3_current'])} |",
    ]
    if "performance_current" in result:
        pc, pr = result["performance_current"], result["performance_reference"]
        lines.append(f"| AUC réf. → courante (labels) | {pr['roc_auc']:.3f} → {pc['roc_auc']:.3f} |")
        lines.append(f"| Sensibilité réf. → courante | {pr['sensitivity']:.3f} → {pc['sensitivity']:.3f} |")
    if "integrity" in result:
        lines.append(f"| Rejeu explainer (écart SHAP max) | {result['integrity']['max_shap_replay_diff']:.2e} |")
    lines += ["", "| Variable | PSI SHAP | p(PSI) | KS D | p(KS) | Statut |", "|---|---|---|---|---|---|"]
    for r in sorted(result["shap"], key=lambda r: -r["psi"]):
        lines.append(f"| {r['feature']} | {r['psi']:.3f} | {r['psi_pvalue']:.3g} | {r['ks_stat']:.3f} | "
                     f"{r['ks_pvalue']:.3g} | {r['status']} |")
    if result["reasons"]:
        lines += ["", "**Motifs :** " + " ; ".join(result["reasons"])]
    return "\n".join(lines) + "\n"


def evidently_report(ref: pd.DataFrame, cur: pd.DataFrame, path: Path) -> bool:
    """Rapport HTML Evidently (DataDriftPreset) sur les contributions SHAP + probabilité."""
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
    except ImportError:  # pragma: no cover
        print("Evidently non installé : rapport HTML ignoré.")
        return False
    cols = SHAP_COLS + ["proba"]
    report = Report([DataDriftPreset()])
    snapshot = report.run(reference_data=ref[cols].reset_index(drop=True), current_data=cur[cols].reset_index(drop=True))
    snapshot.save_html(str(path))
    return True


def run(current: pd.DataFrame, title: str, out_dir: Path, evidently: bool = True,
        integrity: dict | None = None, tag: str = "current") -> dict:
    ref = load_reference()
    result = compute_drift(ref, current)
    result["title"] = title
    if integrity is not None:
        result["integrity"] = integrity
        if not integrity["replay_ok"]:
            result["status"] = "ALERT"
            result["reasons"].append("l'explainer versionné ne reproduit pas les SHAP journalisés")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"drift_report_{tag}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=float),
                                                      encoding="utf-8")
    md = to_markdown(result, title)
    (out_dir / f"drift_report_{tag}.md").write_text(md, encoding="utf-8")
    plot_report(result, out_dir / f"drift_report_{tag}.png", title)
    if evidently:
        evidently_report(ref, current, out_dir / f"evidently_shap_drift_{tag}.html")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--audit-log", type=Path, default=None, help="journal JSONL de l'API")
    src.add_argument("--site", choices=[s for s in config.SITES if s != config.TRAIN_SITE])
    src.add_argument("--current-csv", type=Path)
    parser.add_argument("--window", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--no-evidently", action="store_true")
    parser.add_argument("--fail-on", choices=["never", "warning", "alert"], default="never")
    args = parser.parse_args(argv)

    integrity = None
    if args.site:
        from src.data import load_site

        df = load_site(args.site)
        current = score_frame(df[config.FEATURES])
        current[config.TARGET] = df[config.TARGET].to_numpy()
        title, tag = f"déploiement site {args.site}", args.site
    elif args.current_csv:
        df = pd.read_csv(args.current_csv)
        current = score_frame(df[config.FEATURES])
        if config.TARGET in df.columns:
            current[config.TARGET] = df[config.TARGET].to_numpy()
        title, tag = f"fichier {args.current_csv.name}", args.current_csv.stem
    else:
        path = args.audit_log or config.AUDIT_LOG_PATH
        current, integrity = load_audit(path, args.window)
        title, tag = "production (journal d'audit API)", "production"

    result = run(current, title, args.out_dir, evidently=not args.no_evidently, integrity=integrity, tag=tag)
    print(to_markdown(result, title))
    print(f"Rapports écrits dans {args.out_dir}")
    level = STATUS_ORDER[result["status"]]
    if args.fail_on == "alert" and level >= 2:
        return 2
    if args.fail_on == "warning" and level >= 1:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
