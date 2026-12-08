"""Étude : la dérive des explications SHAP anticipe-t-elle le « changement d'avis » du modèle ?

Question du projet : lorsque le modèle change d'avis en environnement
clinique, peut-on le détecter **à l'avance** grâce à la dérive des explications ?

Expérience A — dérive réelle multi-sites
    Le modèle entraîné à Cleveland est « déployé » sur les patients de Budapest,
    Zurich/Bâle et Long Beach (UCI). On mesure la dérive des SHAP, la dérive des
    variables brutes et la performance réelle.

Expérience B — chronologies simulées (12 mois, lots mensuels de 150 patients)
    4 scénarios, Monte-Carlo (10 découpages train/test x 5 répétitions) :
      S1 glissement de recrutement vers une population de type VA Long Beach ;
      S2 dérive de mesure sur les examens influents (nouvel équipement / protocole :
         sous-comptage des vaisseaux en fluoroscopie, défauts réversibles au
         thallium lus comme normaux) -> le modèle change d'avis ;
      S3 dérive d'une variable peu utilisée (tensiomètre décalibré, +20 mmHg) ;
      S4 dérive de concept (critère diagnostique plus strict, X inchangé).
    Les labels (coronarographie / suivi) n'arrivent qu'avec un délai de
    3 mois ; les signaux SHAP sont disponibles immédiatement.
    Seuils d'alarme calibrés sur 200 lots sans dérive (quantile 99 %), règle
    de persistance identique pour tous les signaux : 2 mois consécutifs.

Usage : python monitoring/explanation_drift_study.py [--quick]
Sorties : monitoring/reports/study/ (figures PNG, CSV, JSON, résumé Markdown)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from monitoring.drift_report import _psi_core, compute_drift, psi, score_frame, shap_drift_score  # noqa: E402
from src import config  # noqa: E402
from src.data import load_site  # noqa: E402
from src.explain import PersistentTreeExplainer, global_importance, ranking_agreement, shap_matrix  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

OUT = ROOT / "monitoring" / "reports" / "study"
MONTHS = 12
DRIFT_START = 4          # mois 1-3 : aucune dérive
BATCH = 150
LABEL_DELAY = 3          # mois avant de connaître le diagnostic de référence
N_NULL = 200
QUANTILE = 0.99
FLIP_LEVEL = 0.05        # « changement d'avis » matériel : >= 5 % de décisions inversées
SHAP_COLS = [f"shap_{f}" for f in config.FEATURES]
SCENARIOS = {
    "S1": "Glissement de recrutement (population VA)",
    "S2": "Dérive de mesure (imagerie : fluoroscopie + thallium)",
    "S3": "Dérive d'une variable peu utilisée (tensiomètre)",
    "S4": "Dérive de concept (critère diagnostique)",
}
SHORT = {"S1": "Recrutement", "S2": "Mesure", "S3": "Variable\npeu utilisée", "S4": "Concept"}


# --------------------------------------------------------------------------- #
# Outils
# --------------------------------------------------------------------------- #
def intensity(month: int) -> float:
    if month < DRIFT_START:
        return 0.0
    return (month - DRIFT_START + 1) / (MONTHS - DRIFT_START + 1)


def score(model, explainer, X: pd.DataFrame) -> pd.DataFrame:
    out = X[config.FEATURES].reset_index(drop=True).copy()
    out["proba"] = model.predict_proba(out[config.FEATURES])[:, 1]
    out[SHAP_COLS] = shap_matrix(explainer, out)
    return out


def monthly_signals(ref: pd.DataFrame, cur: pd.DataFrame, weights: np.ndarray, y: np.ndarray) -> dict:
    """Signaux sans label (SHAP, variables, prédictions) + performance (avec label)."""
    shap_res = [_psi_core(ref[c], cur[c], min_width=config.SHAP_PSI_MIN_WIDTH) for c in SHAP_COLS]
    shap_psi = np.array([v for v, _ in shap_res])
    shap_bins = np.array([b for _, b in shap_res])
    feat_psi = np.array([psi(ref[f], cur[f]) for f in config.FEATURES])
    imp_ref = global_importance(ref[SHAP_COLS].to_numpy())
    imp_cur = global_importance(cur[SHAP_COLS].to_numpy())
    pred = cur["proba"].to_numpy() >= config.DECISION_THRESHOLD
    out = {
        "shap_score": shap_drift_score(shap_psi, weights, shap_bins, len(ref), len(cur)),
        "feature_max_psi": float(np.nanmax(feat_psi)),
        "prediction_psi": psi(ref["proba"], cur["proba"]),
        "mean_proba": float(cur["proba"].mean()),
        "positive_rate": float(pred.mean()),
        "kendall_tau": ranking_agreement(imp_ref, imp_cur)["kendall_tau"],
        "top3_identical": ranking_agreement(imp_ref, imp_cur)["topk_identical"],
        "brier": float(brier_score_loss(y, cur["proba"])),
        "auc": float(roc_auc_score(y, cur["proba"])) if len(np.unique(y)) == 2 else np.nan,
        "accuracy": float(np.mean(pred == y)),
        "sensitivity": float(pred[y == 1].mean()) if (y == 1).any() else np.nan,
        "specificity": float((~pred[y == 0]).mean()) if (y == 0).any() else np.nan,
    }
    for f, v in zip(config.FEATURES, shap_psi):
        out[f"shap_psi_{f}"] = float(v)
    return out


def first_alarm(values: np.ndarray, threshold: float, upper: bool = True, persist: int = 2) -> float:
    """Mois (1..12) où l'alarme est levée : seuil dépassé ``persist`` mois consécutifs."""
    hit = values > threshold if upper else values < threshold
    run = 0
    for i, h in enumerate(hit):
        run = run + 1 if h else 0
        if run >= persist:
            return float(i + 1)
    return np.nan


# --------------------------------------------------------------------------- #
# Scénarios
# --------------------------------------------------------------------------- #
def make_batch(scenario: str, month: int, rng: np.random.Generator, pools: dict) -> dict:
    t = intensity(month)
    cle = pools["cleveland"]
    idx = rng.integers(0, len(cle), BATCH)
    X = cle[config.FEATURES].iloc[idx].reset_index(drop=True)
    y = cle[config.TARGET].to_numpy()[idx].copy()
    clean_X = X.copy()
    if scenario == "S1":
        va = pools["va"]
        from_va = rng.random(BATCH) < 0.8 * t
        if from_va.any():
            j = rng.integers(0, len(va), from_va.sum())
            X.loc[from_va, config.FEATURES] = va[config.FEATURES].iloc[j].to_numpy()
            y[from_va] = va[config.TARGET].to_numpy()[j]
        clean_X = None  # patients différents : pas de contrefactuel
    elif scenario == "S2":
        X = X.copy()
        under = (X["ca"].fillna(0) >= 1).to_numpy() & (rng.random(BATCH) < 0.9 * t)
        X.loc[under, "ca"] = X.loc[under, "ca"] - 1
        missed = (X["thal"] == 7).to_numpy() & (rng.random(BATCH) < 0.9 * t)
        X.loc[missed, "thal"] = 3
    elif scenario == "S3":
        X = X.copy()
        X["trestbps"] = (X["trestbps"] + 20 * t).clip(upper=220)
    elif scenario == "S4":
        num = cle["num"].to_numpy()[idx]
        relabel = (num == 1) & (rng.random(BATCH) < t)
        y[relabel] = 0
    return {"X": X, "y": y, "clean_X": clean_X}


def fit_split(seed: int, cleveland: pd.DataFrame):
    X, y = cleveland[config.FEATURES], cleveland[config.TARGET]
    X_tr, X_te, y_tr, _ = train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y, random_state=seed)
    model = XGBClassifier(**{**config.XGB_PARAMS, "random_state": seed}).fit(X_tr, y_tr)
    explainer = PersistentTreeExplainer(model, feature_names=config.FEATURES)
    test_pool = cleveland.loc[X_te.index].reset_index(drop=True)
    ref = score(model, explainer, test_pool)
    imp = global_importance(ref[SHAP_COLS].to_numpy())
    weights = np.array([imp[f] for f in config.FEATURES])
    return model, explainer, test_pool, ref, weights / weights.sum()


def run_split(seed: int, cleveland: pd.DataFrame, va: pd.DataFrame, n_reps: int) -> tuple[list[dict], dict]:
    model, explainer, test_pool, ref, weights = fit_split(seed, cleveland)
    pools = {"cleveland": test_pool, "va": va}
    rng = np.random.default_rng(1000 + seed)

    # Distribution nulle (aucune dérive) -> seuils calibrés pour CE modèle / CETTE référence
    # Double bootstrap : pseudo-référence ET pseudo-lot ré-échantillonnés indépendamment, pour
    # reproduire le bruit de deux échantillons distincts (seuils valables pour de vrais nouveaux patients).
    null = []
    for _ in range(N_NULL):
        b = make_batch("S0", 1, rng, pools)
        cur = score(model, explainer, b["X"])
        ref_star = ref.iloc[rng.integers(0, len(ref), len(ref))].reset_index(drop=True)
        sig = monthly_signals(ref_star, cur, weights, b["y"])
        sig["prod_status"] = compute_drift(ref, cur)["status"]
        null.append(sig)
    null = pd.DataFrame(null)
    thresholds = {
        "shap_score": float(null["shap_score"].quantile(QUANTILE)),
        "feature_max_psi": float(null["feature_max_psi"].quantile(QUANTILE)),
        "prediction_psi": float(null["prediction_psi"].quantile(QUANTILE)),
        "brier": float(null["brier"].quantile(QUANTILE)),
        "sensitivity": float(null["sensitivity"].quantile(1 - QUANTILE)),
        "specificity": float(null["specificity"].quantile(1 - QUANTILE)),
        "auc": float(null["auc"].quantile(1 - QUANTILE)),
        # Statut du monitoring de production sur des lots sans dérive (taux de fausses alertes par lot)
        "null_alert_rate": float((null["prod_status"] == "ALERT").mean()),
        "null_warning_rate": float((null["prod_status"] == "WARNING").mean()),
    }

    rows = []
    for scenario in SCENARIOS:
        for rep in range(n_reps):
            for month in range(1, MONTHS + 1):
                b = make_batch(scenario, month, rng, pools)
                cur = score(model, explainer, b["X"])
                sig = monthly_signals(ref, cur, weights, b["y"])
                sig["prod_status"] = compute_drift(ref, cur)["status"]
                sig["prod_alert"] = float(sig["prod_status"] == "ALERT")
                sig["prod_warn"] = float(sig["prod_status"] in ("WARNING", "ALERT"))
                if b["clean_X"] is not None:
                    clean_pred = model.predict_proba(b["clean_X"][config.FEATURES])[:, 1] >= config.DECISION_THRESHOLD
                    sig["flip_rate"] = float(np.mean(clean_pred != (cur["proba"].to_numpy() >= config.DECISION_THRESHOLD)))
                else:
                    sig["flip_rate"] = np.nan
                rows.append({"split": seed, "scenario": scenario, "rep": rep, "month": month,
                             "intensity": intensity(month), **sig})
    return rows, thresholds


def summarize(timelines: pd.DataFrame, thresholds: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (scenario, split, rep), g in timelines.groupby(["scenario", "split", "rep"]):
        g = g.sort_values("month")
        th = thresholds.loc[split]
        shap_m = first_alarm(g["shap_score"].to_numpy(), th["shap_score"])
        feat_m = first_alarm(g["feature_max_psi"].to_numpy(), th["feature_max_psi"])
        pred_m = first_alarm(g["prediction_psi"].to_numpy(), th["prediction_psi"])
        # Performance (labels) : Brier hors bande haute OU sensibilité / spécificité hors bande basse
        perf_m = np.nanmin([first_alarm(g["brier"].to_numpy(), th["brier"]),
                            first_alarm(g["sensitivity"].to_numpy(), th["sensitivity"], upper=False),
                            first_alarm(g["specificity"].to_numpy(), th["specificity"], upper=False), np.inf])
        perf_m = np.nan if np.isinf(perf_m) else float(perf_m)
        flip_m = first_alarm(g["flip_rate"].to_numpy(), FLIP_LEVEL) if g["flip_rate"].notna().any() else np.nan
        known = perf_m + LABEL_DELAY if not np.isnan(perf_m) else np.nan
        out.append({
            "scenario": scenario, "split": split, "rep": rep,
            "shap_alarm": shap_m, "feature_alarm": feat_m, "prediction_alarm": pred_m,
            # Palier « alerte forte » : seuil opérationnel PSI 0,25 (identique pour tous les signaux)
            "shap_strong": first_alarm(g["shap_score"].to_numpy(), config.PSI_ALERT),
            "prod_alert": first_alarm(g["prod_alert"].to_numpy(), 0.5),
            "prod_warn": first_alarm(g["prod_warn"].to_numpy(), 0.5),
            "feature_strong": first_alarm(g["feature_max_psi"].to_numpy(), config.PSI_ALERT),
            "prediction_strong": first_alarm(g["prediction_psi"].to_numpy(), config.PSI_ALERT),
            "flip_month": flip_m, "perf_degradation": perf_m, "perf_alarm_available": known,
            "lead_time": known - shap_m if not (np.isnan(known) or np.isnan(shap_m)) else np.nan,
            "false_shap_alarm": float(not np.isnan(shap_m) and shap_m < DRIFT_START),
            "false_prod_alert": float(g.loc[g["month"] < DRIFT_START, "prod_alert"].max() > 0),
            "false_prod_warn": float(not np.isnan(first_alarm(g["prod_warn"].to_numpy(), 0.5))
                                     and first_alarm(g["prod_warn"].to_numpy(), 0.5) < DRIFT_START),
            "false_feature_alarm": float(not np.isnan(feat_m) and feat_m < DRIFT_START),
            "false_prediction_alarm": float(not np.isnan(pred_m) and pred_m < DRIFT_START),
        })
    return pd.DataFrame(out)


def scenario_table(alarms: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s, g in alarms.groupby("scenario"):
        rows.append({
            "scénario": s,
            "description": SCENARIOS[s],
            "SHAP : détection (%)": 100 * g["shap_alarm"].notna().mean(),
            "SHAP : mois (méd.)": g["shap_alarm"].median(),
            "variables brutes : détection (%)": 100 * g["feature_alarm"].notna().mean(),
            "variables brutes : mois (méd.)": g["feature_alarm"].median(),
            "prédictions : détection (%)": 100 * g["prediction_alarm"].notna().mean(),
            "prédictions : mois (méd.)": g["prediction_alarm"].median(),
            "SURVEILLANCE+ monitoring : détection (%)": 100 * g["prod_warn"].notna().mean(),
            "SURVEILLANCE+ monitoring : mois (méd.)": g["prod_warn"].median(),
            "ALERTE monitoring : détection (%)": 100 * g["prod_alert"].notna().mean(),
            "ALERTE monitoring : mois (méd.)": g["prod_alert"].median(),
            "SHAP S ≥0,25 : détection (%)": 100 * g["shap_strong"].notna().mean(),
            "SHAP S ≥0,25 : mois (méd.)": g["shap_strong"].median(),
            "variables ≥0,25 : détection (%)": 100 * g["feature_strong"].notna().mean(),
            "variables ≥0,25 : mois (méd.)": g["feature_strong"].median(),
            "≥5 % décisions inversées : (%)": 100 * g["flip_month"].notna().mean(),
            "≥5 % décisions inversées : mois (méd.)": g["flip_month"].median(),
            "dégradation perf. : détection (%)": 100 * g["perf_degradation"].notna().mean(),
            "dégradation perf. : mois (méd.)": g["perf_degradation"].median(),
            "dégradation connue au mois (méd.)": g["perf_alarm_available"].median(),
            "avance SHAP (mois, méd.)": g["lead_time"].median(),
            "fausses alarmes SHAP avant dérive (%)": 100 * g["false_shap_alarm"].mean(),
            "fausses alarmes variables avant dérive (%)": 100 * g["false_feature_alarm"].mean(),
            "trajectoires avec ≥1 ALERTE monitoring avant dérive (%)": 100 * g["false_prod_alert"].mean(),
            "fausses SURVEILLANCES (2 mois) avant dérive (%)": 100 * g["false_prod_warn"].mean(),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Expérience A : sites réels
# --------------------------------------------------------------------------- #
def experiment_sites() -> pd.DataFrame:
    ref = pd.read_csv(config.SHAP_REFERENCE_PATH)
    rows = []
    importances = {"cleveland (réf.)": global_importance(ref[[f"shap_{f}" for f in config.FEATURES]].to_numpy())}
    signed = {"cleveland (réf.)": {f: float(ref[f"shap_{f}"].mean()) for f in config.FEATURES}}
    res = None
    for site in ["hungarian", "switzerland", "va"]:
        df = load_site(site)
        cur = score_frame(df[config.FEATURES])
        cur[config.TARGET] = df[config.TARGET].to_numpy()
        res = compute_drift(ref, cur)
        perf = res["performance_current"]
        importances[site] = res["importance_current"]
        signed[site] = {f: float(cur[f"shap_{f}"].mean()) for f in config.FEATURES}
        rows.append({
            "site": site, "n": len(df), "prévalence": df[config.TARGET].mean(),
            "ca manquant (%)": 100 * df["ca"].isna().mean(), "thal manquant (%)": 100 * df["thal"].isna().mean(),
            "AUC": perf["roc_auc"], "sensibilité": perf["sensitivity"], "spécificité": perf["specificity"],
            "Brier": perf["brier"], "taux de positifs prédits": float((cur["proba"] >= 0.5).mean()),
            "score dérive SHAP": res["shap_drift_score"], "PSI moyen variables": res["feature_drift_score"],
            "PSI prédictions": res["prediction_psi"], "Kendall τ": res["ranking_agreement"]["kendall_tau"],
            "top-3": ", ".join(res["top3_current"]), "statut": res["status"],
        })
    perf_ref = res["performance_reference"]
    rows.insert(0, {
        "site": "cleveland (test)", "n": len(ref), "prévalence": ref[config.TARGET].mean(),
        "ca manquant (%)": 100 * ref["ca"].isna().mean(), "thal manquant (%)": 100 * ref["thal"].isna().mean(),
        "AUC": perf_ref["roc_auc"], "sensibilité": perf_ref["sensitivity"], "spécificité": perf_ref["specificity"],
        "Brier": perf_ref["brier"], "taux de positifs prédits": float((ref["proba"] >= 0.5).mean()),
        "score dérive SHAP": 0.0, "PSI moyen variables": 0.0, "PSI prédictions": 0.0,
        "Kendall τ": 1.0, "top-3": ", ".join(res["top3_reference"]), "statut": "référence",
    })
    pd.DataFrame(importances).to_csv(OUT / "sites_importance.csv")
    pd.DataFrame(signed).to_csv(OUT / "sites_mean_shap.csv")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_all(timelines: pd.DataFrame, thresholds: pd.DataFrame, alarms: pd.DataFrame, sites: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    from src.viz import PALETTE, save, set_style

    set_style()
    th = thresholds.median()
    months = np.arange(1, MONTHS + 1)

    def band(ax, g, col, color, label, ls="-"):
        q = g.groupby("month")[col].quantile([0.25, 0.5, 0.75]).unstack()
        ax.fill_between(q.index, q[0.25], q[0.75], color=color, alpha=0.16, lw=0)
        ax.plot(q.index, q[0.5], color=color, lw=2.2, label=label, marker="o", ms=3, ls=ls)

    fig, axes = plt.subplots(2, 4, figsize=(18, 7.6), sharex=True)
    for k, (s, title) in enumerate(SCENARIOS.items()):
        g = timelines[timelines.scenario == s]
        a = alarms[alarms.scenario == s]
        ax = axes[0, k]
        band(ax, g, "shap_score", PALETTE["heart"], "Dérive SHAP (score pondéré)")
        band(ax, g, "feature_max_psi", PALETTE["slate"], "Dérive variables brutes (PSI max)")
        band(ax, g, "prediction_psi", PALETTE["amber"], "Dérive des prédictions (PSI)", ls="--")
        ax.axhline(th["shap_score"], color=PALETTE["heart"], ls=":", lw=1.3)
        ax.axvspan(0.5, DRIFT_START - 0.5, color=PALETTE["mist"], zorder=0)
        ax.set_title(f"{s} — {title.split(' (')[0]}\n({title.split(' (')[1]}" if " (" in title else f"{s} — {title}",
                     fontsize=10.5)
        ax.set_yscale("symlog", linthresh=0.2)
        ax.set_ylim(0, 12)
        if k == 0:
            ax.set_ylabel("Signaux sans label (échelle symlog)")
            ax.legend(loc="upper left", fontsize=7.8)
        ax2 = axes[1, k]
        band(ax2, g, "sensitivity", PALETTE["sky"], "Sensibilité (labels)")
        band(ax2, g, "specificity", PALETTE["teal"], "Spécificité (labels)", ls="--")
        ax2.axhline(th["sensitivity"], color=PALETTE["sky"], ls=":", lw=1.2)
        ax2.axhline(th["specificity"], color=PALETTE["teal"], ls=":", lw=1.2)
        ax2.set_ylim(0.3, 1.02)
        ax2.axvspan(0.5, DRIFT_START - 0.5, color=PALETTE["mist"], zorder=0)
        if g["flip_rate"].notna().any():
            axr = ax2.twinx()
            q = g.groupby("month")["flip_rate"].median()
            axr.bar(q.index, 100 * q, color=PALETTE["amber"], alpha=0.35, width=0.6)
            axr.set_ylabel("Décisions inversées (%) — barres", color="#B4621A")
            axr.set_ylim(0, max(30, 110 * q.max()))
            axr.grid(False)
            axr.spines["right"].set_visible(True)
        marks = (("shap_alarm", PALETTE["heart"], "alarme SHAP"),
                 ("perf_alarm_available", PALETTE["sky"], "dégradation connue (labels +3 mois)"))
        for col, color, lab in marks:
            m = a[col].median()
            if not np.isnan(m) and m <= MONTHS:
                for axx in (ax, ax2):
                    axx.axvline(m, color=color, lw=1.6, ls="--")
                ax2.text(m - 0.15, 0.04, lab, color=color, fontsize=7.8, rotation=90, va="bottom", ha="right",
                         transform=ax2.get_xaxis_transform())
            elif not np.isnan(m):
                ax2.text(0.97, 0.97, f"{lab} : mois {m:.0f}", color=color, fontsize=7.8, ha="right", va="top",
                         transform=ax2.transAxes)
        ax2.set_xlabel("Mois de déploiement")
        if k == 0:
            ax2.set_ylabel("Performance clinique (avec labels)")
            ax2.legend(loc="lower left", fontsize=7.8, bbox_to_anchor=(0, 0.12))
        ax2.set_xticks(months)
        ax2.set_xlim(0.5, MONTHS + 0.5)
    fig.suptitle("Chronologies simulées — médiane et intervalle interquartile (50 trajectoires / scénario). "
                 "Zone grise : mois sans dérive · pointillés horizontaux : seuils q99 calibrés sans dérive",
                 fontsize=11, color=PALETTE["ink"], y=1.0)
    fig.tight_layout()
    save(fig, OUT / "study_timelines.png")

    # Heatmap PSI SHAP par variable (S1, S2)
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.8), gridspec_kw={"wspace": 0.75})
    for ax, s in zip(axes, ["S1", "S2"]):
        g = timelines[timelines.scenario == s]
        mat = g.groupby("month")[[f"shap_psi_{f}" for f in config.FEATURES]].median().T
        im = ax.imshow(np.minimum(mat.to_numpy(), 2.0), aspect="auto", cmap="Reds", vmin=0, vmax=2.0)
        ax.set_yticks(range(len(config.FEATURES)), [config.FEATURE_META[f]["label"] for f in config.FEATURES], fontsize=8)
        ax.set_xticks(range(MONTHS), months)
        ax.set_xlabel("Mois")
        ax.grid(False)
        ax.set_title(f"{s} — PSI des contributions SHAP par variable (médiane, plafonné à 2)", fontsize=10.5)
        fig.colorbar(im, ax=ax, fraction=0.03)
    save(fig, OUT / "study_heatmap_shap_psi.png")

    # Sites réels
    order = list(pd.read_csv(OUT / "sites_importance.csv", index_col=0)["cleveland (réf.)"].sort_values(ascending=False).index)
    imp = pd.read_csv(OUT / "sites_mean_shap.csv", index_col=0).loc[order]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.55, 1]})
    x = np.arange(len(imp))
    cols = list(imp.columns)
    colors = [PALETTE["teal"], PALETTE["sky"], PALETTE["amber"], PALETTE["heart"]]
    w = 0.8 / len(cols)
    for i, c in enumerate(cols):
        axes[0].bar(x + i * w - 0.4 + w / 2, imp[c], width=w, color=colors[i % 4], label=c)
    axes[0].set_xticks(x, [config.FEATURE_META[f]["label"] for f in imp.index], rotation=40, ha="right", fontsize=8)
    axes[0].axhline(0, color=PALETTE["ink"], lw=0.8)
    axes[0].set_ylabel("Contribution SHAP moyenne (log-odds)")
    axes[0].set_title("Contribution SHAP moyenne signée par site (> 0 : vers « malade »)")
    axes[0].legend(fontsize=8)
    axes[1].scatter(sites["score dérive SHAP"], sites["spécificité"], s=230,
                    color=[PALETTE["teal"]] + [PALETTE["heart"]] * (len(sites) - 1), zorder=3)
    for _, r in sites.iterrows():
        axes[1].annotate(f"{r['site']}\nAUC {r['AUC']:.2f}", (r["score dérive SHAP"], r["spécificité"]),
                         textcoords="offset points", xytext=(12, -4), fontsize=8.5)
    axes[1].set_xlim(-0.05, 1.15)
    axes[1].set_ylim(-0.08, 1.0)
    axes[1].set_xlabel("Score de dérive SHAP (sans label)")
    axes[1].set_ylabel("Spécificité observée (avec labels)")
    axes[1].set_title("Dérive SHAP vs spécificité réelle")
    save(fig, OUT / "sites_shap_drift.png")

    # Délais de détection : quand chaque signal alerte-t-il ?
    signals = [
        ("shap_alarm", "Dérive SHAP (seuil q99)", PALETTE["heart"], "o"),
        ("prod_warn", "Monitoring : SURVEILLANCE ou plus", PALETTE["heart"], "s"),
        ("prod_alert", "Monitoring : ALERTE", PALETTE["heart"], "D"),
        ("feature_alarm", "Variables brutes (q99)", PALETTE["slate"], "o"),
        ("feature_strong", "Variables brutes ≥ 0,25", PALETTE["slate"], "D"),
        ("prediction_alarm", "Prédictions (q99)", "#B4621A", "o"),
        ("flip_month", "≥ 5 % de décisions inversées", PALETTE["amber"], "s"),
        ("perf_alarm_available", "Dégradation connue (labels +3 mois)", PALETTE["sky"], "s"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6), sharey=True)
    for ax, s in zip(axes, SCENARIOS):
        a = alarms[alarms.scenario == s]
        for i, (col, _lab, color, mk) in enumerate(signals):
            yv = len(signals) - 1 - i
            v = a[col].dropna()
            rate = 100 * a[col].notna().mean()
            if col == "flip_month" and a["flip_month"].isna().all() and s in ("S1", "S4"):
                ax.text(1.2, yv, "non mesurable (patients différents)" if s == "S1" else "sans objet (X inchangé)",
                        va="center", fontsize=8, color=PALETTE["slate"], style="italic")
                continue
            if rate < 50:
                ax.text(1.2, yv, f"non détecté ({rate:.0f} %)", va="center", fontsize=8, color=PALETTE["slate"])
                continue
            q1, med, q3 = v.quantile([0.25, 0.5, 0.75])
            ax.plot([q1, q3], [yv, yv], color=color, lw=3, alpha=0.35, solid_capstyle="round")
            ax.plot(med, yv, marker=mk, ms=9, color=color, mec="white", mew=1.2)
            ax.text(med + 0.35, yv + 0.22, f"m{med:.0f} · {rate:.0f} %", fontsize=7.8, color=PALETTE["ink"])
        ax.axvspan(0.5, DRIFT_START - 0.5, color=PALETTE["mist"], zorder=0)
        ax.axvline(MONTHS + 0.5, color=PALETTE["slate"], lw=0.8, ls=":")
        ax.set_xlim(0.5, MONTHS + LABEL_DELAY + 1)
        ax.set_xticks(range(1, MONTHS + LABEL_DELAY + 1, 2))
        name, _, detail = SCENARIOS[s].partition(" (")
        ax.set_title(f"{s} — {name}\n({detail}", fontsize=10)
        ax.set_xlabel("Mois de déploiement (médiane, barre = IQR)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(signals)), [lab for _, lab, _, _ in signals][::-1], fontsize=8.5)
    fig.suptitle("Quand chaque signal donne-t-il l'alerte ? (étiquettes : mois médian · % de trajectoires détectées ; "
                 "zone grise = avant la dérive)", fontsize=11, color=PALETTE["ink"], y=1.02)
    fig.tight_layout()
    save(fig, OUT / "study_detection_delays.png")


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="2 découpages x 2 répétitions (test rapide)")
    parser.add_argument("--splits", type=int, default=10)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--replot", action="store_true", help="recalculer résumés et figures depuis les CSV existants")
    args = parser.parse_args(argv)
    n_splits, n_reps = (2, 2) if args.quick else (args.splits, args.reps)

    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.replot:
        sites = experiment_sites()
        sites.to_csv(OUT / "sites_results.csv", index=False)
        timelines = pd.read_csv(OUT / "study_timelines.csv")
        thresholds = pd.read_csv(OUT / "study_thresholds.csv", index_col=0)
        n_splits, n_reps = timelines["split"].nunique(), timelines["rep"].nunique()
    else:
        cleveland = load_site("cleveland", keep_num=True)
        va = load_site("va")

        print("Expérience A — sites réels")
        sites = experiment_sites()
        sites.to_csv(OUT / "sites_results.csv", index=False)
        print(sites.round(3).to_string(index=False))

        print(f"\nExpérience B — {n_splits} découpages x {n_reps} répétitions x {len(SCENARIOS)} scénarios x {MONTHS} mois")
        all_rows, all_th = [], {}
        for seed in range(n_splits):
            rows, th = run_split(seed, cleveland, va, n_reps)
            all_rows += rows
            all_th[seed] = th
            print(f"  découpage {seed + 1}/{n_splits} terminé ({time.time() - t0:.0f} s)")
        timelines = pd.DataFrame(all_rows)
        thresholds = pd.DataFrame(all_th).T
    alarms = summarize(timelines, thresholds)
    table = scenario_table(alarms)

    timelines.to_csv(OUT / "study_timelines.csv", index=False)
    thresholds.to_csv(OUT / "study_thresholds.csv")
    alarms.to_csv(OUT / "study_alarms.csv", index=False)
    table.to_csv(OUT / "study_summary.csv", index=False)
    plot_all(timelines, thresholds, alarms, sites)

    cols = ["shap_score", "feature_max_psi", "prediction_psi", "brier", "auc", "sensitivity", "specificity",
            "positive_rate", "flip_rate", "kendall_tau", "top3_identical"]
    monthly = timelines.groupby(["scenario", "month"])[cols].median()
    monthly.to_csv(OUT / "study_monthly_median.csv")
    summary = {
        "config": {"months": MONTHS, "drift_start": DRIFT_START, "batch": BATCH, "label_delay": LABEL_DELAY,
                   "n_splits": n_splits, "n_reps": n_reps, "null_batches": N_NULL, "quantile": QUANTILE,
                   "flip_level": FLIP_LEVEL},
        "thresholds_median": thresholds.median().to_dict(),
        "scenarios": table.to_dict(orient="records"),
        "sites": sites.to_dict(orient="records"),
        "runtime_s": round(time.time() - t0, 1),
    }
    (OUT / "study_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float),
                                            encoding="utf-8")
    md = ["# Résultats de l'étude de dérive des explications", "",
          "## Expérience A — sites réels", "", sites.round(3).to_markdown(index=False), "",
          "## Expérience B — chronologies simulées", "", table.round(2).to_markdown(index=False), "",
          f"Seuils médians (q99 sans dérive) : {json.dumps({k: round(v, 3) for k, v in thresholds.median().items()})}"]
    (OUT / "study_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n" + table.round(2).T.to_string())
    print(f"\nTerminé en {time.time() - t0:.0f} s -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
