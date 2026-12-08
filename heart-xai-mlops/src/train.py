"""Entraînement XGBoost + explainer SHAP versionnés comme actifs MLflow.

Usage :
    python -m src.train            # entraîne, enregistre dans MLflow, exporte le bundle
    python -m src.train --no-figures

Étapes :
 1. chargement + validation des données Cleveland (empreinte SHA-256 tracée) ;
 2. validation croisée stratifiée 5 plis + évaluation sur un test tenu à l'écart ;
 3. construction du TreeExplainer, calcul des SHAP de référence (jeu de test) ;
 4. journalisation MLflow : paramètres, métriques, modèle (flavor xgboost),
    explainer (flavor shap), résumé global SHAP, figures, lignage ;
 5. enregistrement dans le Model Registry (modèle ET explainer, versions liées) ;
 6. contrôle de classement SHAP (gate) -> promotion alias ``champion`` si OK ;
 7. export d'un bundle de service au format MLflow dans ``artifacts/``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import shutil
import subprocess
import warnings
from datetime import datetime, timezone

import mlflow
import mlflow.shap
import mlflow.xgboost
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

from src import config, data
from src.explain import (
    additivity_error,
    build_explainer,
    clinical_direction,
    expected_value,
    file_digest,
    global_importance,
    model_margin,
    shap_matrix,
)

os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("train")


# --------------------------------------------------------------------------- #
# Métriques
# --------------------------------------------------------------------------- #
def compute_metrics(y: np.ndarray, p: np.ndarray, threshold: float = config.DECISION_THRESHOLD) -> dict:
    y = np.asarray(y)
    yhat = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan"),
        "accuracy": float(accuracy_score(y, yhat)),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "precision": float(precision_score(y, yhat, zero_division=0)),
        "f1": float(f1_score(y, yhat, zero_division=0)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
    }


def pip_requirements() -> list[str]:
    """Dépendances exactes de l'environnement d'inférence (reproductibilité du chargement)."""
    import cloudpickle

    return [f"xgboost=={xgboost.__version__}", f"shap=={shap.__version__}", f"scikit-learn=={sklearn.__version__}",
            f"pandas=={pd.__version__}", f"numpy=={np.__version__}", f"cloudpickle=={cloudpickle.__version__}"]


def explainer_code_paths() -> list[str]:
    """Paquet minimal ``src`` embarqué dans l'artefact explainer (rechargeable hors du dépôt)."""
    pkg = config.ARTIFACTS_DIR / ".explainer_code" / "src"
    shutil.rmtree(pkg.parent, ignore_errors=True)
    pkg.mkdir(parents=True)
    for name in ("__init__.py", "config.py", "explain.py"):
        shutil.copy2(config.ROOT / "src" / name, pkg / name)
    return [str(pkg)]


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=config.ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:  # noqa: BLE001
        return "unknown"


# --------------------------------------------------------------------------- #
# Figures (rapport + MLflow)
# --------------------------------------------------------------------------- #
def make_figures(model, explainer, X_test, y_test, p_test, sv_test) -> None:
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import roc_curve

    from src.viz import PALETTE, save, set_style

    set_style()
    out = config.FIGURES_DIR
    labels = {f: config.FEATURE_META[f]["label"] for f in config.FEATURES}

    # ROC + calibration
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fpr, tpr, _ = roc_curve(y_test, p_test)
    auc = roc_auc_score(y_test, p_test)
    axes[0].plot(fpr, tpr, color=PALETTE["heart"], lw=2.2, label=f"XGBoost (AUC = {auc:.3f})")
    axes[0].plot([0, 1], [0, 1], ls="--", color=PALETTE["slate"], lw=1, label="Hasard")
    axes[0].set(xlabel="1 − spécificité", ylabel="Sensibilité", title="Courbe ROC (test, n=76)")
    axes[0].legend(loc="lower right")
    frac_pos, mean_pred = calibration_curve(y_test, p_test, n_bins=6, strategy="quantile")
    axes[1].plot([0, 1], [0, 1], ls="--", color=PALETTE["slate"], lw=1, label="Calibration parfaite")
    axes[1].plot(mean_pred, frac_pos, "o-", color=PALETTE["sky"], lw=2, label="Modèle")
    axes[1].set(xlabel="Probabilité prédite", ylabel="Fréquence observée", title="Calibration (quantiles)")
    axes[1].legend(loc="upper left")
    save(fig, out / "roc_calibration.png")

    # Matrice de confusion
    yhat = (p_test >= config.DECISION_THRESHOLD).astype(int)
    cm = confusion_matrix(y_test, yhat, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=16, fontweight="bold",
                color="white" if v > cm.max() / 2 else PALETTE["ink"])
    ax.set_xticks([0, 1], ["Sain", "Malade"])
    ax.set_yticks([0, 1], ["Sain", "Malade"])
    ax.set(xlabel="Prédiction", ylabel="Réalité", title="Matrice de confusion (seuil 0,5)")
    save(fig, out / "confusion_matrix.png")

    # SHAP : beeswarm + importance globale
    expl = shap.Explanation(
        values=sv_test, base_values=np.full(len(X_test), expected_value(explainer)),
        data=X_test[config.FEATURES].to_numpy(), feature_names=[labels[f] for f in config.FEATURES],
    )
    plt.figure()
    shap.plots.beeswarm(expl, max_display=13, show=False, plot_size=(8.5, 5.5))
    plt.title("Résumé global SHAP (jeu de test)", color=PALETTE["ink"], fontweight="bold")
    plt.xlabel("Contribution SHAP (log-odds) — impact sur le risque prédit")
    for cax in plt.gcf().axes[1:]:  # barre de couleur : libellés en français
        cax.set_ylabel("Valeur de la variable")
        cax.set_yticks(cax.get_yticks(), ["Basse", "Haute"][: len(cax.get_yticks())])
    save(plt.gcf(), out / "shap_beeswarm.png")

    imp = global_importance(sv_test)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    names = [labels[f] for f in imp][::-1]
    vals = list(imp.values())[::-1]
    colors = [PALETTE["heart"] if i >= len(vals) - config.TOP_K else PALETTE["sky"] for i in range(len(vals))]
    ax.barh(names, vals, color=colors)
    for i, v in enumerate(vals):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8.5, color=PALETTE["ink"])
    ax.set(xlabel="moyenne(|SHAP|) en log-odds", title="Importance globale SHAP — top-3 en rouge")
    ax.grid(axis="y", visible=False)
    save(fig, out / "shap_global_importance.png")

    # Waterfall : patient à haut risque du jeu de test
    i_high = int(np.argmax(p_test))
    plt.figure()
    shap.plots.waterfall(expl[i_high], max_display=len(config.FEATURES), show=False)
    plt.title(f"Explication locale — patient test #{i_high} (p = {p_test[i_high]:.2f})",
              color=PALETTE["ink"], fontweight="bold")
    save(plt.gcf(), out / "shap_waterfall_high_risk.png")

    # Dépendances pour les 4 variables les plus importantes
    top4 = list(imp)[:4]
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.6))
    for ax, feat in zip(axes, top4):
        j = config.FEATURES.index(feat)
        jitter = np.random.default_rng(0).normal(0, 0.06, len(X_test)) if config.FEATURE_META[feat]["kind"] == "cat" else 0
        ax.scatter(X_test[feat] + jitter, sv_test[:, j], s=18, alpha=0.8,
                   c=np.where(y_test.to_numpy() == 1, PALETTE["heart"], PALETTE["teal"]))
        ax.axhline(0, color=PALETTE["slate"], lw=0.8)
        ax.set_title(labels[feat], fontsize=10.5)
        ax.set(xlabel=feat, ylabel="SHAP" if ax is axes[0] else "")
    fig.suptitle("Dépendance SHAP (rouge = malade, vert = sain)", fontweight="bold", color=PALETTE["ink"], y=1.04)
    save(fig, out / "shap_dependence_top4.png")


# --------------------------------------------------------------------------- #
# MLflow
# --------------------------------------------------------------------------- #
def setup_mlflow() -> MlflowClient:
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    client = MlflowClient()
    if client.get_experiment_by_name(config.EXPERIMENT_NAME) is None:
        client.create_experiment(config.EXPERIMENT_NAME, artifact_location=config.MLFLOW_ARTIFACT_ROOT)
    mlflow.set_experiment(config.EXPERIMENT_NAME)
    return client


def registered_version(client: MlflowClient, name: str, run_id: str) -> str:
    versions = client.search_model_versions(f"name='{name}' and run_id='{run_id}'")
    return str(max(int(v.version) for v in versions))


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-figures", action="store_true", help="ne pas générer les figures")
    args = parser.parse_args(argv)

    # 1. Données ------------------------------------------------------------
    df = data.load_site(config.TRAIN_SITE)
    issues = data.validate_schema(df)
    if issues:
        logger.warning("Anomalies de schéma : %s", issues)
    data_sha = data.file_sha256(data.raw_path(config.TRAIN_SITE))
    X_train, X_test, y_train, y_test = data.split(df)
    logger.info("Données : %d patients (train %d / test %d), prévalence %.1f %%",
                len(df), len(X_train), len(X_test), 100 * df[config.TARGET].mean())

    # 2. Modèle -------------------------------------------------------------
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)
    cv_auc = cross_val_score(XGBClassifier(**config.XGB_PARAMS), X_train, y_train, cv=cv, scoring="roc_auc")
    model = XGBClassifier(**config.XGB_PARAMS)
    model.fit(X_train, y_train)
    p_test = model.predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test, p_test)
    logger.info("CV AUC = %.3f ± %.3f | test AUC = %.3f | sensibilité = %.3f",
                cv_auc.mean(), cv_auc.std(), test_metrics["roc_auc"], test_metrics["sensitivity"])

    # Équité : performances par sexe (effectifs faibles -> indicatif)
    fairness = {}
    for code, name in config.FEATURE_META["sex"]["codes"].items():
        mask = (X_test["sex"] == code).to_numpy()
        m = compute_metrics(y_test[mask], p_test[mask])
        fairness[f"{name}_n"] = int(mask.sum())
        fairness[f"{name}_roc_auc"] = m["roc_auc"]
        fairness[f"{name}_sensitivity"] = m["sensitivity"]

    # 3. Explainer SHAP + référence ------------------------------------------
    explainer = build_explainer(model)
    sv_test = shap_matrix(explainer, X_test)
    base_value = expected_value(explainer)
    add_err = additivity_error(explainer, model, X_test, sv_test)
    importance = global_importance(sv_test)
    directions = clinical_direction(sv_test, X_test)
    logger.info("SHAP : base = %.4f | erreur d'additivité = %.2e | top-3 = %s",
                base_value, add_err, list(importance)[:3])

    config.REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    ref = X_test.reset_index(drop=True).copy()
    ref[config.TARGET] = y_test.to_numpy()
    ref["proba"] = p_test
    ref["margin"] = model_margin(model, X_test)
    for j, f in enumerate(config.FEATURES):
        ref[f"shap_{f}"] = sv_test[:, j]
    ref.to_csv(config.SHAP_REFERENCE_PATH, index=False)
    config.GLOBAL_IMPORTANCE_PATH.write_text(json.dumps({
        "base_value": base_value,
        "global_importance": importance,
        "ranking": list(importance),
        "clinical_direction": directions,
        "n_reference": len(ref),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    if not args.no_figures:
        make_figures(model, explainer, X_test, y_test, p_test, sv_test)

    # 4. Export du bundle de service (format MLflow, portable) ----------------
    signature = infer_signature(X_test, p_test)
    for d in (config.MODEL_DIR, config.EXPLAINER_DIR):
        shutil.rmtree(d, ignore_errors=True)
    mlflow.xgboost.save_model(model, str(config.MODEL_DIR), signature=signature, input_example=X_test.head(3),
                             pip_requirements=pip_requirements())
    mlflow.shap.save_explainer(explainer, str(config.EXPLAINER_DIR), serialize_model_using_mlflow=False,
                               pip_requirements=pip_requirements(), code_paths=explainer_code_paths())

    # 5. MLflow tracking + registry --------------------------------------------
    client = setup_mlflow()
    versions = {
        "python": platform.python_version(), "xgboost": xgboost.__version__, "shap": shap.__version__,
        "mlflow": mlflow.__version__, "scikit-learn": sklearn.__version__, "pandas": pd.__version__,
    }
    with mlflow.start_run(run_name=f"xgb-shap-{datetime.now():%Y%m%d-%H%M%S}") as run:
        run_id = run.info.run_id
        mlflow.log_params({**{f"xgb_{k}": v for k, v in config.XGB_PARAMS.items()},
                           "test_size": config.TEST_SIZE, "seed": config.SEED,
                           "decision_threshold": config.DECISION_THRESHOLD,
                           "n_train": len(X_train), "n_test": len(X_test),
                           "explainer_type": type(explainer).__name__,
                           "shap_output_space": "log-odds",
                           "shap_feature_perturbation": getattr(explainer, "feature_perturbation", "")})
        mlflow.log_metrics({"cv_roc_auc_mean": float(cv_auc.mean()), "cv_roc_auc_std": float(cv_auc.std())})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.log_metrics({f"fair_{k}": v for k, v in fairness.items() if not np.isnan(v)})
        mlflow.log_metrics({"shap_base_value": base_value, "shap_additivity_max_error": add_err})
        mlflow.log_metrics({f"shap_importance_{k}": v for k, v in importance.items()})
        mlflow.set_tags({
            "data.source": "UCI Heart Disease - Cleveland",
            "data.sha256": data_sha,
            "git.commit": git_commit(),
            "shap.top3": ",".join(list(importance)[:3]),
            **{f"lib.{k}": v for k, v in versions.items()},
        })
        mlflow.xgboost.log_model(model, name="model", signature=signature, input_example=X_test.head(3),
                                 registered_model_name=config.REGISTERED_MODEL_NAME, pip_requirements=pip_requirements())
        mlflow.shap.log_explainer(explainer, name="explainer", serialize_model_using_mlflow=False,
                                  registered_model_name=config.REGISTERED_EXPLAINER_NAME,
                                  pip_requirements=pip_requirements(), code_paths=explainer_code_paths())
        mlflow.log_dict(json.loads(config.GLOBAL_IMPORTANCE_PATH.read_text(encoding="utf-8")),
                        "shap_summary/global_importance.json")
        mlflow.log_artifact(str(config.SHAP_REFERENCE_PATH), "shap_summary")
        if config.FIGURES_DIR.exists():
            mlflow.log_artifacts(str(config.FIGURES_DIR), "figures")

    model_version = registered_version(client, config.REGISTERED_MODEL_NAME, run_id)
    explainer_version = registered_version(client, config.REGISTERED_EXPLAINER_NAME, run_id)
    # Lignage bidirectionnel modèle <-> explainer
    client.set_model_version_tag(config.REGISTERED_MODEL_NAME, model_version, "explainer_version", explainer_version)
    client.set_model_version_tag(config.REGISTERED_EXPLAINER_NAME, explainer_version, "model_version", model_version)
    for name, ver in ((config.REGISTERED_MODEL_NAME, model_version), (config.REGISTERED_EXPLAINER_NAME, explainer_version)):
        client.set_model_version_tag(name, ver, "data_sha256", data_sha)
        client.set_registered_model_alias(name, "candidate", ver)

    # 6. Contrôle de classement SHAP -> promotion -------------------------------
    from src.shap_gate import evaluate_gate, load_baseline

    baseline = load_baseline()
    if baseline:
        gate = evaluate_gate(importance, directions, baseline, add_err)
    else:
        gate = {"passed": True, "checks": {}, "note": "aucune baseline approuvée (premier entraînement)"}
    with mlflow.start_run(run_id=run_id):
        mlflow.set_tag("shap_gate", "passed" if gate["passed"] else "failed")
        mlflow.log_dict(gate, "shap_summary/shap_gate.json")
    if gate["passed"]:
        for name, ver in ((config.REGISTERED_MODEL_NAME, model_version),
                          (config.REGISTERED_EXPLAINER_NAME, explainer_version)):
            client.set_registered_model_alias(name, config.CHAMPION_ALIAS, ver)
    logger.info("Registry : %s v%s / %s v%s | gate SHAP : %s", config.REGISTERED_MODEL_NAME, model_version,
                config.REGISTERED_EXPLAINER_NAME, explainer_version, "OK" if gate["passed"] else "ÉCHEC")

    # 7. Métadonnées du bundle (traçabilité / audit) ---------------------------
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_id": run_id,
        "model": {"name": config.REGISTERED_MODEL_NAME, "version": model_version,
                  "sha256": file_digest(config.MODEL_DIR)},
        "explainer": {"name": config.REGISTERED_EXPLAINER_NAME, "version": explainer_version,
                      "type": type(explainer).__name__, "sha256": file_digest(config.EXPLAINER_DIR),
                      "base_value": base_value, "output_space": "log-odds"},
        "data": {"source": "UCI Heart Disease - Cleveland", "sha256": data_sha,
                 "n_train": len(X_train), "n_test": len(X_test)},
        "metrics": {"cv_roc_auc_mean": float(cv_auc.mean()), "cv_roc_auc_std": float(cv_auc.std()),
                    **{f"test_{k}": v for k, v in test_metrics.items()}},
        "fairness": fairness,
        "shap": {"top3": list(importance)[:3], "global_importance": importance,
                 "additivity_max_error": add_err, "clinical_direction": directions},
        "shap_gate": gate,
        "decision_threshold": config.DECISION_THRESHOLD,
        "features": config.FEATURES,
        "versions": versions,
        "git_commit": git_commit(),
    }
    config.METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Bundle exporté dans %s", config.ARTIFACTS_DIR)
    return metadata


if __name__ == "__main__":
    main()
