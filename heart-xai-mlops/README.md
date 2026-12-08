# Pipeline MLOps explicable pour la prédiction du risque cardiaque

[![CI](https://github.com/majdSAIDI15/heart-xai-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/majdSAIDI15/heart-xai-mlops/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-3.0.5-orange)
![SHAP](https://img.shields.io/badge/SHAP-TreeExplainer-red)
![MLflow](https://img.shields.io/badge/MLflow-3.18-0194E2)
![Tests](https://img.shields.io/badge/tests-45%20passed-brightgreen)

> Mini-projet — Module **MLOps et Cloud Computing**, filière INDIA, ENSAM Rabat (A.U. 2026/2027) · Pr. El Qadi
>
> Réalisé par **Majd SAIDI** et **Malak DRISSI**
>
> 📄 **Livrables** : [rapport PDF](../LIVRABLES/1_Rapport_MLOps_XAI_Risque_Cardiaque.pdf) ·
> [présentation PDF](../LIVRABLES/2_Presentation_MLOps_XAI_Risque_Cardiaque.pdf) ·
> [présentation PPTX](../LIVRABLES/2_Presentation_MLOps_XAI_Risque_Cardiaque.pptx) · [énoncé](../Mini-projet%20Pipeline%20MLOps%20explicable%20pour%20la%20pr%C3%A9diction%20du%20risque%20cardiaque.pdf)

Classifieur **XGBoost** du risque de maladie coronarienne (UCI Heart Disease, Cleveland) où **chaque prédiction
est accompagnée de ses 3 principaux facteurs SHAP**, et où **l'explainer SHAP est lui-même un actif MLOps** :
versionné dans MLflow, lié à son modèle, testé en CI, surveillé en production.

**Question étudiée :** *lorsque le modèle « change d'avis » en environnement clinique, peut-on le détecter
à l'avance grâce à la dérive de ses explications ?*

**Réponse courte — un « oui » conditionnel** (3 hôpitaux réels + étude Monte-Carlo, 4 scénarios × 50 trajectoires de 12 mois) :

| Type de dérive | Monitoring SHAP (sans label) | Autres signaux sans label | Dégradation connue (labels +3 mois) | Verdict |
|---|---|---|---|---|
| 3 hôpitaux réels (Budapest, Zurich/Bâle, Long Beach) | **ALERTE** sur les 3 (S = 0,72–0,81) | — | spécificité 0,85 → 0,00–0,24 | ✅ alerte immédiate, cause identifiée (`ca`/`thal` manquants) |
| Recrutement (population VA) | surveillance **m8**, alerte m9 (100 %) | variables brutes m6 · prédictions m11 | m11 | ✅ ~2 mois d'avance |
| Mesure sur examens influents (imagerie) | surveillance **m11** (92 %) | variables brutes 54 % · prédictions 2 % | m13 | ✅ détecte ce que les autres ratent, mais après les premières inversions (m9) |
| Variable peu utilisée (tensiomètre) | score S sous le seuil (100 %) ; statut « surveillance » 72 %, alerte 20 % | variables brutes en alerte forte dès m5 (100 %) | aucune dégradation | ✅ sévérité proportionnelle à l'impact |
| Dérive de concept (critère diagnostique) | **aucune alarme** (0 %) | 0 % | m13 | ❌ angle mort : garder un suivi avec labels |

0 % d'alarmes avant le début des dérives pour tous les signaux (seuils q99 calibrés par double bootstrap, persistance
2 mois). Avec des seuils plus agressifs, l'avance atteint 5 mois mais la dérive sans impact (tensiomètre) est aussi signalée.

---

## Démarrage en 3 commandes

```bash
pip install -r requirements.txt          # Python 3.10 (idéalement dans un venv)
python -m src.train                      # entraîne, journalise dans MLflow, exporte le bundle
uvicorn src.app:app --reload             # API + interface : http://127.0.0.1:8000  (docs : /docs)
```

Alternative conteneurisée : `docker compose up --build` (API sur `:8000`, interface MLflow sur `:5000`).

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"age":67,"sex":1,"cp":4,"trestbps":160,"chol":286,"fbs":0,"restecg":2,"thalach":108,"exang":1,"oldpeak":1.5,"slope":2,"ca":3,"thal":3}'
```

```json
{
  "probability": 0.9541, "prediction": 1, "risk_level": "élevé",
  "top_factors": [
    {"rank": 1, "feature": "ca",   "label": "Vaisseaux colorés (fluoroscopie)", "value_display": "3",              "shap_value": 1.3697,  "direction": "augmente le risque"},
    {"rank": 2, "feature": "cp",   "label": "Type de douleur thoracique",       "value_display": "asymptomatique", "shap_value": 0.8107,  "direction": "augmente le risque"},
    {"rank": 3, "feature": "thal", "label": "Scintigraphie au thallium",        "value_display": "normale",        "shap_value": -0.7907, "direction": "diminue le risque"}
  ],
  "base_value": -0.1497, "explanation_space": "log-odds",
  "model_version": "1", "explainer_version": "1", "request_id": "…", "disclaimer": "Outil d'aide à la décision…"
}
```

![Interface clinique](docs/assets/ui_demo.png)

---

## Architecture du pipeline MLOps

```mermaid
flowchart LR
    D[(UCI Cleveland<br/>SHA-256 tracé)] --> T[train.py<br/>XGBoost + CV 5 plis]
    T --> E[PersistentTreeExplainer<br/>SHAP TreeExplainer]
    T --> R[(MLflow<br/>runs + Model Registry)]
    E --> R
    R -->|modèle vN ⇄ explainer vN<br/>tags de lignage, alias champion| B[Bundle MLflow<br/>artifacts/]
    T --> G{Gate SHAP<br/>classement + plausibilité}
    G -->|OK| R
    B --> A[FastAPI /predict<br/>proba + top-3 SHAP<br/>auto-contrôle au démarrage]
    A --> L[(Journal d'audit JSONL<br/>pseudonymisé HMAC)]
    L --> M[drift_report.py<br/>PSI + KS + Evidently<br/>rejeu de l'explainer]
    M -->|ALERTE| H[Revue clinique /<br/>ré-entraînement]
    CI[GitHub Actions<br/>ci.yml + monitoring.yml] -.-> T & G & A & M
```

| Étape | Fichier | Rôle |
|---|---|---|
| Données | [`src/data.py`](src/data.py) | chargement UCI, règles qualité (`chol = 0` → manquant), découpage stratifié, empreinte SHA-256 |
| Entraînement | [`src/train.py`](src/train.py) | XGBoost (CV 5 plis + test), métriques cliniques, équité par sexe, figures, MLflow, registry, export |
| Explicabilité | [`src/explain.py`](src/explain.py) | `PersistentTreeExplainer`, top-k, additivité, accord de classement, plausibilité clinique |
| Gate CI | [`src/shap_gate.py`](src/shap_gate.py) | bloque une version si le top-3, le τ de Kendall, la plausibilité ou l'additivité régressent |
| Service | [`src/app.py`](src/app.py) | `/predict`, `/predict/batch`, `/health`, `/model-info`, `/explain/global`, `/audit/{id}` + UI |
| Monitoring | [`monitoring/drift_report.py`](monitoring/drift_report.py) | PSI (seuils χ² ajustés à n) + KS sur les SHAP, score pondéré, Evidently, rejeu de l'explainer |
| Étude | [`monitoring/explanation_drift_study.py`](monitoring/explanation_drift_study.py) | expériences A (sites réels) et B (chronologies Monte-Carlo) |
| CI/CD | [`.github/workflows/`](.github/workflows) | `ci.yml` (lint, train, cohérence SHAP, gate, tests, Docker) · `monitoring.yml` (hebdomadaire) |

## L'explainer comme actif MLOps

* **Versionné** : enregistré avec le flavor officiel `mlflow.shap.log_explainer` dans le *même run* que le modèle,
  inscrit au Model Registry (`heart-risk-shap-explainer`), lignage bidirectionnel par tags
  (`model_version` ⇄ `explainer_version`, `data_sha256`), alias `candidate` puis `champion` après le gate.
* **Auto-suffisant** : le code de l'explainer est embarqué dans l'artefact (`code_paths`) ; il se recharge dans un
  processus vierge hors du dépôt (testé).
* **Sans donnée patient** : mode `tree_path_dependent`, aucun jeu de fond n'est sérialisé (testé).
* **Contrôlé** : [`tests/test_shap_consistency.py`](tests/test_shap_consistency.py) vérifie que l'explainer rechargé
  reproduit les SHAP d'entraînement (|Δ| < 1e-5), la valeur de base, le classement global, le top-3 de chaque patient,
  l'additivité avec le modèle servi et l'intégrité SHA-256 des artefacts. **Ce test a détecté deux défauts réels de
  shap 0.49** (sérialisation asymétrique du `TreeExplainer` ; valeur de base −0,168 au lieu de −0,150 avant le
  premier calcul) corrigés dans `PersistentTreeExplainer`.
* **Surveillé** : en production, le monitoring *rejoue* l'explainer versionné sur les entrées journalisées et
  vérifie qu'il retrouve les SHAP servis (détection d'un explainer substitué ou désynchronisé).

## Résultats du modèle

| Métrique (test tenu à l'écart, n = 76) | Valeur |
|---|---|
| AUC ROC (CV 5 plis sur l'entraînement) | **0,929** (0,891 ± 0,038) |
| Sensibilité / spécificité (seuil 0,5) | 0,829 / 0,854 |
| Exactitude · F1 · Brier | 0,842 · 0,829 · 0,113 |
| Top-3 SHAP global | vaisseaux colorés (`ca`), douleur thoracique (`cp`), thallium (`thal`) |
| Plausibilité clinique (ρ valeur↔SHAP) | `ca` +0,87 · `exang` +0,82 · `thalach` −0,82 · `oldpeak` +0,67 · `age` +0,57 |

<p float="left">
  <img src="docs/assets/shap_beeswarm.png" width="49%"/>
  <img src="docs/assets/sites_shap_drift.png" width="49%"/>
</p>

![Chronologies](docs/assets/study_timelines.png)

## Monitoring de dérive

```bash
python monitoring/simulate_traffic.py --site hungarian --n 150   # alimente le journal d'audit via l'API
python monitoring/drift_report.py --window 150 --fail-on alert   # PSI/KS des SHAP + Evidently -> monitoring/reports/
python monitoring/drift_report.py --site va                      # déploiement simulé sur un autre hôpital
python monitoring/explanation_drift_study.py                     # étude complète (~11 min) ; --quick pour un essai
```

* **PSI personnalisé** sur les valeurs SHAP : classes = déciles de référence avec une résolution minimale de
  0,05 log-odds, valeur manquante = classe dédiée, **correction du biais d'échantillonnage**
  (PSI* = PSI − (B−1)(1/n+1/m), l'espérance sous H0) et **p-valeur χ²** avec correction de Bonferroni.
* **KS** à deux échantillons pour chaque contribution ; une variable n'est en dérive que si PSI **et** KS concordent.
* **Score agrégé** S = Σ wⱼ·min(PSI*ⱼ, 1), wⱼ = part d'importance de référence : une dérive sur une variable peu
  utilisée pèse peu. ALERTE si S ≥ 0,25 ou si une variable influente dérive fortement ; SURVEILLANCE si S ≥ 0,10.
* **Calibration vérifiée** : 0 alerte sur 50 fenêtres de patients nouveaux sans dérive ; ALERTE sur les 3 hôpitaux réels.
* **Evidently** (`DataDriftPreset`) sur les contributions SHAP et la probabilité → rapport HTML.

## Considérations de conformité médicale

* **Confidentialité** — données UCI sans identifiant direct ; API sans stockage d'identité : la référence dossier
  est remplacée par un HMAC-SHA256 salé (sel hors code, `AUDIT_SALT`) ; explainer sans donnée patient ;
  minimisation (aucune IP, aucun nom). Cadres : loi marocaine **09-08** (CNDP — données de santé = données sensibles),
  **RGPD** art. 9, 25 et 35 (AIPD).
* **Réglementation** — un tel logiciel d'aide au diagnostic serait un **dispositif médical logiciel** (loi 84-12 au
  Maroc ; règlement UE 2017/745, règle 11 → classe IIa au moins) et un **système d'IA à haut risque** (AI Act,
  règlement UE 2024/1689 : gestion des risques, gouvernance des données, journalisation, transparence, contrôle
  humain). Normes : ISO 14971, IEC 62304, ISO 13485. L'outil affiche qu'il **n'est pas certifié**.
* **Traçabilité d'audit** — chaque prédiction est journalisée avec `request_id`, horodatage UTC, versions et
  empreintes SHA-256 du modèle et de l'explainer, empreinte des entrées et SHAP complets ; `/audit/{request_id}`
  permet de rejouer une décision ; MLflow trace données (SHA-256), code (commit), paramètres et bibliothèques.
* **Équité** — sensibilité femmes 0,67 (n = 26) vs hommes 0,88 (n = 50) : écart signalé, effectif insuffisant
  pour conclure ; le gate interdit un attribut sensible dans le top-3.

Discussion complète : [rapport PDF](docs/dist/Rapport_MLOps_XAI_Risque_Cardiaque.pdf).

## Structure du dépôt

```
heart-xai-mlops/
├── src/                      # config, data, explain, train, shap_gate, app (FastAPI), viz, static/ (UI)
├── tests/                    # test_shap_consistency, test_api, test_drift, test_data_and_gate (45 tests)
├── monitoring/               # drift_report, simulate_traffic, explanation_drift_study, baseline/, reports/study/
├── .github/workflows/        # ci.yml, monitoring.yml
├── data/raw/                 # 4 fichiers UCI (versionnés, CC BY 4.0)
├── docs/                     # rapport (Markdown -> PDF), présentation, build_docs.py, dist/
├── Dockerfile · docker-compose.yml · requirements.txt · pyproject.toml
```

## Qualité

```bash
ruff check src tests monitoring
pytest -v                       # 45 tests ; entraîne automatiquement si le bundle est absent
python -m src.shap_gate         # contrôle de classement SHAP (code retour 1 si refus)
mlflow ui --backend-store-uri sqlite:///mlflow.db   # explorer runs, modèles et explainers
```

## Limites

Petit jeu de données (303 patients, collecte 1981–1988), seuils et chronologies obtenus par simulation
(ré-échantillonnage d'un test de 76 patients), dérive de concept invisible sans labels, valeurs SHAP corrélées
entre variables (TreeSHAP *path-dependent*). Projet pédagogique : **ne pas utiliser pour une décision clinique.**

## Références

Lundberg & Lee (2017), *NeurIPS* · Lundberg et al. (2020), *Nature Machine Intelligence* · Detrano et al. (1989),
*Am. J. Cardiology* · Padmanabhan et al. (2026), *JAMIA* · Silva et al. (2025), *J. Biomed. Inform.* ·
Mougan et al. (2023), *Explanation Shift* · Yurdakul (2018), *Statistical properties of the PSI* ·
Finlayson et al. (2021), *NEJM*. Données : Janosi, Steinbrunn, Pfisterer & Detrano (1988), UCI ML Repository.

Licence du code : MIT · Données : CC BY 4.0.
