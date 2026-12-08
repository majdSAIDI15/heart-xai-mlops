# Résumé

Ce rapport présente la conception, l'implémentation et l'évaluation d'un **pipeline MLOps explicable** pour la prédiction du risque de maladie coronarienne à partir du jeu de données public *UCI Heart Disease* (Cleveland, 303 patients). Un classifieur **XGBoost** produit, pour chaque patient, une probabilité accompagnée des **trois facteurs SHAP** qui la justifient. L'originalité du projet est de traiter l'**explainer SHAP comme un actif MLOps à part entière** : il est versionné dans **MLflow** avec le modèle auquel il est lié, rechargé et vérifié par des **tests de cohérence**, protégé par un **contrôle de classement en intégration continue** et **surveillé en production** par des statistiques de dérive (PSI et Kolmogorov-Smirnov) calculées sur la distribution des valeurs SHAP.

Le modèle atteint une AUC de **0,929** sur un jeu de test tenu à l'écart (0,891 ± 0,038 en validation croisée), une sensibilité de 0,829 et une spécificité de 0,854. Ses facteurs dominants — nombre de vaisseaux colorés en fluoroscopie, type de douleur thoracique, scintigraphie au thallium — et le sens de leurs effets sont conformes aux connaissances cardiologiques. Les tests de cohérence ont par ailleurs **détecté deux défauts réels** de la bibliothèque SHAP (sérialisation asymétrique et valeur de base incohérente), corrigés par une classe dédiée.

Pour répondre à la question du projet — *lorsque le modèle « change d'avis » en environnement clinique, peut-on le détecter à l'avance grâce à la dérive des explications ?* — deux expériences ont été menées. Déployé sur trois autres hôpitaux réels (Budapest, Zurich/Bâle, Long Beach), le modèle s'effondre (spécificité de 0,85 à 0,00–0,24) et la dérive SHAP lève une **alerte sur les trois sites sans aucun label**, en désignant la cause : des examens manquants que le modèle interprète comme des signes de maladie. Sur 200 chronologies simulées de 12 mois, avec des seuils calibrés de façon prudente, la dérive des explications signale le changement de comportement du modèle environ **2 mois (médiane) avant** que la dégradation ne soit connue grâce aux diagnostics (jusqu'à 5 mois avec des seuils plus agressifs, au prix de la spécificité), sans aucune fausse alarme avant la dérive. Elle détecte une dérive de mesure sur les examens influents dans 92 % des trajectoires, contre 54 % pour la surveillance des variables brutes et 2 % pour celle des prédictions, et reste silencieuse face à une variable peu utilisée qui déclenche pourtant une alerte forte sur les variables brutes. Elle est en revanche **aveugle à la dérive de concept**, et confirme une dérive de mesure progressive plutôt qu'elle ne la précède : la réponse est donc un **oui conditionnel**, qui impose de conserver un suivi de la sensibilité et de la spécificité fondé sur les labels. Le développement du monitoring a lui-même illustré l'intérêt du MLOps : le rejeu de la CI sur un clone vierge a révélé des fausses alertes, corrigées par un PSI tenant compte de la taille des échantillons. Le rapport discute enfin la confidentialité (loi 09-08, RGPD), le cadre réglementaire (dispositif médical, AI Act) et la traçabilité d'audit mise en œuvre.

<p class="small"><b>Mots-clés :</b> MLOps, IA explicable, SHAP, TreeExplainer, XGBoost, MLflow, dérive des données, PSI, risque cardiovasculaire, conformité médicale.</p>

# 1. Introduction

## 1.1 Contexte

Les maladies cardiovasculaires restent la première cause de mortalité dans le monde. L'aide au diagnostic de la maladie coronarienne à partir de données cliniques structurées (symptômes, électrocardiogramme d'effort, imagerie) est un cas d'usage classique de l'apprentissage automatique. Toutefois, en santé, un bon score de discrimination ne suffit pas : le clinicien doit comprendre **pourquoi** le modèle conclut, le système doit être **traçable** et **auditable**, et son comportement doit rester **stable** une fois déployé dans un environnement qui, lui, évolue (nouveaux patients, nouveaux équipements, nouvelles pratiques).

Les méthodes d'explication post-hoc comme SHAP répondent au premier besoin. Les pratiques MLOps — versionnement, tests, intégration continue, monitoring — répondent aux suivants. Ce projet les combine en faisant de l'explication elle-même un objet d'ingénierie : si chaque décision clinique est justifiée par une explication, alors l'outil qui produit cette explication doit être géré avec la même rigueur que le modèle.

## 1.2 Question de recherche

L'objectif n'est pas de maximiser l'AUC mais de répondre à une question opérationnelle :

<div class="box key" markdown="1">
<span class="title">Question</span>
Lorsque le modèle « change d'avis » en environnement clinique, pouvons-nous le détecter **à l'avance** grâce à la **dérive des explications** ?
</div>

La difficulté est temporelle. Le diagnostic de référence (coronarographie, suivi clinique) n'est connu qu'avec retard ; une dégradation de performance ne peut donc être constatée que des semaines ou des mois après son apparition. Les explications, elles, sont disponibles **immédiatement**, pour chaque prédiction, sans label. Si leur distribution dérive avant que la performance ne soit mesurable, elles constituent un signal d'alerte précoce.

## 1.3 Contributions

1. Un pipeline reproductible de bout en bout : données versionnées, entraînement, suivi MLflow, Model Registry, API FastAPI, conteneur Docker, CI GitHub Actions et monitoring planifié.
2. Un **explainer versionné, lié, testé et surveillé** : flavor officiel `mlflow.shap`, lignage bidirectionnel modèle ⇄ explainer, auto-contrôle au démarrage de l'API, 11 tests de cohérence, contrôle de classement bloquant en CI, rejeu de l'explainer en production.
3. Un **monitoring de dérive des explications** : PSI avec seuils ajustés à la taille d'échantillon, test KS, score agrégé pondéré par l'importance, rapports Evidently.
4. Une **étude expérimentale** répondant à la question posée, sur des données réelles multi-sites et sur 200 chronologies simulées.
5. Une analyse de **conformité médicale** (confidentialité, réglementation, traçabilité) traduite en mécanismes concrets dans le code.

# 2. État de l'art

## 2.1 Explicabilité par les valeurs de Shapley

SHAP (*SHapley Additive exPlanations*) attribue à chaque variable une contribution à la prédiction d'un individu en s'appuyant sur les valeurs de Shapley de la théorie des jeux coopératifs [5]. Ses propriétés — **précision locale** (la somme des contributions et de la valeur de base redonne exactement la sortie du modèle), cohérence et absence de contribution pour une variable inutilisée — en font la méthode post-hoc la plus utilisée sur les données médicales structurées [1, 3]. Pour les ensembles d'arbres, l'algorithme **TreeSHAP** calcule ces valeurs exactement en temps polynomial [6], ce qui permet d'expliquer chaque requête d'une API en quelques millisecondes. Les revues récentes soulignent cependant que l'explicabilité ne vaut que si elle est évaluée, documentée et intégrée au flux clinique [1, 2].

## 2.2 Dérive des données en santé

Un modèle clinique est exposé à plusieurs formes de dérive [4, 10] : **dérive des covariables** (la population ou la façon de mesurer change), **dérive des labels** (la prévalence change) et **dérive de concept** (la relation entre les variables et le diagnostic change, par exemple après une modification des critères diagnostiques). La revue systématique de Silva et al. [4] montre que la détection repose majoritairement sur des tests statistiques univariés appliqués aux variables d'entrée, avec peu d'études sur l'impact réel des dérives détectées sur le modèle. Rabanser et al. [11] ont par ailleurs montré que les tests univariés agrégés sont des détecteurs simples et étonnamment efficaces.

## 2.3 Surveiller les explications plutôt que les entrées

Surveiller les variables brutes présente deux défauts : toute dérive est signalée, même sur une variable que le modèle n'utilise pas (fausses alarmes), et une dérive pertinente peut être diluée parmi les variables. Surveiller la sortie (probabilités prédites) est plus ciblé mais ne dit pas **pourquoi** le comportement change. L'approche dite d'*explanation shift* [12] propose de surveiller la distribution des explications : une contribution SHAP mêle la valeur de la variable et l'usage qu'en fait le modèle, ce qui pondère naturellement la dérive par son impact. Ce projet met en œuvre cette idée dans un pipeline MLOps complet et l'évalue sur un cas clinique.

## 2.4 MLOps

Le MLOps transpose au cycle de vie des modèles les pratiques DevOps : versionnement des données, du code et des modèles, automatisation des tests et des déploiements, monitoring continu [14, 25]. MLflow [26] fournit le suivi d'expériences, un format de modèle standard et un registre de modèles avec alias ; il propose notamment un flavor `shap` permettant d'enregistrer un explainer comme un modèle.

# 3. Données

## 3.1 Le jeu UCI Heart Disease

Le jeu *Heart Disease* du dépôt UCI [9] regroupe les données de quatre centres collectées entre 1981 et 1988 pour l'étude de Detrano et al. [8]. La version « *processed* » retient 13 variables cliniques et un diagnostic angiographique `num` (0 = sténose < 50 % ; 1 à 4 = maladie). La cible binaire est `target = (num > 0)`.

<table class="compact">
<thead><tr><th>Variable</th><th>Signification clinique</th><th>Type / unité</th></tr></thead>
<tbody>
<tr><td><code>age</code>, <code>sex</code></td><td>Âge ; sexe (1 = homme)</td><td>années ; binaire</td></tr>
<tr><td><code>cp</code></td><td>Douleur thoracique : 1 angine typique, 2 atypique, 3 non angineuse, 4 asymptomatique</td><td>catégorielle</td></tr>
<tr><td><code>trestbps</code>, <code>chol</code>, <code>fbs</code></td><td>Pression artérielle de repos ; cholestérol sérique ; glycémie à jeun &gt; 120 mg/dl</td><td>mmHg ; mg/dl ; binaire</td></tr>
<tr><td><code>restecg</code></td><td>ECG de repos : normal, anomalie ST-T, hypertrophie ventriculaire gauche</td><td>catégorielle</td></tr>
<tr><td><code>thalach</code>, <code>exang</code></td><td>Fréquence cardiaque maximale à l'effort ; angine induite par l'effort</td><td>bpm ; binaire</td></tr>
<tr><td><code>oldpeak</code>, <code>slope</code></td><td>Sous-décalage du segment ST à l'effort ; pente du segment ST</td><td>mm ; catégorielle</td></tr>
<tr><td><code>ca</code></td><td>Nombre de vaisseaux principaux colorés en fluoroscopie (0–3)</td><td>ordinale</td></tr>
<tr><td><code>thal</code></td><td>Scintigraphie au thallium : 3 normale, 6 défaut fixe, 7 défaut réversible</td><td>catégorielle</td></tr>
</tbody></table>

Le sous-ensemble de **Cleveland** (303 patients, 139 malades soit **45,9 %**) sert à l'entraînement. Il est découpé de façon stratifiée en 227 patients d'entraînement et **76 patients de test** tenus à l'écart, qui constituent aussi la **fenêtre de référence** du monitoring.

## 3.2 Qualité et prétraitement

Le module `src/data.py` applique les mêmes règles à l'entraînement et en production :

- le symbole `?` devient une valeur manquante (Cleveland : 4 valeurs de `ca`, 2 de `thal`) ;
- les valeurs **physiologiquement impossibles** (`chol = 0`, `trestbps = 0`), qui codent « non mesuré » dans certains centres, deviennent des valeurs manquantes ;
- un contrôle de schéma vérifie les plages et les codes des variables catégorielles ;
- l'empreinte **SHA-256** du fichier source est calculée et tracée dans chaque run MLflow.

Aucune imputation n'est réalisée : XGBoost apprend une direction par défaut pour les valeurs manquantes. Aucun encodage *one-hot* n'est appliqué, afin que chaque explication SHAP porte sur **une variable clinique** (« scintigraphie au thallium ») et non sur un artefact d'encodage (« thal_7.0 »). Les variables catégorielles sont conservées sous forme ordinale, ce que les arbres de décision exploitent sans difficulté.

## 3.3 Trois hôpitaux comme sites de déploiement

Les trois autres centres du jeu UCI fournissent une **dérive réelle**, non simulée : populations, prévalences et pratiques d'examen différentes.

<table class="compact">
<thead><tr><th>Site</th><th class="num">Patients</th><th class="num">Prévalence</th><th class="num"><code>ca</code> manquant</th><th class="num"><code>thal</code> manquant</th></tr></thead>
<tbody>
<tr><td>Cleveland (test, référence)</td><td class="num">76</td><td class="num">46 %</td><td class="num">4 %</td><td class="num">1 %</td></tr>
<tr><td>Budapest (Hungarian Institute of Cardiology)</td><td class="num">294</td><td class="num">36 %</td><td class="num">99 %</td><td class="num">90 %</td></tr>
<tr><td>Zurich et Bâle (University Hospitals)</td><td class="num">123</td><td class="num">94 %</td><td class="num">96 %</td><td class="num">42 %</td></tr>
<tr><td>Long Beach (VA Medical Center)</td><td class="num">200</td><td class="num">75 %</td><td class="num">99 %</td><td class="num">83 %</td></tr>
</tbody></table>

La différence la plus marquante concerne les deux examens les plus informatifs (fluoroscopie et scintigraphie), **quasiment jamais renseignés** hors de Cleveland. Le site suisse ne mesurait pas non plus le cholestérol.

# 4. Architecture du pipeline MLOps

<div class="arch">
  <div class="stage s1"><span class="tag">1 · Données</span><h4>Ingestion &amp; qualité</h4>4 fichiers UCI versionnés · règles de qualité · schéma · SHA-256 · découpage stratifié</div>
  <div class="stage s2"><span class="tag">2 · Entraînement</span><h4>XGBoost + SHAP</h4>CV 5 plis · test tenu à l'écart · équité · <code>PersistentTreeExplainer</code> · résumé global · figures</div>
  <div class="stage s3"><span class="tag">3 · Registre</span><h4>MLflow</h4>run : paramètres, métriques, tags · modèle (xgboost) + explainer (shap) · Registry · alias <code>candidate</code> → <code>champion</code></div>
  <div class="stage s4"><span class="tag">4 · Contrôle</span><h4>Gate SHAP (CI)</h4>top-3 · τ de Kendall · attribut sensible · plausibilité clinique · additivité</div>
  <div class="stage s2"><span class="tag">5 · Service</span><h4>FastAPI + Docker</h4><code>/predict</code> : probabilité + top-3 SHAP · auto-contrôle au démarrage · interface web</div>
  <div class="stage s3"><span class="tag">6 · Audit</span><h4>Journal JSONL</h4>versions, empreintes, SHAP complets · HMAC de la référence patient · <code>/audit/{id}</code></div>
  <div class="stage s1"><span class="tag">7 · Monitoring</span><h4>Dérive des explications</h4>PSI + KS des SHAP · score pondéré · Evidently · rejeu de l'explainer</div>
  <div class="stage s4"><span class="tag">8 · CI/CD</span><h4>GitHub Actions</h4><code>ci.yml</code> à chaque push · <code>monitoring.yml</code> hebdomadaire</div>
  <div class="loop"><b>Boucle de rétroaction :</b> une alerte de dérive déclenche une revue clinique ; un ré-entraînement produit une nouvelle version candidate qui ne devient <i>champion</i> qu'après les tests de cohérence et le contrôle de classement SHAP.</div>
</div>

Le dépôt suit la structure demandée : `src/` (code de production), `tests/` (45 tests), `monitoring/` (dérive, trafic simulé, étude), `.github/workflows/` (CI et monitoring planifié). Le démarrage tient en trois commandes :

```bash
pip install -r requirements.txt
python -m src.train
uvicorn src.app:app --reload
```

**Reproductibilité.** Les données sont versionnées dans le dépôt, les graines sont fixées, XGBoost tourne sur un seul fil (`n_jobs=1`) pour obtenir des résultats identiques sous Windows et Linux, et toutes les versions de bibliothèques sont épinglées. Un point mérite d'être signalé : XGBoost ≥ 3.1 enregistre `base_score` sous une forme vectorielle que SHAP 0.49 (dernière version compatible Python 3.10) ne sait pas lire ; la version 3.0.5 est donc épinglée et ce choix est documenté dans `requirements.txt`. Chaque modèle déclare en outre ses dépendances exactes (`pip_requirements`) dans MLflow.

# 5. Modélisation et performances

## 5.1 Choix du modèle

XGBoost est retenu pour sa robustesse sur de petits jeux tabulaires, sa gestion native des valeurs manquantes et sa compatibilité avec TreeSHAP exact [7]. Les hyperparamètres sont volontairement conservateurs pour limiter le sur-apprentissage sur 227 patients : 200 arbres de profondeur 3, taux d'apprentissage 0,05, sous-échantillonnage de 80 % des patients et des variables, `min_child_weight = 2`, régularisation L2 = 1.

## 5.2 Protocole d'évaluation

La performance est estimée de deux façons : validation croisée stratifiée à 5 plis sur l'entraînement, puis évaluation unique sur le test tenu à l'écart. Les métriques retenues sont celles d'un usage clinique : AUC, **sensibilité** (proportion de malades détectés, le critère le plus important pour un outil de dépistage), spécificité, précision, F1, score de **Brier** et *log loss* (qualité des probabilités).

## 5.3 Résultats

<div class="kpis">
  <div class="kpi"><div class="v red">0,929</div><div class="l">AUC sur le test (n = 76)</div></div>
  <div class="kpi"><div class="v">0,891 ± 0,038</div><div class="l">AUC en validation croisée 5 plis</div></div>
  <div class="kpi"><div class="v teal">0,829</div><div class="l">Sensibilité (seuil 0,5)</div></div>
  <div class="kpi"><div class="v teal">0,854</div><div class="l">Spécificité (seuil 0,5)</div></div>
  <div class="kpi"><div class="v">0,113</div><div class="l">Score de Brier</div></div>
</div>

<figure><img src="../assets/roc_calibration.png"><figcaption><b>Figure 1</b> — Courbe ROC et calibration sur le jeu de test tenu à l'écart.</figcaption></figure>

L'exactitude est de 0,842 et le F1 de 0,829. La calibration est correcte dans les faibles probabilités et légèrement surestimée dans la zone intermédiaire (0,6–0,7), ce qui justifie d'afficher un **niveau de risque** (faible, modéré, élevé) plutôt qu'une probabilité brute présentée comme exacte. L'écart entre la validation croisée (0,891) et le test (0,929) reste dans la variabilité attendue pour un test de 76 patients.

## 5.4 Équité

Les performances par sexe sont calculées et journalisées dans MLflow à chaque entraînement.

<table class="compact">
<thead><tr><th>Sous-groupe (test)</th><th class="num">Effectif</th><th class="num">AUC</th><th class="num">Sensibilité</th></tr></thead>
<tbody>
<tr><td>Femmes</td><td class="num">26</td><td class="num">0,980</td><td class="num">0,667</td></tr>
<tr><td>Hommes</td><td class="num">50</td><td class="num">0,910</td><td class="num">0,885</td></tr>
</tbody></table>

La sensibilité plus faible chez les femmes repose sur un très petit nombre de malades (9 femmes malades dans le test) et ne permet pas de conclusion statistique ; elle est néanmoins **signalée** car elle reflète un biais connu de la cohorte (majoritairement masculine) et de la littérature cardiologique, où les symptômes féminins sont plus souvent atypiques. Le contrôle CI interdit par ailleurs que le sexe figure parmi les trois facteurs principaux du modèle.

# 6. Explicabilité

## 6.1 Explications globales

L'explainer `TreeExplainer` est utilisé en mode *tree_path_dependent* : il exploite les statistiques de couverture des arbres et **ne nécessite aucun jeu de fond**. Les valeurs SHAP sont exprimées en **log-odds**, l'espace dans lequel l'additivité est exacte : valeur de base (−0,150, soit une probabilité a priori de 46 %) + somme des contributions = sortie du modèle. L'erreur d'additivité mesurée est de 3,7 × 10⁻⁶.

<figure class="wide"><img src="../assets/shap_beeswarm.png"><figcaption><b>Figure 2</b> — Résumé global SHAP sur la fenêtre de référence : chaque point est un patient, la couleur indique la valeur de la variable.</figcaption></figure>

<table class="compact">
<thead><tr><th>Rang</th><th>Variable</th><th class="num">moyenne |SHAP|</th><th>Rang</th><th>Variable</th><th class="num">moyenne |SHAP|</th></tr></thead>
<tbody>
<tr><td>1</td><td>Vaisseaux colorés (<code>ca</code>)</td><td class="num">1,078</td><td>8</td><td>Cholestérol (<code>chol</code>)</td><td class="num">0,254</td></tr>
<tr><td>2</td><td>Douleur thoracique (<code>cp</code>)</td><td class="num">0,880</td><td>9</td><td>Pente ST (<code>slope</code>)</td><td class="num">0,227</td></tr>
<tr><td>3</td><td>Thallium (<code>thal</code>)</td><td class="num">0,865</td><td>10</td><td>ECG de repos (<code>restecg</code>)</td><td class="num">0,216</td></tr>
<tr><td>4</td><td>Sexe (<code>sex</code>)</td><td class="num">0,491</td><td>11</td><td>Pression artérielle (<code>trestbps</code>)</td><td class="num">0,085</td></tr>
<tr><td>5</td><td>Âge (<code>age</code>)</td><td class="num">0,467</td><td>12</td><td>Angine d'effort (<code>exang</code>)</td><td class="num">0,072</td></tr>
<tr><td>6</td><td>Sous-décalage ST (<code>oldpeak</code>)</td><td class="num">0,327</td><td>13</td><td>Glycémie (<code>fbs</code>)</td><td class="num">0,036</td></tr>
<tr><td>7</td><td>FC max. (<code>thalach</code>)</td><td class="num">0,295</td><td></td><td></td><td></td></tr>
</tbody></table>

## 6.2 Plausibilité clinique

Une explication n'est utile que si elle est **cohérente avec la connaissance médicale**. Les trois facteurs dominants sont précisément les marqueurs les plus directs de la maladie coronarienne : le nombre de vaisseaux atteints visibles en fluoroscopie, une douleur thoracique « asymptomatique » (qui, dans cette cohorte adressée pour exploration, est paradoxalement le profil le plus à risque) et un défaut de perfusion réversible à la scintigraphie, signe d'ischémie.

<figure><img src="../assets/shap_dependence_top4.png"><figcaption><b>Figure 3</b> — Dépendance SHAP des quatre variables les plus importantes : la contribution croît avec le nombre de vaisseaux atteints, avec la douleur asymptomatique et avec le défaut réversible au thallium.</figcaption></figure>

Le sens des effets est vérifié automatiquement par la corrélation de Spearman entre la valeur de la variable et sa contribution SHAP :

<table class="compact">
<thead><tr><th>Variable</th><th>Effet attendu</th><th class="num">ρ mesuré</th><th>Conforme</th></tr></thead>
<tbody>
<tr><td>Vaisseaux colorés (<code>ca</code>)</td><td>plus de vaisseaux → plus de risque</td><td class="num">+0,869</td><td>oui</td></tr>
<tr><td>Angine d'effort (<code>exang</code>)</td><td>présente → plus de risque</td><td class="num">+0,822</td><td>oui</td></tr>
<tr><td>FC max. (<code>thalach</code>)</td><td>plus élevée → moins de risque</td><td class="num">−0,818</td><td>oui</td></tr>
<tr><td>Sous-décalage ST (<code>oldpeak</code>)</td><td>plus marqué → plus de risque</td><td class="num">+0,668</td><td>oui</td></tr>
<tr><td>Âge</td><td>plus âgé → plus de risque</td><td class="num">+0,572</td><td>oui</td></tr>
</tbody></table>

Ces contrôles font partie du gate CI (section 7.4) : un ré-entraînement qui inverserait l'un de ces effets serait bloqué, même si son AUC était meilleure.

## 6.3 Explications locales

<figure><img src="../assets/shap_waterfall_high_risk.png"><figcaption><b>Figure 4</b> — Explication locale d'un patient du test à très haut risque : partant de la valeur de base (−0,15), chaque variable ajoute sa contribution jusqu'à la sortie du modèle.</figcaption></figure>

L'API ne renvoie que les **trois** contributions de plus grande valeur absolue, accompagnées de la valeur clinique lisible (« asymptomatique », « défaut réversible ») et du sens de l'effet. Ce choix suit les recommandations d'ergonomie : une explication courte est davantage lue et discutée qu'un graphique complet. Exemple pour un patient de 67 ans, douleur asymptomatique, 3 vaisseaux atteints et scintigraphie normale : probabilité **95,4 %**, facteurs `ca` (+1,37), `cp` (+0,81) et `thal` (−0,79). Le troisième facteur **diminue** le risque, ce qui montre au clinicien qu'un élément rassurant a été pris en compte sans renverser la conclusion.

# 7. L'explainer, actif MLOps à part entière

## 7.1 Versionnement MLflow et lignage

À chaque entraînement, le modèle et l'explainer sont journalisés **dans le même run MLflow** : le modèle avec le flavor `mlflow.xgboost`, l'explainer avec le flavor officiel `mlflow.shap.log_explainer`. Les deux sont inscrits au Model Registry sous des noms distincts (`heart-risk-xgboost` et `heart-risk-shap-explainer`) et reliés par des **tags de lignage bidirectionnels** :

<table class="compact">
<thead><tr><th>Élément tracé</th><th>Où</th><th>Exemple</th></tr></thead>
<tbody>
<tr><td>Paramètres, métriques (CV, test, équité, importance SHAP par variable)</td><td>run MLflow</td><td><code>test_roc_auc = 0.929</code></td></tr>
<tr><td>Données, code, bibliothèques</td><td>tags du run</td><td><code>data.sha256</code>, <code>git.commit</code>, <code>lib.shap = 0.49.1</code></td></tr>
<tr><td>Résumé global SHAP, SHAP de référence, figures</td><td>artefacts du run</td><td><code>shap_summary/global_importance.json</code></td></tr>
<tr><td>Liaison modèle ⇄ explainer</td><td>tags des versions du registre</td><td><code>explainer_version = 7</code> ⇄ <code>model_version = 7</code></td></tr>
<tr><td>Cycle de vie</td><td>alias du registre</td><td><code>candidate</code> puis <code>champion</code> si le gate est validé</td></tr>
<tr><td>Intégrité</td><td><code>artifacts/metadata.json</code></td><td>SHA-256 du modèle et de l'explainer</td></tr>
</tbody></table>

Le bundle de service (`artifacts/`) est exporté **au format MLflow** : l'API, le monitoring et l'image Docker chargent exactement les mêmes artefacts que ceux enregistrés.

## 7.2 Deux défauts réels détectés, et leur correction

Le premier test de cohérence a échoué, ce qui illustre précisément l'intérêt de traiter l'explainer comme un actif à tester.

<div class="box alert" markdown="1">
<span class="title">Défaut 1 — explainer non rechargeable</span>
Avec SHAP 0.49, la méthode `save()` d'un `TreeExplainer` écrit un champ `data` que la méthode `load()` ne relit pas, et sérialise la structure interne des arbres au lieu du modèle d'origine. L'explainer enregistré par `mlflow.shap` était donc **impossible à recharger** (« *the next data item was supposed to be link, but the next block found was data* »).
</div>

<div class="box alert" markdown="1">
<span class="title">Défaut 2 — valeur de base incohérente</span>
Une fois rechargé, l'explainer exposait une valeur de base de **−0,168** — soit `logit(base_score)` seul — au lieu de **−0,150**, la valeur avec laquelle les contributions s'additionnent. La valeur correcte n'apparaissait qu'après un premier calcul de SHAP. L'API aurait ainsi renvoyé une valeur de base fausse à chaque redémarrage.
</div>

La classe `PersistentTreeExplainer` (`src/explain.py`) corrige ces deux points : elle sérialise le **modèle d'origine** et les **paramètres du constructeur**, reconstruit un explainer identique au chargement, et **synchronise la valeur de base** sur le terme de biais calculé nativement par XGBoost. Son code est embarqué dans l'artefact MLflow (`code_paths`), si bien que l'explainer se recharge dans un processus vierge, hors du dépôt — ce que vérifie un test dédié.

## 7.3 Tests de cohérence de l'explainer

Le fichier `tests/test_shap_consistency.py` répond à l'exigence centrale du projet : *les SHAP produits par l'explainer chargé sont-ils cohérents avec ceux enregistrés à l'entraînement ?*

<table class="compact">
<thead><tr><th>Test</th><th>Vérification</th></tr></thead>
<tbody>
<tr><td><code>explainer_saved_with_mlflow_shap_flavor</code></td><td>l'artefact utilise bien le flavor officiel <code>shap</code></td></tr>
<tr><td><code>loaded_explainer_type_and_base_value</code></td><td>type et valeur de base identiques à l'enregistrement (|Δ| &lt; 10⁻⁶)</td></tr>
<tr><td><code>local_shap_values_match_training_record</code></td><td>les 76 × 13 valeurs SHAP recalculées égalent celles de l'entraînement (|Δ| &lt; 10⁻⁵)</td></tr>
<tr><td><code>local_accuracy_additivity</code></td><td>base + Σ SHAP = marge du modèle servi, patient par patient</td></tr>
<tr><td><code>explainer_bound_to_served_model</code></td><td>la probabilité reconstruite depuis les SHAP = probabilité servie par l'API</td></tr>
<tr><td><code>global_ranking_matches_training_record</code></td><td>classement global et importance de chaque variable inchangés</td></tr>
<tr><td><code>patient_level_top3_identical</code></td><td>le top-3 de chacun des 76 patients est identique</td></tr>
<tr><td><code>explainer_embeds_no_patient_data</code></td><td>aucun jeu de fond sérialisé (confidentialité)</td></tr>
<tr><td><code>artifact_digests_match_metadata</code></td><td>les empreintes SHA-256 des artefacts servis égalent celles tracées</td></tr>
<tr><td><code>explainer_artifact_is_self_contained</code></td><td>rechargement dans un processus vierge, hors du dépôt</td></tr>
<tr><td><code>registry_explainer_reproduces_bundle</code></td><td>l'explainer du run MLflow reproduit celui du bundle</td></tr>
</tbody></table>

Le même contrôle est exécuté **au démarrage de l'API** : si l'explainer chargé ne reproduit pas les SHAP de référence ou si l'additivité avec le modèle servi est rompue (seuil 10⁻⁴), le service **refuse de démarrer**. Mesures obtenues : écart SHAP maximal 2 × 10⁻¹⁶, erreur d'additivité 3,7 × 10⁻⁶, écart de probabilité 2,8 × 10⁻⁸.

## 7.4 Contrôle de classement SHAP en CI

Le script `src/shap_gate.py` compare le résumé SHAP du modèle candidat à une **baseline approuvée** versionnée dans le dépôt (`monitoring/baseline/shap_baseline.json`). Il retourne un code d'erreur — et fait donc échouer la CI — si l'un des contrôles échoue :

<table class="compact">
<thead><tr><th>Contrôle</th><th>Règle</th><th>Résultat actuel</th></tr></thead>
<tbody>
<tr><td><code>top3_same_set</code></td><td>mêmes trois facteurs globaux que la baseline</td><td>ca, cp, thal = ca, cp, thal ✓</td></tr>
<tr><td><code>kendall_tau</code></td><td>τ de Kendall des importances ≥ 0,60</td><td>1,00 ✓</td></tr>
<tr><td><code>no_sensitive_top3</code></td><td>aucun attribut sensible (sexe) dans le top-3</td><td>✓</td></tr>
<tr><td><code>clinical_direction</code></td><td>sens des 5 effets conforme, |ρ| ≥ 0,10</td><td>✓ (ρ de 0,57 à 0,87)</td></tr>
<tr><td><code>additivity</code></td><td>erreur d'additivité ≤ 10⁻⁴</td><td>3,7 × 10⁻⁶ ✓</td></tr>
</tbody></table>

Le gate est aussi évalué à la fin de `train.py` : seule une version validée reçoit l'alias `champion`. La mise à jour de la baseline (`--update-baseline`) est un **acte humain tracé** (auteur et date enregistrés) : une évolution légitime du raisonnement du modèle doit être approuvée explicitement, à la manière d'un plan de modifications prédéterminé (PCCP) tel que l'envisage la FDA [22]. La baseline actuelle a été générée automatiquement lors du premier entraînement et porte la mention « revue humaine à faire ». Cinq tests unitaires vérifient que le gate bloque bien un classement inversé, un attribut sensible dans le top-3, un effet cliniquement implausible et une additivité rompue.

# 8. Service et traçabilité

## 8.1 API FastAPI

<table class="compact">
<thead><tr><th>Route</th><th>Rôle</th></tr></thead>
<tbody>
<tr><td><code>POST /predict</code></td><td>probabilité, décision au seuil 0,5, niveau de risque, <b>top-3 SHAP</b>, valeur de base, versions, identifiant d'audit, avertissement</td></tr>
<tr><td><code>POST /predict/batch</code></td><td>jusqu'à 500 patients par requête</td></tr>
<tr><td><code>GET /health</code></td><td>état du service, versions, résultat de l'auto-contrôle de l'explainer</td></tr>
<tr><td><code>GET /model-info</code></td><td>métriques, équité, empreintes, versions des bibliothèques</td></tr>
<tr><td><code>GET /explain/global</code></td><td>importance globale SHAP de référence</td></tr>
<tr><td><code>GET /audit/{request_id}</code></td><td>enregistrement d'audit pseudonymisé d'une prédiction</td></tr>
<tr><td><code>GET /</code></td><td>interface web clinique</td></tr>
</tbody></table>

Les entrées sont validées par Pydantic selon des **plages cliniques** (âge 18–100 ans, pression 80–220 mmHg, codes autorisés) : une saisie aberrante est rejetée avec une erreur 422 explicite plutôt que de produire une prédiction absurde. Les examens invasifs (`ca`, `thal`) sont optionnels, car ils ne sont pas toujours réalisés. La réponse comporte systématiquement un **avertissement** rappelant que l'outil n'est pas un dispositif médical certifié.

<figure><img src="../assets/ui_demo.png"><figcaption><b>Figure 5</b> — Interface web servie par l'API : dossier patient, probabilité, top-3 des facteurs SHAP avec leur sens, versions du modèle et de l'explainer, identifiant d'audit et importance globale.</figcaption></figure>

## 8.2 Journal d'audit

Chaque prédiction ajoute une ligne au journal `logs/audit/predictions.jsonl` (extrait réel d'une session de test, la référence `IPP-DEMO-001` n'apparaît qu'à travers son HMAC) :

```json
{"request_id": "8ffc464a-04f7-4211-a8b1-a23edb08eff0",
 "timestamp": "2026-12-08T20:21:23.929+00:00",
 "model_version": "4", "explainer_version": "4",
 "model_sha256": "929a846b50bad92e", "explainer_sha256": "9f4130c43c0ccfef",
 "patient_ref_hmac": "fac99ff8129ba2d4bb9ec244bc31f4bd",
 "input_sha256": "0e22c80de04f7d8d2eefae21ceb8fdab",
 "features": {"age": 67, "sex": 1, "cp": 4, "trestbps": 160.0, "chol": 286.0, "…": "…"},
 "probability": 0.9541, "prediction": 1,
 "shap": {"ca": 1.36968, "cp": 0.810682, "thal": -0.790744, "sex": 0.455207, "…": "…"},
 "top3": ["ca", "cp", "thal"], "latency_ms": 16.4}
```

Ce journal remplit deux fonctions : la **traçabilité** (retrouver, des mois plus tard, quelle version du modèle et de l'explainer a produit quelle explication pour quelle entrée) et le **monitoring** (il fournit la fenêtre courante des valeurs SHAP).

## 8.3 Conteneurisation

L'image Docker (`python:3.10-slim`) installe les dépendances épinglées, **reconstruit le bundle dans l'image** à partir des données versionnées (le gate SHAP y est donc aussi évalué), s'exécute sous un utilisateur non privilégié et déclare un *healthcheck* sur `/health`. Le fichier `docker-compose.yml` démarre l'API et l'interface MLflow, avec un volume persistant pour le journal d'audit et un sel de pseudonymisation fourni par variable d'environnement.

# 9. Monitoring de dérive des explications

## 9.1 PSI personnalisé et test de Kolmogorov-Smirnov

Pour chaque variable *j*, on compare la distribution des contributions SHAP de la fenêtre de référence (76 patients du test) à celle de la fenêtre courante.

Le **PSI** (*Population Stability Index*) est calculé sur 10 classes définies par les déciles de la référence : PSI = Σᵢ (qᵢ − pᵢ) · ln(qᵢ / pᵢ). Quatre adaptations en font un « PSI personnalisé », chacune motivée par un défaut constaté pendant le développement :

1. **Valeur manquante = classe dédiée** pour les variables brutes : l'arrêt soudain de la saisie d'un examen est une dérive (c'est précisément ce qui se produit entre hôpitaux).
2. **Résolution minimale de 0,05 log-odds** pour les classes des SHAP (≈ 5 % de variation de l'odds). Sans elle, les contributions quasi binaires d'une variable comme `exang` étaient découpées en classes de quelques millièmes : des écarts sans portée clinique faisaient monter son PSI à 1,17 alors que le test KS ne détectait rien (p = 0,57).
3. **Correction du biais d'échantillonnage** : sous l'hypothèse d'absence de dérive, PSI · (1/n + 1/m)⁻¹ suit approximativement une loi du χ² à B − 1 degrés de liberté [13], d'espérance B − 1. Avec 76 patients de référence et 80 patients courants, un PSI d'environ **0,2 est donc attendu sans aucune dérive** : les seuils usuels de 0,10 et 0,25 [15], conçus pour de grands portefeuilles de crédit, déclenchaient des alertes sur des patients parfaitement comparables. Le score agrégé utilise donc le PSI corrigé PSI* = max(0, PSI − (B − 1)(1/n + 1/m)).
4. **Significativité avec correction de Bonferroni** : une variable n'est déclarée en dérive que si son PSI dépasse le seuil **et** que la p-valeur χ² est inférieure à 1 % / 13.

Le **test KS** à deux échantillons [27] complète le PSI par une mesure sans discrétisation (statistique D et p-valeur).

## 9.2 Score agrégé et règles d'alerte

Le score de dérive des explications agrège les PSI corrigés en les pondérant par la part d'importance de chaque variable dans la référence : **S = Σⱼ wⱼ · min(PSI*ⱼ, 1)**, où wⱼ est la part de moyenne |SHAP| portée par la variable *j*. La saturation à 1 (distributions quasi disjointes) empêche une variable peu utilisée mais entièrement décalée de dominer le score.

<table class="compact">
<thead><tr><th>Statut</th><th>Condition</th></tr></thead>
<tbody>
<tr><td>🔴 ALERTE</td><td>S ≥ 0,25, ou contributions d'une variable <i>influente</i> (poids ≥ 1/2p) fortement modifiées (PSI ≥ 0,25 et significatif), ou nouvelle <b>composition</b> du top-3 global (avec une autre anomalie), ou explainer de production incohérent</td></tr>
<tr><td>🟠 SURVEILLANCE</td><td>S ≥ 0,10, ou S au-delà du <b>seuil calibré sans dérive</b> (quantile 99 % par double bootstrap), ou dérive significative d'une variable peu influente, ou nouvelle composition du top-3 seule</td></tr>
<tr><td>🟢 OK</td><td>aucune des conditions précédentes ; une simple permutation de l'ordre du top-3 (ex. <code>cp</code> 0,880 et <code>thal</code> 0,865, quasi ex aequo) est seulement signalée</td></tr>
</tbody></table>

Une variable n'est déclarée en dérive que si le PSI **et** le test KS concordent : le KS, qui ne discrétise pas, écarte les artefacts de découpage observés sur les contributions en grappes (`cp` : PSI 0,81 mais KS p = 0,70 sur une fenêtre sans dérive).

**Seuil calibré.** Le seuil de surveillance est aussi estimé sur la fenêtre de référence elle-même, par **double bootstrap** : une pseudo-référence et une pseudo-fenêtre sont tirées indépendamment, 200 fois, et le quantile 99 % du score S sans dérive est retenu. Tirer seulement la fenêtre (contre la référence fixe) ignorerait le bruit de la référence et produirait un seuil irréaliste (0,002 pour 150 patients, contre 0,13 avec le double bootstrap) ; le seuil obtenu vaut 0,22 pour une fenêtre de 80 patients.

**Calibration vérifiée.** Ces corrections sont issues du rejeu de la CI sur un clone vierge, qui a révélé qu'une fenêtre de patients *sans dérive* déclenchait une alerte. Avec la version initiale, 20 fenêtres sans dérive donnaient 13 « surveillances » et 1 alerte. Avec la version finale, sur **50 fenêtres** de patients jamais vus de Cleveland : **0 alerte**, 49 OK et 1 surveillance avec 80 patients ; 50 OK sur 50 avec 150 patients. Les trois hôpitaux réels restent en ALERTE (S = 0,72 à 0,81) en désignant `ca`, `thal`, la pente ST et le sous-décalage ST parmi les variables en dérive. Le tensiomètre décalé de +20 mmHg laisse le statut à OK (S = 0,004) : la dérive reste visible dans le tableau des variables brutes (PSI 1,82), utile pour la qualité des données, mais elle n'est pas un risque pour le modèle. Un test automatisé vérifie l'absence d'alerte sur des patients nouveaux de la même population.

## 9.3 Evidently et rejeu de l'explainer

`monitoring/drift_report.py` produit, pour chaque fenêtre, un rapport JSON, un résumé Markdown, une figure comparant le PSI des SHAP à celui des variables brutes, et un **rapport HTML Evidently** (`DataDriftPreset`) appliqué aux contributions SHAP et à la probabilité. Lorsque la fenêtre courante provient du journal d'audit, le script **rejoue l'explainer versionné** sur les entrées journalisées et vérifie qu'il retrouve les SHAP effectivement servis : un explainer substitué, désynchronisé ou corrompu en production déclenche une alerte. C'est la surveillance de l'explainer lui-même, et non seulement des données.

<figure><img src="../assets/drift_report_va.png"><figcaption><b>Figure 6</b> — Rapport de dérive pour un déploiement à Long Beach : PSI des contributions SHAP (couleur selon le statut) et PSI des variables brutes (gris).</figcaption></figure>

## 9.4 Automatisation

Le workflow `monitoring.yml` s'exécute chaque lundi : il reconstruit le bundle, simule une semaine de trafic via l'API, produit le rapport et **échoue en cas d'alerte**, ce qui notifie l'équipe par GitHub. Le rapport Markdown est publié dans le résumé de l'exécution et les rapports HTML sont archivés comme artefacts.

# 10. Étude : la dérive des explications anticipe-t-elle le changement d'avis ?

## 10.1 Protocole

On dit que le modèle **change d'avis** lorsque ses décisions changent pour des raisons qui ne tiennent pas à l'état réel des patients : décisions inversées pour un même patient (dérive de mesure), ou bascule massive des décisions sur une population (dérive de recrutement). Deux expériences complémentaires sont menées (`monitoring/explanation_drift_study.py`, reproductible en une dizaine de minutes).

- **Expérience A — dérive réelle.** Le modèle entraîné à Cleveland est appliqué tel quel aux patients des trois autres hôpitaux. On compare la dérive SHAP (sans label) à la performance réellement observée (avec labels).
- **Expérience B — chronologies simulées.** Un déploiement de 12 mois est simulé par lots mensuels de 150 patients. Les mois 1 à 3 sont sans dérive, puis la dérive croît linéairement jusqu'au mois 12. Le diagnostic de référence n'est connu qu'avec **3 mois de retard**. L'expérience est répétée sur **10 découpages entraînement/test × 5 répétitions**, soit 50 trajectoires par scénario.

<table class="compact">
<thead><tr><th>Scénario</th><th>Mécanisme simulé (intensité maximale au mois 12)</th></tr></thead>
<tbody>
<tr><td><b>S1</b> Recrutement</td><td>jusqu'à 80 % des patients proviennent d'une population de type VA Long Beach (patients réels, labels réels)</td></tr>
<tr><td><b>S2</b> Mesure</td><td>nouvel équipement / protocole d'imagerie : 90 % des patients avec ≥ 1 vaisseau atteint en perdent un au comptage ; 90 % des défauts réversibles au thallium sont lus comme normaux</td></tr>
<tr><td><b>S3</b> Variable peu utilisée</td><td>tensiomètre décalibré : +20 mmHg sur la pression artérielle (1,6 % de l'importance du modèle)</td></tr>
<tr><td><b>S4</b> Concept</td><td>critère diagnostique plus strict : les patients <code>num = 1</code> deviennent négatifs ; les variables ne changent pas</td></tr>
</tbody></table>

Cinq familles de signaux sont comparées : la **dérive SHAP** (score S), le **statut du monitoring de production** (`compute_drift`, exactement le code exécuté par `drift_report.py`), la **dérive des variables brutes** (PSI maximal sur les 13 variables), la **dérive des prédictions** (PSI des probabilités) et la **performance** (Brier, sensibilité et spécificité, avec labels).

**Calibration des seuils.** Pour chaque découpage, les seuils sont le quantile 99 % de chaque signal sur **200 lots sans dérive**, obtenus par **double bootstrap** (pseudo-référence et pseudo-lot tirés indépendamment) : ces seuils restent valables pour de vrais nouveaux patients. Une alarme n'est levée qu'après **2 mois consécutifs** au-dessus du seuil — règle identique pour tous les signaux. Une première version, qui calibrait les seuils en tirant seulement le lot contre la référence fixe, donnait des alarmes plus précoces mais des seuils trop optimistes (section 10.4).

## 10.2 Expérience A — dérive réelle entre hôpitaux

<table class="compact">
<thead><tr><th>Site</th><th class="num">AUC</th><th class="num">Sensib.</th><th class="num">Spécif.</th><th class="num">Positifs prédits</th><th class="num">Prévalence</th><th class="num">Score SHAP S</th><th>Statut</th></tr></thead>
<tbody>
<tr><td>Cleveland (référence)</td><td class="num">0,929</td><td class="num">0,829</td><td class="num">0,854</td><td class="num">46 %</td><td class="num">46 %</td><td class="num">—</td><td>référence</td></tr>
<tr><td>Budapest</td><td class="num">0,872</td><td class="num">0,972</td><td class="num">0,239</td><td class="num">84 %</td><td class="num">36 %</td><td class="num">0,758</td><td>🔴 ALERTE</td></tr>
<tr><td>Zurich / Bâle</td><td class="num">0,711</td><td class="num">0,957</td><td class="num">0,125</td><td class="num">95 %</td><td class="num">94 %</td><td class="num">0,719</td><td>🔴 ALERTE</td></tr>
<tr><td>Long Beach</td><td class="num">0,690</td><td class="num">1,000</td><td class="num">0,000</td><td class="num">100 %</td><td class="num">75 %</td><td class="num">0,805</td><td>🔴 ALERTE</td></tr>
</tbody></table>

Le modèle change massivement d'avis : à Budapest, il déclare malades 84 % des patients alors que la prévalence n'est que de 36 % ; à Long Beach, il déclare **tout le monde** malade. La dérive SHAP lève une **alerte sur les trois sites sans un seul label** (S de 0,72 à 0,81, pour un seuil d'alerte de 0,25), et la figure 7 en révèle la cause.

<figure class="wide"><img src="../assets/sites_shap_drift.png"><figcaption><b>Figure 7</b> — Gauche : contribution SHAP moyenne signée par site. Droite : score de dérive SHAP (sans label) et spécificité observée (avec labels).</figcaption></figure>

À Cleveland, la contribution moyenne de `ca` est de +0,22 ; ailleurs, elle atteint **+1,15 à +1,30**, et celle de `thal` passe de +0,02 à +0,6–1,0. Ces examens étant presque toujours manquants, XGBoost emprunte la **direction par défaut** apprise pour les valeurs manquantes — alors que l'entraînement ne contenait qu'**un seul patient** sans `ca` et un seul sans `thal` (sur 227) — et cette direction pousse vers « malade ». Le modèle extrapole silencieusement ; l'explication le rend visible, et désigne précisément les variables en cause. Fait notable : le **classement global** des variables change à peine (τ de Kendall 0,85–0,87, même top-3) ; c'est la *distribution* des contributions, et non leur classement, qui dérive. Surveiller uniquement le top-3 n'aurait rien détecté.

## 10.3 Expérience B — chronologies simulées

<div class="landscape"><figure><img src="../assets/study_timelines.png"><figcaption><b>Figure 8</b> — Médiane et intervalle interquartile des 50 trajectoires par scénario. Haut : signaux sans label (le score SHAP corrigé vaut 0 en l'absence de dérive). Bas : sensibilité et spécificité (avec labels) et part de décisions inversées (barres).</figcaption></figure></div>

<div class="landscape"><figure><img src="../assets/study_detection_delays.png"><figcaption><b>Figure 9</b> — Mois médian de l'alarme pour chaque signal (barre : intervalle interquartile ; étiquette : % de trajectoires détectées).</figcaption></figure></div>

<table class="compact">
<thead><tr><th>Signal (mois médian · % détecté)</th><th>S1 Recrutement</th><th>S2 Mesure</th><th>S3 Variable peu utilisée</th><th>S4 Concept</th></tr></thead>
<tbody>
<tr><td><b>Dérive SHAP</b> (score S, seuil q99)</td><td><b>m8 · 100 %</b></td><td><b>m12 · 80 %</b></td><td><b>0 %</b></td><td>0 %</td></tr>
<tr><td><b>Monitoring : SURVEILLANCE ou plus</b></td><td>m8 · 100 %</td><td><b>m11 · 92 %</b></td><td>m10 · 72 %</td><td>0 %</td></tr>
<tr><td>Monitoring : ALERTE</td><td>m9 · 100 %</td><td>m12 · 90 %</td><td>20 %</td><td>0 %</td></tr>
<tr><td>Variables brutes (q99)</td><td>m6 · 100 %</td><td>m12 · 54 %</td><td>m6 · 100 %</td><td>0 %</td></tr>
<tr><td>Variables brutes ≥ 0,25</td><td>m5 · 100 %</td><td>m10 · 100 %</td><td>m5 · 100 %</td><td>0 %</td></tr>
<tr><td>Prédictions (q99)</td><td>m11 · 90 %</td><td>2 %</td><td>2 %</td><td>0 %</td></tr>
<tr><td>≥ 5 % de décisions inversées</td><td>—</td><td>m9 · 92 %</td><td>4 %</td><td>—</td></tr>
<tr><td>Dégradation de performance (labels)</td><td>m8 · 100 %</td><td>m10 · 78 %</td><td>0 %</td><td>m10 · 66 %</td></tr>
<tr><td><b>Dégradation connue</b> (labels + 3 mois)</td><td><b>m11</b></td><td><b>m13</b></td><td>—</td><td>m13</td></tr>
<tr><td><b>Avance de l'alarme SHAP</b> (médiane par trajectoire)</td><td><b>2 mois</b></td><td><b>2 mois</b></td><td>—</td><td>—</td></tr>
<tr><td>Alarmes avant le début de la dérive (tous signaux)</td><td>0 %</td><td>0 %</td><td>0 %</td><td>0 %</td></tr>
</tbody></table>

**S1 — recrutement.** La spécificité chute de 0,86 à 0,39 au mois 12. Le monitoring SHAP passe en surveillance au mois 8 et en alerte au mois 9, alors que la dégradation n'est connue qu'au mois 11. Les variables brutes réagissent plus tôt (mois 5–6), car l'absence d'examens est immédiatement visible ; elles ne disent cependant pas si cette absence affecte le modèle, et réagissent de la même façon à une absence sans conséquence. La dérive des prédictions, elle, n'alerte qu'au mois 11.

**S2 — mesure.** C'est le scénario du « changement d'avis » au sens strict : pour un même patient, la décision s'inverse (13 % des décisions au mois 12) et la **sensibilité tombe d'environ 0,78 à 0,57** — des malades ne sont plus détectés. Le monitoring SHAP détecte ce changement dans **92 %** des trajectoires (mois 11), deux mois avant que la dégradation ne soit connue, alors que la surveillance des variables brutes n'y parvient que dans 54 % des cas et celle des prédictions quasiment jamais (2 %) : la perte d'un vaisseau au comptage ou d'un défaut au thallium ne déplace que modérément les distributions brutes et la distribution globale des probabilités, mais elle touche les variables **les plus influentes**, ce que la pondération par l'importance fait ressortir. En revanche, avec des seuils réalistes, l'alerte survient **après** que 5 % des décisions ont commencé à s'inverser (mois 9). Le score de Brier bouge peu (0,13 → 0,18), car la spécificité augmente pendant que la sensibilité s'effondre : un suivi de performance limité au Brier aurait sous-estimé un risque clinique majeur.

**S3 — variable peu utilisée.** Le décalage de +20 mmHg ne modifie pratiquement aucune décision (≤ 1,3 %) ni aucune performance. Les variables brutes passent pourtant en **alerte forte dès le mois 5** dans 100 % des trajectoires. Le score SHAP, lui, reste sous son seuil dans **100 %** des trajectoires (S ≤ 0,03). Le monitoring de production signale une **surveillance** dans 72 % des cas, par conception : la contribution de la pression artérielle dérive significativement, mais il s'agit d'une variable peu influente ; une alerte n'est levée que dans 20 % des trajectoires, via l'interaction entre pression artérielle et sexe dans les arbres. La sévérité du signal SHAP est **proportionnelle à l'impact sur le raisonnement du modèle**.

**S4 — concept.** Les variables ne changent pas : aucun signal sans label ne réagit (0 %). Seul le suivi des performances détecte le problème (66 % des trajectoires, connu au mois 13). C'est l'**angle mort** attendu de toute surveillance non supervisée.

<figure class="wide"><img src="../assets/study_heatmap_shap_psi.png"><figcaption><b>Figure 10</b> — PSI des contributions SHAP par variable et par mois (médiane) : en S1, la dérive se concentre sur <code>ca</code>, <code>thal</code> et les variables d'effort ; en S2, sur <code>ca</code> et <code>thal</code>. Le monitoring indique où regarder.</figcaption></figure>

**Sensibilité au choix des seuils.** Avec la première calibration, qui ne reproduisait que le bruit du lot courant, la même étude donnait une alarme SHAP aux mois 6 (S1) et 8 (S2) — soit 5 mois d'avance et une détection antérieure aux premières inversions de décisions — mais détectait aussi la dérive sans impact du tensiomètre (S3, mois 7, 100 %). L'avance obtenue dépend donc directement du compromis entre précocité et spécificité ; les résultats présentés ci-dessus retiennent le réglage conservateur, valable pour de vrais nouveaux patients.

## 10.4 Réponse à la question

<div class="box key" markdown="1">
<span class="title">Réponse</span>

**Oui, mais avec une avance modeste et sous conditions.** Sans aucun label, la dérive des explications a levé une alerte immédiate sur les trois hôpitaux réels où le modèle s'est effondré, en identifiant la cause. En simulation, elle signale le changement de comportement du modèle **avant** que la dégradation ne soit connue grâce aux diagnostics — environ **2 mois d'avance** (médiane) avec des seuils prudents, jusqu'à 5 mois avec des seuils plus agressifs mais moins spécifiques — **sans aucune fausse alarme** avant la dérive.

**Elle est plus utile que les autres signaux sans label pour juger le risque du modèle** : bien plus sensible que la dérive des prédictions (92 % contre 2 % en dérive de mesure), plus sensible que la dérive des variables brutes quand la dérive touche les examens influents (92 % contre 54 %), et silencieuse quand une variable peu utilisée dérive, là où les variables brutes déclenchent une alerte forte. Les variables brutes restent utiles pour la **qualité des données** (elles voient plus tôt l'arrêt d'un examen).

**Elle ne suffit pas seule** : elle ne voit pas une dérive de concept, et en dérive de mesure progressive, elle confirme le changement d'avis plutôt qu'elle ne le précède. La surveillance des explications est un **système d'alerte avancée et explicatif**, complémentaire — et non substitutif — d'un suivi de la sensibilité et de la spécificité fondé sur les labels.
</div>


# 11. Conformité médicale

## 11.1 Confidentialité et protection des données

Les données de santé sont des **données sensibles** au sens de la loi marocaine **n° 09-08** relative à la protection des personnes physiques à l'égard du traitement des données à caractère personnel [19] : leur traitement requiert le consentement exprès de la personne ou une autorisation préalable de la **CNDP**. Dans l'Union européenne, le **RGPD** [18] les classe parmi les catégories particulières (art. 9) et impose la protection des données dès la conception (art. 25), une analyse d'impact (AIPD, art. 35) pour un traitement à grande échelle, ainsi que le droit de ne pas faire l'objet d'une décision exclusivement automatisée (art. 22).

Mesures mises en œuvre dans le projet :

<table class="compact">
<thead><tr><th>Principe</th><th>Mise en œuvre</th></tr></thead>
<tbody>
<tr><td>Minimisation</td><td>13 variables cliniques strictement nécessaires ; ni nom, ni date de naissance, ni adresse IP journalisés ; données UCI déjà sans identifiant direct</td></tr>
<tr><td>Pseudonymisation</td><td>la référence du dossier est remplacée par un <b>HMAC-SHA256</b> salé ; le sel est fourni hors du code (<code>AUDIT_SALT</code>, gestionnaire de secrets) ; un test vérifie que la référence n'apparaît jamais en clair</td></tr>
<tr><td>Protection dès la conception</td><td>explainer <i>tree_path_dependent</i> : <b>aucune donnée patient dans l'artefact</b> (testé) ; conteneur non privilégié</td></tr>
<tr><td>Limitation de la conservation</td><td>le journal d'audit est séparé ; sa durée de conservation et son accès doivent être fixés par l'établissement (non automatisé ici)</td></tr>
<tr><td>Décision humaine</td><td>avertissement systématique : la décision finale appartient au médecin ; l'outil ne déclenche aucune action automatique</td></tr>
</tbody></table>

Une limite doit être reconnue : le journal conserve les 13 variables cliniques pour permettre le monitoring. Combinées, elles pourraient faciliter une ré-identification ; en production, il faudrait restreindre l'accès au journal, le chiffrer au repos et, si possible, n'en conserver que des agrégats.

## 11.2 Cadre réglementaire

Un logiciel qui fournit une information utilisée pour une décision diagnostique est un **dispositif médical logiciel**. Au Maroc, il relèverait de la **loi n° 84-12** relative aux dispositifs médicaux [20]. Dans l'Union européenne, le règlement **(UE) 2017/745** (MDR) [16] le classerait, selon la règle 11 de l'annexe VIII, au moins en **classe IIa**, voire IIb si une erreur peut entraîner une dégradation grave de l'état de santé — ce qui est plausible pour un diagnostic coronarien manqué. Le **règlement (UE) 2024/1689 sur l'intelligence artificielle** (AI Act) [17] range un tel système, composant d'un dispositif soumis à évaluation par un organisme notifié, parmi les **systèmes à haut risque**, avec des obligations applicables à partir d'août 2027 (calendrier susceptible d'ajustements).

<table class="compact">
<thead><tr><th>Exigence (AI Act / MDR / normes)</th><th>Réponse du projet</th><th>Écart restant</th></tr></thead>
<tbody>
<tr><td>Gestion des risques (AI Act art. 9, ISO 14971)</td><td>gate CI, auto-contrôle, plages cliniques, alertes de dérive</td><td>analyse de risques formelle (AMDEC)</td></tr>
<tr><td>Gouvernance des données (art. 10)</td><td>source, empreinte, règles de qualité, analyse par sexe documentées</td><td>données récentes et représentatives de la population cible</td></tr>
<tr><td>Documentation technique (art. 11)</td><td>README, rapport, MLflow, docstrings</td><td>dossier technique conforme à l'annexe IV</td></tr>
<tr><td>Journalisation (art. 12)</td><td>journal d'audit horodaté, versions et empreintes</td><td>conservation sécurisée et inaltérable</td></tr>
<tr><td>Transparence (art. 13)</td><td>top-3 SHAP, avertissement, <code>/model-info</code></td><td>notice d'utilisation validée</td></tr>
<tr><td>Contrôle humain (art. 14)</td><td>aide à la décision uniquement, niveaux de risque</td><td>étude d'utilisabilité avec des cliniciens</td></tr>
<tr><td>Exactitude et robustesse (art. 15)</td><td>métriques publiées, étude de dérive, monitoring</td><td>validation clinique prospective multicentrique</td></tr>
<tr><td>Surveillance après commercialisation (art. 72)</td><td><code>monitoring.yml</code> hebdomadaire</td><td>procédure de vigilance et de rappel</td></tr>
<tr><td>Cycle de vie logiciel (IEC 62304)</td><td>tests, CI, versions épinglées, traçabilité</td><td>système qualité ISO 13485</td></tr>
</tbody></table>

Côté américain, les principes de **bonnes pratiques d'apprentissage automatique** (GMLP) publiés par la FDA, Santé Canada et la MHRA [21] recommandent notamment un suivi des performances en conditions réelles et une gestion des risques de ré-entraînement ; la notion de **plan de modifications prédéterminé** (PCCP) [22] trouve un équivalent direct dans notre gate : une nouvelle version n'est acceptée que si son raisonnement reste dans l'enveloppe approuvée.

## 11.3 Traçabilité d'audit

La traçabilité est assurée à trois niveaux complémentaires, qui permettent de répondre à la question d'un auditeur : *pourquoi le système a-t-il proposé cette conclusion pour ce patient, ce jour-là ?*

1. **Prédiction** — le journal d'audit relie chaque requête (`request_id`, horodatage UTC) aux versions et empreintes exactes du modèle et de l'explainer, à l'empreinte des entrées et aux 13 contributions SHAP servies ; la route `/audit/{request_id}` restitue l'enregistrement.
2. **Version** — le Model Registry relie chaque version du modèle à son explainer, au run qui les a produits, à l'empreinte des données, au commit du code et aux versions des bibliothèques ; le résultat du gate est archivé dans le run.
3. **Changement** — l'historique git, les exécutions de CI (archivées 30 jours avec leurs artefacts) et l'approbation tracée de la baseline SHAP documentent qui a changé quoi, et selon quels contrôles.

La capacité de **rejouer** une explication passée est vérifiée en continu : le monitoring recalcule les SHAP journalisés avec l'explainer versionné et signale tout écart.

## 11.4 Transparence, équité et place du clinicien

L'explication SHAP n'est pas une explication causale : elle décrit ce que le modèle utilise, pas pourquoi le patient est malade. Les corrélations entre variables (par exemple entre `thal` et `ca`) peuvent répartir le crédit de façon contre-intuitive. Ces limites doivent être expliquées aux utilisateurs pour éviter une **confiance excessive** (biais d'automatisation). Les recommandations de l'OMS sur l'éthique de l'IA en santé [23] — autonomie, sécurité, transparence, responsabilité, équité, durabilité — ont guidé les choix d'interface : le risque est présenté en niveaux, l'élément qui diminue le risque est montré, et l'avertissement est permanent.

# 12. Intégration continue et qualité logicielle

Le workflow `ci.yml` s'exécute à chaque *push* et *pull request* :

<table class="compact">
<thead><tr><th>Job</th><th>Étapes</th></tr></thead>
<tbody>
<tr><td><b>train-validate</b></td><td>installation des dépendances épinglées · lint <code>ruff</code> · <code>python -m src.train</code> · <code>pytest tests/test_shap_consistency.py</code> · <b>gate de classement SHAP</b> (bloquant) · suite complète de 45 tests (rapport JUnit) · trafic simulé + rapport de dérive (<code>--fail-on alert</code>) · déploiement simulé à Long Beach publié dans le résumé · archivage du bundle, des rapports et de la base MLflow</td></tr>
<tr><td><b>docker</b></td><td>construction de l'image · démarrage · attente du <i>healthcheck</i> (auto-contrôle de l'explainer) · appel réel de <code>/predict</code> et vérification de la probabilité et des 3 facteurs</td></tr>
</tbody></table>

<table class="compact">
<thead><tr><th>Fichier de tests</th><th class="num">Tests</th><th>Objet</th></tr></thead>
<tbody>
<tr><td><code>test_shap_consistency.py</code></td><td class="num">11</td><td>cohérence de l'explainer versionné (section 7.3)</td></tr>
<tr><td><code>test_api.py</code></td><td class="num">14</td><td>contrat <code>/predict</code>, concordance avec l'explainer, plages cliniques (422), audit pseudonymisé, lot</td></tr>
<tr><td><code>test_drift.py</code></td><td class="num">11</td><td>PSI (identique, décalé, discret, manquants, significativité), KS, alerte sur dérive de mesure, faible impact d'une variable inutilisée, absence de fausse alerte sur des patients nouveaux</td></tr>
<tr><td><code>test_data_and_gate.py</code></td><td class="num">9</td><td>schéma, règles de qualité, découpage, empreinte, 5 comportements du gate</td></tr>
</tbody></table>

Les 45 tests passent en une trentaine de secondes. Toutes les étapes du job `train-validate` ont été rejouées sur un **clone vierge** du dépôt (sans artefact ni base MLflow préexistants) : lint, entraînement, cohérence, gate, tests, trafic simulé et rapports de dérive passent. Ce rejeu a d'ailleurs révélé que le monitoring alertait à tort sur des patients sans dérive, ce qui a conduit aux corrections du PSI décrites en section 9. Le job `docker` n'a pas pu être rejoué localement (débit réseau insuffisant pour télécharger les dépendances Linux) ; il s'exécutera sur les serveurs de GitHub dès la publication du dépôt.

# 13. Limites et perspectives

**Limites.**

- *Données.* 303 patients collectés entre 1981 et 1988, majoritairement masculins : les performances ne sont pas transposables à une population actuelle.
- *Simulation.* Les chronologies ré-échantillonnent un test de 76 patients ; la variabilité réelle de patients nouveaux serait plus grande, et les seuils calibrés probablement un peu optimistes. Les scénarios, bien que plausibles, restent des hypothèses.
- *Explications.* TreeSHAP *path-dependent* répartit le crédit selon la structure des arbres ; les variables corrélées peuvent se partager les contributions. Les explications ne sont pas causales.
- *Concept.* La dérive de concept est invisible sans labels.
- *Valeurs manquantes.* L'expérience A montre qu'un modèle dont la direction des manquants n'a été apprise que sur un patient devient dangereux là où l'examen n'est pas pratiqué.

**Perspectives.**

1. Entraîner sur un échantillon où la non-réalisation d'examens est représentée, ou refuser la prédiction (« abstention ») quand des examens influents manquent.
2. Ajouter un détecteur multivarié de dérive des explications (classifieur de domaine sur les vecteurs SHAP [12]) et des cartes de contrôle (CUSUM) pour réduire le délai de détection.
3. Surveiller la performance par sous-groupe (sexe, âge) dès l'arrivée des labels.
4. Déployer sur une infrastructure cloud (registre MLflow distant, stockage objet pour les artefacts, journal d'audit chiffré et inaltérable).
5. Évaluer l'utilité des explications auprès de cardiologues.

# 14. Conclusion

Ce projet montre qu'une explication de modèle clinique peut et doit être gérée comme un actif logiciel : versionnée avec son modèle, testée, contrôlée avant chaque mise en production et surveillée ensuite. Cette discipline n'est pas théorique : les tests ont révélé deux défauts réels de la bibliothèque SHAP qui auraient produit des explications erronées ou impossibles à recharger, et le rejeu de la CI sur un clone vierge a révélé que le monitoring initial alertait à tort sur des patients sans dérive — défaut corrigé par un PSI tenant compte de la taille des échantillons et vérifié sur 50 fenêtres sans dérive.

À la question posée, la réponse est un **oui conditionnel**. Pour les dérives qui touchent ce que le modèle utilise réellement — changement de population, d'équipement ou de pratique —, la dérive des explications donne l'alerte avant que la dégradation ne puisse être confirmée par les diagnostics (environ deux mois avec des seuils prudents, davantage avec des seuils plus agressifs), sans fausse alarme, et indique quelles variables sont en cause ; sur des données réelles d'autres hôpitaux, elle a immédiatement signalé l'effondrement du modèle. Elle hiérarchise mieux les alertes que la surveillance des entrées et détecte bien plus que la surveillance des prédictions. Elle reste aveugle à une dérive de concept, et ne précède pas toujours les premières inversions de décisions : il faut continuer à mesurer la sensibilité et la spécificité dès que les labels sont disponibles. Dans un environnement clinique, ces deux surveillances sont complémentaires : l'une prévient, l'autre confirme.

# Références

<div class="refs" markdown="1">

[1] Padmanabhan, K., Lu, M., Feng, D., et al. (2026). Explainable machine learning in healthcare: methods, interpretation, and applications for clinical research. *Journal of the American Medical Informatics Association*, 33(8), 1510–1522.

[2] Pesapane, F., et al. (2026). Explainable Artificial Intelligence in Mammography: A Systematic Review of Methods, Evaluation Practices, and Clinical Readiness. *Diagnostics*, 16(9), 1412.

[3] Yang, et al. (2026). A scoping review of explainable artificial intelligence for medical multimodal data. *npj Digital Medicine*.

[4] Silva, G. F. dos S., et al. (2025). Strategies for detecting and mitigating dataset shift in machine learning for health predictions: A systematic review. *Journal of Biomedical Informatics*, 104902.

[5] Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems 30 (NeurIPS)*.

[6] Lundberg, S. M., Erion, G., Chen, H., et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2, 56–67.

[7] Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD Conference*, 785–794.

[8] Detrano, R., Janosi, A., Steinbrunn, W., et al. (1989). International application of a new probability algorithm for the diagnosis of coronary artery disease. *American Journal of Cardiology*, 64(5), 304–310.

[9] Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). Heart Disease [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X

[10] Finlayson, S. G., Subbaswamy, A., Singh, K., et al. (2021). The clinician and dataset shift in artificial intelligence. *New England Journal of Medicine*, 385, 283–286.

[11] Rabanser, S., Günnemann, S., & Lipton, Z. C. (2019). Failing loudly: An empirical study of methods for detecting dataset shift. *Advances in Neural Information Processing Systems 32 (NeurIPS)*.

[12] Mougan, C., Broelemann, K., Kasneci, G., Tiropanis, T., & Staab, S. (2023). Explanation shift: How did the distribution shift impact the model? *arXiv preprint*.

[13] Yurdakul, B. (2018). *Statistical properties of population stability index*. Thèse de doctorat, Western Michigan University.

[14] Sculley, D., Holt, G., Golovin, D., et al. (2015). Hidden technical debt in machine learning systems. *Advances in Neural Information Processing Systems 28 (NeurIPS)*.

[15] Siddiqi, N. (2006). *Credit Risk Scorecards: Developing and Implementing Intelligent Credit Scoring*. Wiley.

[16] Règlement (UE) 2017/745 du Parlement européen et du Conseil du 5 avril 2017 relatif aux dispositifs médicaux (MDR).

[17] Règlement (UE) 2024/1689 du Parlement européen et du Conseil du 13 juin 2024 établissant des règles harmonisées concernant l'intelligence artificielle (AI Act).

[18] Règlement (UE) 2016/679 du 27 avril 2016 relatif à la protection des données à caractère personnel (RGPD).

[19] Loi n° 09-08 du 18 février 2009 relative à la protection des personnes physiques à l'égard du traitement des données à caractère personnel (Royaume du Maroc).

[20] Loi n° 84-12 relative aux dispositifs médicaux (Royaume du Maroc).

[21] U.S. FDA, Health Canada, MHRA (2021). *Good Machine Learning Practice for Medical Device Development: Guiding Principles*.

[22] U.S. FDA (2024). *Marketing Submission Recommendations for a Predetermined Change Control Plan for Artificial Intelligence-Enabled Device Software Functions*. Final guidance.

[23] World Health Organization (2021). *Ethics and governance of artificial intelligence for health*. Genève : OMS.

[24] Molnar, C. (2022). *Interpretable Machine Learning* (2ᵉ éd.).

[25] Kreuzberger, D., Kühl, N., & Hirschl, S. (2023). Machine Learning Operations (MLOps): Overview, definition, and architecture. *IEEE Access*, 11, 31866–31879.

[26] Zaharia, M., Chen, A., Davidson, A., et al. (2018). Accelerating the machine learning lifecycle with MLflow. *IEEE Data Engineering Bulletin*, 41(4), 39–45.

[27] Massey, F. J. (1951). The Kolmogorov-Smirnov test for goodness of fit. *Journal of the American Statistical Association*, 46(253), 68–78.

</div>

# Annexes

## A. Reproduire l'ensemble des résultats

```bash
pip install -r requirements.txt
python -m src.train                                  # modèle, explainer, MLflow, figures, bundle
pytest -v                                            # 45 tests
python -m src.shap_gate                              # contrôle de classement SHAP
python monitoring/drift_report.py --site va          # rapport de dérive (Long Beach)
python monitoring/explanation_drift_study.py         # étude complète (~11 min)
mlflow ui --backend-store-uri sqlite:///mlflow.db    # exploration des runs et du registre
pip install -r docs/requirements-docs.txt && python docs/build_docs.py   # ce rapport et la présentation
```

## B. Structure du dépôt

```
heart-xai-mlops/
├── src/
│   ├── config.py           # chemins, schéma clinique, hyperparamètres, seuils
│   ├── data.py             # chargement UCI, qualité, découpage, empreinte
│   ├── explain.py          # PersistentTreeExplainer, top-k, additivité, plausibilité
│   ├── train.py            # entraînement + MLflow + registre + export du bundle
│   ├── shap_gate.py        # contrôle de classement SHAP (CI)
│   ├── app.py              # API FastAPI + audit
│   ├── viz.py              # charte graphique des figures
│   └── static/index.html   # interface web
├── tests/                  # 45 tests (cohérence SHAP, API, dérive, données, gate)
├── monitoring/
│   ├── drift_report.py     # PSI + KS des SHAP, Evidently, rejeu de l'explainer
│   ├── simulate_traffic.py # trafic clinique simulé vers l'API
│   ├── explanation_drift_study.py
│   ├── baseline/shap_baseline.json
│   └── reports/study/      # résultats et figures de l'étude
├── .github/workflows/      # ci.yml, monitoring.yml
├── data/raw/               # 4 fichiers UCI versionnés
├── docs/                   # rapport, présentation, figures, build_docs.py
├── Dockerfile, docker-compose.yml, requirements.txt, pyproject.toml, README.md
```

## C. Paramètres de l'étude

<table class="compact">
<thead><tr><th>Paramètre</th><th>Valeur</th><th>Paramètre</th><th>Valeur</th></tr></thead>
<tbody>
<tr><td>Horizon</td><td>12 mois</td><td>Découpages × répétitions</td><td>10 × 5 (50 trajectoires / scénario)</td></tr>
<tr><td>Début de la dérive</td><td>mois 4 (rampe linéaire)</td><td>Lots sans dérive (calibration)</td><td>200 par découpage</td></tr>
<tr><td>Taille des lots</td><td>150 patients / mois</td><td>Seuil d'alarme</td><td>quantile 99 % sans dérive (double bootstrap)</td></tr>
<tr><td>Délai des labels</td><td>3 mois</td><td>Persistance</td><td>2 mois consécutifs</td></tr>
<tr><td>Seuils médians calibrés</td><td colspan="3">score SHAP 0,112 · PSI max. variables 0,599 · PSI prédictions 0,455 · Brier 0,177 · sensibilité 0,646 · spécificité 0,768 (double bootstrap)</td></tr>
</tbody></table>
