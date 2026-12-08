# Notes d'orateur (≈ 15 minutes, binôme)

Répartition suggérée : Majd SAIDI présente les diapositives 1 à 9 (problème, données, architecture, modèle,
explicabilité, explainer) ; Malak DRISSI présente les diapositives 10 à 19 (tests, CI, monitoring, expériences,
résultats, conformité, conclusion). À adapter librement.

## 1
(Majd) Bonjour. Nous allons vous présenter un pipeline MLOps explicable pour prédire le risque de maladie coronarienne. L'enjeu n'est pas d'obtenir la meilleure AUC, mais de répondre à une question : quand un modèle clinique change d'avis, peut-on le voir venir en surveillant ses explications ?

## 2
Le point de départ est un décalage temporel. Une explication SHAP est disponible immédiatement, à chaque prédiction. Le diagnostic de référence, lui, arrive des mois plus tard. Si la distribution des explications change avant que la performance ne soit mesurable, elle peut servir d'alerte précoce. Cela implique de traiter l'explainer comme un actif MLOps à part entière.

## 3
Tous les livrables demandés sont là : train.py, app.py, le test de cohérence SHAP, la CI avec contrôle de classement, le rapport de dérive PSI et KS, le README. En plus : 45 tests, deux workflows, une interface web et une étude expérimentale sur quatre hôpitaux.

## 4
Les données viennent du jeu UCI Heart Disease. Cleveland, 303 patients, sert à l'entraînement. Les trois autres hôpitaux servent de terrain de déploiement réel. Regardez la colonne de droite : la fluoroscopie et le thallium, les deux examens les plus informatifs, ne sont presque jamais réalisés ailleurs qu'à Cleveland. C'est une dérive réelle, pas une simulation.

## 5
L'architecture suit huit étapes : données versionnées, entraînement, MLflow où modèle et explainer sont enregistrés ensemble, gate SHAP en CI, API FastAPI dans Docker, journal d'audit, monitoring de dérive, et automatisation GitHub Actions. Une alerte de dérive déclenche une revue, puis un ré-entraînement dont la nouvelle version ne devient champion qu'après les contrôles.

## 6
Le modèle est un XGBoost volontairement simple : 200 arbres de profondeur 3. AUC de 0,929 sur le test, 0,891 en validation croisée, sensibilité 0,83, spécificité 0,85. L'analyse par sexe montre une sensibilité plus faible chez les femmes ; l'effectif est trop petit pour conclure, mais l'écart est signalé et suivi.

## 7
Les explications globales sont cliniquement plausibles : nombre de vaisseaux atteints, type de douleur thoracique et thallium. Le sens des effets est vérifié automatiquement par corrélation, et ce contrôle fait partie du gate CI : un modèle plus performant mais au raisonnement implausible serait refusé.

## 8
Chaque appel à /predict renvoie la probabilité et les trois facteurs SHAP, avec leur valeur clinique lisible. Ici, 95 % de risque, porté par trois vaisseaux atteints et une douleur asymptomatique ; le thallium normal diminue le risque, et le médecin le voit. Les entrées sont validées par plages cliniques et un avertissement rappelle que l'outil n'est pas certifié.

## 9
C'est le cœur du projet. L'explainer est versionné avec le flavor mlflow.shap, lié à son modèle par des tags ; il est testé par onze tests ; contrôlé, puisque l'API refuse de démarrer s'il ne reproduit pas ses SHAP de référence ; et surveillé en production, y compris par rejeu sur le journal d'audit.

## 10
(Malak) Ces tests ont prouvé leur utilité. Ils ont révélé deux défauts réels de la bibliothèque SHAP : un explainer impossible à recharger, et une valeur de base fausse après rechargement. Nous avons écrit une classe PersistentTreeExplainer qui corrige les deux et embarque son code dans l'artefact MLflow. Sans ces tests, ces erreurs auraient atteint la production.

## 11
En CI, chaque push entraîne le modèle, vérifie la cohérence de l'explainer puis passe le gate : même top-3 que la baseline approuvée, accord de classement, sexe hors du top-3, sens clinique et additivité. Un second job construit l'image Docker et appelle réellement l'API. Un workflow hebdomadaire exécute le monitoring.

## 12
Le monitoring compare la distribution des SHAP de production à celle de la référence. Le PSI est adapté aux petits échantillons cliniques : résolution minimale, valeur manquante comme classe, et surtout correction du biais — avec 76 patients, un PSI de 0,2 est attendu sans aucune dérive. Le KS confirme chaque dérive. Le score agrégé pondère par l'importance. Ce réglage vient d'un échec utile : en rejouant la CI sur un clone vierge, la première version alertait sur des patients sans dérive ; la version finale ne donne aucune alerte sur 50 fenêtres sans dérive.

## 13
Première expérience, sur données réelles. À Long Beach, le modèle déclare 100 % des patients malades : spécificité nulle. Sans aucun label, le monitoring SHAP lève une alerte sur les trois sites et désigne la cause : quand ca et thal manquent, XGBoost suit une direction par défaut apprise sur un seul patient, qui pousse vers malade.

## 14
Deuxième expérience : 200 trajectoires simulées de 12 mois, quatre scénarios. En haut les signaux sans label, en bas la sensibilité et la spécificité. On voit la dérive SHAP monter avant que la performance ne se dégrade, sauf pour la dérive de concept où rien ne bouge en haut.

## 15
En chiffres, avec des seuils prudents : environ 2 mois d'avance sur la confirmation par les diagnostics, et jusqu'à 5 mois avec des seuils plus agressifs mais moins spécifiques ; zéro fausse alarme avant la dérive. En dérive de mesure, le monitoring SHAP détecte 92 % des trajectoires, contre 54 % pour les variables brutes et 2 % pour les prédictions. Pour une variable peu utilisée, le score SHAP reste sous son seuil alors que les variables brutes sont en alerte forte. Et la dérive de concept est invisible sans label.

## 16
La réponse est donc oui, mais sous conditions et avec une avance modeste. La dérive des explications prévient sans label, elle hiérarchise mieux que les autres signaux, mais elle ne suffit pas seule : elle ne voit pas la dérive de concept, et en dérive progressive elle confirme les premiers changements d'avis plus qu'elle ne les précède. Il faut donc garder un suivi de la sensibilité et de la spécificité. L'une prévient, l'autre confirme.

## 17
Côté conformité : confidentialité selon la loi 09-08 et le RGPD, avec pseudonymisation HMAC et aucun patient dans l'explainer ; réglementation : ce serait un dispositif médical et un système d'IA à haut risque ; traçabilité : chaque décision peut être rejouée avec les versions exactes du modèle et de l'explainer.

## 18
Les limites sont réelles : données anciennes et petites, chronologies simulées, explications non causales. Les perspectives : l'abstention quand un examen influent manque, des détecteurs multivariés, et à terme une validation clinique.

## 19
Merci de votre attention. Le projet démarre en trois commandes et tous les livrables sont fournis. Nous sommes prêts à répondre à vos questions.
