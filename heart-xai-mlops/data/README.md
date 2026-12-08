# Données

Fichiers `processed.*.data` du jeu **UCI Heart Disease** (Janosi, Steinbrunn, Pfisterer & Detrano, 1988),
licence CC BY 4.0 — https://archive.ics.uci.edu/dataset/45/heart+disease

| Fichier | Site | Patients | Rôle dans le projet |
|---|---|---|---|
| `processed.cleveland.data` | Cleveland Clinic Foundation (USA) | 303 | entraînement + fenêtre de référence |
| `processed.hungarian.data` | Hungarian Institute of Cardiology, Budapest | 294 | site de déploiement (dérive réelle) |
| `processed.switzerland.data` | University Hospitals Zurich & Basel | 123 | site de déploiement (dérive réelle) |
| `processed.va.data` | VA Medical Center, Long Beach (USA) | 200 | site de déploiement (dérive réelle) |

Les fichiers sont versionnés dans le dépôt (quelques Ko) pour garantir la reproductibilité
hors-ligne ; leur empreinte SHA-256 est tracée dans chaque run MLflow (`data.sha256`).
Ils ne contiennent **aucune donnée directement identifiante** (pas de nom ni de numéro de dossier :
ces attributs ont été retirés par les donateurs).

Codage : `?` = valeur manquante ; `num` ∈ {0..4} → cible binaire `target = (num > 0)`.
Les valeurs physiologiquement impossibles (`chol = 0`, `trestbps = 0`, codage « non mesuré »
de certains sites) sont converties en valeurs manquantes par `src/data.py`.
