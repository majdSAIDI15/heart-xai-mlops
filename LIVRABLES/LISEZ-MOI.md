# Livrables — Pipeline MLOps explicable pour la prédiction du risque cardiaque

Mini-projet du module *MLOps et Cloud Computing* — ENSAM Rabat, filière INDIA, A.U. 2026/2027 — Pr. El Qadi.
Réalisé par **Majd SAIDI** et **Malak DRISSI**.

| Fichier | Contenu |
|---|---|
| `1_Rapport_MLOps_XAI_Risque_Cardiaque.pdf` | Rapport complet (39 pages) : données, modèle, explicabilité, l'explainer comme actif MLOps, API, monitoring, étude de dérive, conformité médicale, références |
| `2_Presentation_MLOps_XAI_Risque_Cardiaque.pdf` | Présentation de soutenance (19 diapositives, 16:9) |
| `2_Presentation_MLOps_XAI_Risque_Cardiaque.pptx` | Même présentation au format PowerPoint, **avec notes d'orateur** (~15 min) |
| `3_Code_source_heart-xai-mlops.zip` | Dépôt complet : `src/`, `tests/`, `monitoring/`, `.github/workflows/`, `README.md`, Docker, données |

Le dépôt de code complet (avec son historique git) se trouve aussi dans `../heart-xai-mlops/`.

## Lancer le projet (3 commandes, Python 3.10)

```bash
pip install -r requirements.txt
python -m src.train
uvicorn src.app:app --reload        # puis ouvrir http://127.0.0.1:8000
```

## Publier le dépôt sur GitHub (à faire par vous)

Le dépôt git local est prêt (commits faits). Pour le publier et déclencher la CI GitHub Actions :

```bash
cd heart-xai-mlops
gh repo create heart-xai-mlops --private --source . --remote origin --push
# ou, sans gh : créer le dépôt vide sur github.com puis
git remote add origin https://github.com/<votre-compte>/heart-xai-mlops.git
git push -u origin main
```

Le badge CI du README pointe vers `github.com/majdSAIDI15/heart-xai-mlops` ; adaptez-le si vous choisissez un autre nom.
Pour le partager avec l'enseignant : *Settings → Collaborators* (dépôt privé) ou passer le dépôt en public.

## À vérifier avant l'envoi

- **Auteurs** : Majd SAIDI et Malak DRISSI figurent sur la couverture du rapport, la présentation, le README et la
  licence. Pour toute retouche, modifier `docs/rapport/template.html` ou `docs/presentation/slides.html` puis
  régénérer : `pip install -r docs/requirements-docs.txt && python docs/build_docs.py`.
- **Soutenance à deux** : les notes d'orateur du PPTX proposent une répartition (Majd : diapositives 1 à 9 ;
  Malak : 10 à 19), à adapter librement.
- **Baseline SHAP** : elle a été générée automatiquement et porte la mention « revue humaine à faire ». Après avoir
  relu le résumé SHAP (`artifacts/reference/shap_global_importance.json`), approuvez-la en votre nom :
  `python -m src.shap_gate --update-baseline --approved-by "Votre Nom"`.
