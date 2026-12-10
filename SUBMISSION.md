# Checklist de rendu — équipe elevate (VeriClaim)

Branche `BRANCH_elevate` · rapport PDF : [report/VeriClaim-Rapport-Elevate.pdf](report/VeriClaim-Rapport-Elevate.pdf)

## A remettre

- [x] depot lisible avec instructions d'installation ; → [README.md](README.md) sections 1–2 (installation, commandes, interface)
- [x] prototype executable sur au moins un dossier complet ; → `python -m vericlaim run data/synthetic-dataset/claims.json` (4 cas, hors ligne, sans clé API) et `streamlit run app.py` ; démo en ligne sans installation : https://hackshield-graduate-hackathon-2026-data-ai-challenge-aw4hpuxcy.streamlit.app/
- [x] schema ou contrat de l'EvidenceStore ; → [contracts/evidence-store.schema.json](contracts/evidence-store.schema.json), plus [claim.schema.json](contracts/claim.schema.json) et [decision.schema.json](contracts/decision.schema.json) exportés des modèles Pydantic (`scripts/export_schemas.py`), vérifiés par les tests et modèles Pydantic [vericlaim/models.py](vericlaim/models.py) ; un exemple par dossier dans `results/runs/<claim_id>/evidence-store.json`
- [x] au moins une decision avec citations verifiables ; → [results/example-decision.json](results/example-decision.json), validateur [vericlaim/citations.py](vericlaim/citations.py)
- [x] score de fraude et explication des signaux ; → [vericlaim/fraud.py](vericlaim/fraud.py), CLM-SYN-003 (score 0,95, 4 signaux pondérés et cités) ; rapport section 10
- [x] cas d'erreur ou de revue humaine ; → CLM-SYN-002 (devis manquant), 49 cas perturbés (fichier manquant, illisible, corrompu…), page « Revue humaine »
- [x] evaluation avec protocole et chiffres ; → `python scripts/evaluate.py`, [results/metrics.md](results/metrics.md), rapport sections 7 à 11 ; held-out indépendant 77,8 % au premier passage
- [x] limites, cout, latence et risques ; → rapport section 12, README section 8
- [ ] presentation de 5 a 8 minutes ; → à présenter en soutenance (déroulé ci-dessous)
- [x] aucune donnee personnelle ni secret dans le depot. → `.env`, jeux Kaggle et journal de revue exclus par `.gitignore` ; seules les adresses de l'équipe figurent dans le rapport, comme demandé

## Format de demonstration

1. Presenter le dossier entrant. → page « Analyse de sinistre », CLM-SYN-003 : formulaire, devis, photo, police.
2. Montrer les sorties des specialistes. → tuiles « Preuves analysées » (formulaire, contrat, devis, image) et « Analyse visuelle ».
3. Montrer l'EvidenceStore et les identifiants de preuves. → page « Audit & Traçabilité », onglet « EvidenceStore complet ».
4. Afficher la decision, les citations et le score de fraude. → carte décision + règle D5, jauge 95/100 avec signaux, clauses C-01 et C-04, « Validation des citations : Acceptée ».
5. Executer un cas degrade et expliquer le comportement attendu. → jeu perturbé, CLM-PRT-031 (image corrompue) : erreur gérée, revue humaine, conforme au label ; ou dépôt d'un sinistre sans devis sur « Nouveau sinistre ».

## Questions de soutenance

- **Quelle partie est deterministe et quelle partie est probabiliste ?**
  Tout est déterministe (ingestion, agents formulaire / devis / contrat avec BM25, 9 contrôles de cohérence, score de
  fraude à poids fixes, arbitre D1–D7, validateur de citations), sauf la lecture des vraies photos par le modèle de vision
  (Kimi K3.1 Pro via NVIDIA, ou Claude). Ses réponses sont mises en cache par empreinte SHA-256 de l'image, donc rejouées
  à l'identique ; sans modèle, l'image est lue par le lecteur d'annotations SVG ou le dossier part en revue humaine.
- **Comment empechez-vous l'arbitre d'utiliser une piece brute ?**
  `arbiter.decide()` ne reçoit qu'une copie détachée de l'EvidenceStore (`pipeline.py`) : ni chemin de fichier, ni
  dossier brut. Tests : `test_arbiter_signature_is_blind` et `test_blind_arbiter_same_decision_without_raw_files`
  (même décision après suppression des fichiers).
- **Comment detectez-vous une citation inventee ?**
  Validateur à 3 niveaux (`citations.py`) : existence de chaque preuve et clause citée, couverture de chaque référence
  `[ev-…]` de l'explication, et support (preuves exigées par la règle, montant recalculable). Tout échec rejette la
  décision et l'envoie en revue humaine, sans correction silencieuse. Tests `test_invented_citation_rejected`,
  `test_invented_clause_rejected` ; 0 % de citations invalides sur les 71 dossiers.
- **Quels cas doivent obligatoirement etre transmis a un humain ?**
  Police inconnue ou dossier invalide, pièce manquante, illisible ou corrompue, photo réelle sans modèle de vision disponible,
  contradiction entre sources, signaux de fraude au-dessus du seuil (revue fraude), confiance inférieure à 0,7.
  Le système ne refuse jamais un dossier pour fraude : il le transmet.
- **Qu'avez-vous mesure, et quelles erreurs restent non mesurees ?**
  Mesuré : exactitude décision + orientation (100 % fourni et perturbé, **77,8 % held-out au premier passage**),
  rappel des clauses, taux de revue, citations invalides (0 %), fraude P/R/F1, latence, coût ; modèle de fraude sur
  15 420 vrais sinistres Kaggle (ROC-AUC 0,763, et 0,762 sans attributs personnels) ; agent vision sur 100 vraies
  photos VehiDE. Non mesuré : fausses alertes de la vision sur des véhicules intacts, performance sur de vrais dossiers
  d'assureur, devis scannés (OCR). Le jeu perturbé est partiellement circulaire (mêmes auteurs pour règles et labels).
