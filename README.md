# GiftLine – Projet Data Mining
Douae Zouizine | EMSI Tanger | 5IIR DDSIT | Prof. H. Badir | 2026–2027

## Voie A : exécution Python
Les données originales (CSV fourni) se trouvent dans `data/online_retail.csv`.
Dans PowerShell, depuis le dossier extrait :
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe analyse.py
.\.venv\Scripts\python.exe -m jupyter notebook Projet_DataMining_Retail.ipynb
```
Le notebook joint contient les résultats des huit cellules de calcul déjà exécutées. `analyse.py` reproduit les résultats ; `resultats/` contient les CSV, graphiques, scores et le tableau de bord. Ne pas utiliser les données après le 01/09/2011 dans les caractéristiques.

## Voie B : réalisée dans Orange
Installer Orange Data Mining (https://orangedatamining.com/download/). Les deux fichiers `orange/train.tab` et `orange/test.tab` contiennent exactement le split Python, standardisé sur le train, avec la cible Retour (discrète). Les deux modèles ont été évalués le 20/12/2026 sur le test indépendant. Le workflow `orange/Workflow_Retail_Douae.ows` a été enregistré sur le PC ; les captures sont dans `orange/captures/`.
1. Ouvrir Orange, créer deux widgets File, charger train.tab et test.tab ; glisser deux Select Columns, relier File -> Select Columns, vérifier Retour comme Target, toutes les autres colonnes en Features.
2. Ajouter Test & Score. Relier Select Columns train -> Data et Select Columns test -> Test Data. Sélectionner Test on test data.
3. Ajouter Tree (profondeur 3, minimum 20 par feuille si disponible), kNN (31 voisins, Euclidean, Uniform), relier leurs sorties Learner vers Test & Score. Les hyperparamètres de l'arbre et l'équilibrage ne sont pas forcément identiques à sklearn ; comparer les résultats observés sans les supposer égaux.
4. Relier Test & Score à Confusion Matrix et ROC Analysis. Choisir Non-retour comme classe cible dans les vues si disponible. Capturer le workflow et les scores, enregistrer le .ows dans orange/ (Ctrl+S). Vérifier la réouverture.
5. Pour compléter la reproduction de préparation, ajouter une branche File sur data/online_retail.csv, puis Select Rows : Quantity > 0, UnitPrice > 0, InvoiceNo ne commence pas par C, puis Feature Constructor pour Montant = Quantity * UnitPrice. Les agrégations RFM, dédoublonnage, codes techniques et split sont effectués en Python ; le rapport doit signaler les étapes Orange effectivement réalisées.
6. Comparer CA, rappel, F1 et AUC aux résultats Python (classe Non-retour). Résultats observés : Tree (CA 0,681 ; précision 0,631 ; rappel 0,546 ; F1 0,586 ; AUC 0,730), kNN (CA 0,678 ; précision 0,600 ; rappel 0,656 ; F1 0,627 ; AUC 0,733). KNN concorde avec Python. Le rappel Tree Python est supérieur (0,851), notamment en raison de l'équilibrage des classes et des réglages. La préparation complète du CSV brut dans Orange n'a pas été réalisée ; les caractéristiques sont préparées en Python.

## Résultats Python exécutés
- 541 909 lignes brutes ; 522 504 lignes nettoyées.
- 23 règles France (support 5 %, confiance 60 %, lift > 1) ; règles par segment (support 3 %, confiance 50 %).
- k=2, silhouette 0,446 sur train ; 3 314 clients dans la cohorte historique.
- Arbre : rappel non-retour 85,1 %, F1 0,655, AUC 0,720.
- KNN : exactitude 67,8 %, rappel non-retour 65,6 %, F1 0,627, AUC 0,733.
- Baseline majoritaire : exactitude 58,8 %, rappel non-retour 0 %.
- Les scores de relance sont limités au test (995 clients). Pas de promesse de hausse des ventes sans test A/B.

## Livrables
Rapport CRISP-DM (avec plan d'action), notebook exécuté, code Python, données, graphiques, fichiers pour Orange. Le workflow .ows enregistré sur le poste doit être conservé avec les fichiers train.tab et test.tab lors du push.

![Workflow Orange](orange/captures/01-workflow.webp)

![Scores Orange](orange/captures/02-scores-non-retour.webp)
