# Guide de lecture des résultats

Ce document décrit les sorties produites par `run_experiments.py` et `plot_results.py`, comment lire les figures et quelles conclusions descriptives on peut tirer des résultats actuellement enregistrés.

## Périmètre de l'expérience

Le classifieur prédit quatre classes : `Business`, `Sci/Tech`, `Sports` et `World`. La classe ambiguë n'est pas incluse. Le même pipeline TF-IDF + régression logistique est entraîné sur chacun des 75 jeux CSV : 30 jeux contrôle, 20 jeux exp1 et 25 jeux exp2. Chaque condition possède cinq seeds.

La validation fixe contient 2 000 articles, soit 500 par classe. Le test fixe contient 7 600 articles, soit 1 900 par classe. Ces deux fichiers sont partagés par tous les entraînements.

Tous les jeux utilisent le même pipeline : TF-IDF sur unigrammes et bigrammes, texte mis en minuscules, accents supprimés, pondération sublinéaire (`sublinear_tf=True`), puis régression logistique (`max_iter=2000`). Les mêmes paramètres sont appliqués à chaque condition; aucun réglage n'est fait séparément sur le test.

| Groupe | Conditions d'entraînement | Vrais articles par classe |
|---|---|---:|
| Contrôle | 50, 75, 100, 125, 250 et 500 vrais par classe | 50 à 500 |
| Exp1 | simple, definition, detaille et detail_varie; 10 % vrais, 90 % générés | 50 |
| Exp2 | 90/10, 85/15, 80/20, 75/25 et 50/50 générés/vrais | 50, 75, 100, 125 et 250 |

Le contrôle sert à répondre à la question : « Avec le même nombre de vrais articles par classe, que vaut un entraînement composé uniquement d'articles vrais par rapport à celui qui complète ces vrais exemples avec des articles générés ? » Les comparaisons sont donc appariées par nombre de vrais articles **dans chaque classe**, et non par taille totale du jeu d'entraînement.

## Fichiers de résultats

- `resultats/metriques.csv` contient les scores de chaque jeu d'entraînement, pour validation et test.
- `resultats/metriques_moyennes.csv` contient moyenne et écart-type des scores sur les cinq seeds de chaque condition.
- `resultats/comparaison_controle.csv` contient les scores moyens de chaque condition exp1/exp2, ceux du contrôle correspondant et leur différence.
- `resultats/metriques_par_classe.csv` contient précision, rappel, F1 et support de chaque classe pour chaque seed.
- `resultats/matrices_confusion.csv` contient les effectifs réels et prédits pour chaque seed et chaque classe.

Dans les tableaux, les scores vont de 0 à 1. Une différence de `0.01` correspond à un point de pourcentage (pp) pour l'accuracy ou le F1. La colonne `n_vrais_par_classe` permet de vérifier que la comparaison utilise le contrôle prévu.

## Lire les métriques

- **Accuracy** : proportion de tous les articles correctement classés.
- **F1 macro** : moyenne du F1 des quatre classes, chaque classe ayant le même poids. C'est le score principal pour comparer les classes sans laisser la taille d'une classe dominer.
- **F1 pondéré** : moyenne du F1 pondérée par le nombre d'articles de chaque classe.
- **Kappa de Cohen** : accord entre prédictions et vérité terrain, corrigé de l'accord attendu par hasard. Plus il est proche de 1, meilleur est l'accord; une valeur proche de 0 indique un accord proche du hasard.
- **Précision par classe** : parmi les articles prédits dans une classe, proportion qui appartient vraiment à cette classe.
- **Rappel par classe** : parmi les articles d'une classe réelle, proportion retrouvée par le modèle.
- **Support** : nombre d'articles réels de la classe évaluée.

Les jeux fixes ont le même support par classe (500 en validation, 1 900 en test), ce qui explique que F1 macro et F1 pondéré soient pratiquement identiques dans les résultats présents.

## Graphiques

Les graphiques mis à jour se trouvent dans `resultats/graphes_par_experience/`.

### Vue séparée par expérience

Chaque sous-dossier `controle/`, `exp1_prompt/` et `exp2_ratio/` présente uniquement les conditions de ce groupe.

- `scores_validation.png` et `scores_test.png` montrent quatre panneaux : accuracy, F1 macro, F1 pondéré et kappa. Chaque point est la moyenne des cinq seeds; les barres verticales représentent un écart-type entre seeds.
- `f1_par_classe_validation.png` et `f1_par_classe_test.png` sont des cartes de chaleur. Une ligne correspond à une condition et une colonne à une classe. Les nombres sont les F1 moyens sur les seeds; une valeur plus élevée signifie un meilleur équilibre précision/rappel pour cette classe.
- `matrices_confusion_validation.png` et `matrices_confusion_test.png` affichent une matrice par condition, moyennée sur les cinq seeds puis normalisée par classe réelle. Les lignes sont les classes réelles, les colonnes les classes prédites. La diagonale correspond aux bonnes prédictions; les cases hors diagonale montrent quelles classes sont confondues. Les pourcentages d'une ligne totalisent environ 100 %.

### Comparaisons avec le contrôle

Les graphiques dédiés se trouvent dans `resultats/graphes_par_experience/comparaisons/`.

- `exp1_avec_controle/scores_validation.png` et `scores_test.png` comparent les quatre prompts à la moyenne du contrôle de 50 vrais articles par classe. La ligne horizontale en pointillés est le contrôle; les points sont les moyennes exp1 et leurs barres indiquent l'écart-type des seeds.
- `exp2_avec_controle/scores_validation.png` et `scores_test.png` montrent, pour chaque ratio, deux séries : le score exp2 et celui du contrôle au même nombre de vrais par classe. Les ratios sont présentés de 90/10 (50 vrais/classe) à 50/50 (250 vrais/classe).
- `ecarts_validation.png` et `ecarts_test.png` donnent directement `score de la condition - score du contrôle apparié`. Une valeur positive favorise la condition exp1/exp2, une valeur négative favorise le contrôle, et zéro signifie que les moyennes sont égales. Les barres de ces figures sont des erreurs-types indépendantes des deux moyennes; elles ne sont pas des intervalles de confiance ni un test de significativité.

## Résumé descriptif du test

Les valeurs ci-dessous sont les moyennes sur cinq seeds. `Delta` est la différence avec le contrôle ayant le même nombre de vrais articles par classe.

### Contrôle

| Vrais par classe | Accuracy | F1 macro | Kappa |
|---:|---:|---:|---:|
| 50 | 72.8 % | 72.6 % | 0.637 |
| 75 | 76.6 % | 76.5 % | 0.688 |
| 100 | 78.7 % | 78.5 % | 0.716 |
| 125 | 80.1 % | 79.9 % | 0.734 |
| 250 | 83.0 % | 82.9 % | 0.773 |
| 500 | 84.8 % | 84.7 % | 0.797 |

Le contrôle montre une hausse régulière des scores quand le nombre d'exemples véritables augmente. C'est la courbe de référence pour quantifier le coût d'un petit jeu d'entraînement.

### Expérience 1 : détails du prompt

Toutes les conditions ont 50 vrais articles par classe et sont comparées au contrôle 50, dont l'accuracy de test moyenne est 72.8 %, le F1 macro 72.6 % et le kappa 0.637.

| Prompt | Accuracy | F1 macro | Kappa | Delta accuracy | Delta F1 macro | Delta kappa |
|---|---:|---:|---:|---:|---:|---:|
| simple | 66.3 % | 66.1 % | 0.550 | -6.5 pp | -6.6 pp | -0.087 |
| definition | 72.3 % | 71.7 % | 0.631 | -0.5 pp | -1.0 pp | -0.007 |
| detaille | 67.3 % | 67.1 % | 0.564 | -5.5 pp | -5.6 pp | -0.074 |
| detail_varie | 76.1 % | 75.9 % | 0.682 | +3.3 pp | +3.3 pp | +0.044 |

Dans les résultats actuels, `detail_varie` est le seul prompt exp1 qui dépasse le contrôle correspondant sur le test. `definition` est proche du contrôle; `simple` et `detaille` sont nettement en dessous. Cela suggère que la manière de générer les articles compte, mais ces moyennes seules ne prouvent pas que les écarts sont statistiquement significatifs.

### Expérience 2 : proportion vrai/généré

Chaque ratio est comparé au contrôle ayant exactement le même nombre de vrais articles par classe.

| Ratio généré/vrai | Vrais par classe | Accuracy | F1 macro | Kappa | Delta accuracy | Delta F1 macro | Delta kappa |
|---|---:|---:|---:|---:|---:|---:|---:|
| 90/10 | 50 | 76.1 % | 75.9 % | 0.682 | +3.3 pp | +3.3 pp | +0.044 |
| 85/15 | 75 | 77.8 % | 77.5 % | 0.703 | +1.1 pp | +1.1 pp | +0.015 |
| 80/20 | 100 | 79.0 % | 78.8 % | 0.719 | +0.2 pp | +0.2 pp | +0.003 |
| 75/25 | 125 | 79.8 % | 79.6 % | 0.730 | -0.3 pp | -0.3 pp | -0.004 |
| 50/50 | 250 | 82.5 % | 82.4 % | 0.767 | -0.5 pp | -0.5 pp | -0.006 |

Sur le test, les conditions 90/10 et 85/15 (les plus fortes proportions d'articles générés) dépassent le contrôle associé; 80/20 est presque au même niveau. Pour 75/25 et 50/50, les moyennes sont légèrement sous le contrôle apparié. Dans ces résultats, le gain relatif au contrôle est plus grand lorsque la proportion générée est élevée, mais les écarts doivent rester descriptifs tant qu'ils ne sont pas confirmés par une analyse statistique dédiée.

## Méthode d'analyse recommandée

1. Utiliser principalement les figures et tableaux de **test** pour le bilan final, et ceux de **validation** pour suivre les conditions ou choisir une configuration. Le test est réutilisé pour mesurer toutes les conditions; choisir le meilleur prompt en fonction du test puis annoncer son score comme une estimation finale introduirait un biais de sélection.
2. Pour toute comparaison exp1/exp2, prendre le contrôle au même effectif vrai par classe. Ne pas comparer directement, par exemple, exp2 50/50 à contrôle 50 : le contrôle pertinent est contrôle 250.
3. Regarder à la fois accuracy, F1 macro et kappa, puis consulter la heatmap F1 et la matrice de confusion pour savoir quelles classes portent un gain ou une baisse.
4. Présenter moyenne et dispersion des cinq seeds. Les écarts-types et erreurs-types affichés ne remplacent pas un test statistique; avec cinq seeds, interpréter les petits écarts comme descriptifs.
5. Avant de conclure sur l'intérêt causal des données générées, vérifier l'absence de doublons et de quasi-doublons entre entraînement, validation et test, notamment si les textes générés paraphrasent des articles du jeu fixe.

## Reproduire les sorties

Depuis le dossier du projet, avec l'environnement virtuel activé :

```bash
python run_experiments.py
python plot_results.py
```

La première commande réentraîne et réévalue tous les jeux; la seconde recrée les tableaux comparatifs et les graphiques à partir des CSV de résultats.
