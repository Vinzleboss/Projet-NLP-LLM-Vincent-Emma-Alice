# Classification des articles

Le script `run_experiments.py` entraîne un modèle TF-IDF suivi d'une régression
logistique pour chaque CSV présent dans `Datasets_controle`,
`Datasets_exp1_prompt` et `Datasets_exp2_split`. Chaque modèle est évalué sur les
mêmes fichiers fixes `Evaluation_validation/validation.csv` et
`Evaluation_validation/test.csv`.

## Lancer l'expérience

```bash
python -m pip install -r requirements.txt
python run_experiments.py
python plot_results.py
```

Les résultats sont écrits dans `resultats/` :

- `metriques.csv` : accuracy, F1 macro, F1 pondéré et kappa de Cohen par jeu et
  par split;
- `metriques_moyennes.csv` : moyenne et écart-type des scores entre seeds, par
  condition et par split;
- `comparaison_controle.csv` : différences de scores entre chaque condition
  exp1/exp2 et le contrôle ayant le même nombre de vrais articles par classe;
- `metriques_par_classe.csv` : précision, rappel, F1 et effectif par classe;
- `matrices_confusion.csv` : effectifs réels/prédits par classe.

Les graphiques sont écrits dans `resultats/graphes_par_experience/`, séparés en
sous-dossiers `controle/`, `exp1_prompt/` et `exp2_ratio/`. Chaque dossier
contient les scores de validation et de test, le F1 par classe et les matrices
de confusion de son expérience.

Les graphiques de comparaison directe sont dans
`resultats/graphes_par_experience/comparaisons/` : `exp1_avec_controle/` compare
les quatre prompts au contrôle de 50 vrais articles par classe; `exp2_avec_controle/`
compare chaque ratio au contrôle ayant le même nombre de vrais articles par
classe. Ils contiennent les scores des deux conditions et leur différence au
contrôle.

Les colonnes `classe` et `texte` sont utilisées. La colonne `source`, si elle
existe, sert uniquement à compter les exemples vrais et générés dans les
résultats; elle n'est jamais fournie au modèle. Le jeu de validation et le jeu de
test ne sont jamais utilisés pour entraîner le modèle.

## Classes

L'expérience porte sur quatre classes : `Business`, `Sci/Tech`, `Sports` et
`World`. La classe ambiguë est exclue de l'objectif de classification.