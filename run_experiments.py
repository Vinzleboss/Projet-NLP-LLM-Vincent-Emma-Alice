from __future__ import annotations

import argparse
import re
import warnings
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline


EXPECTED_CLASS_COUNT = 4
EXPERIMENT_FOLDERS = {
    "controle": "Datasets_controle",
    "exp1_prompt": "Datasets_exp1_prompt",
    "exp2_ratio": "Datasets_exp2_split",
}
REQUIRED_COLUMNS = {"classe", "texte"}


def load_dataset(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path, encoding="utf-8-sig")
    missing_columns = REQUIRED_COLUMNS - set(data.columns)
    if missing_columns:
        raise ValueError(f"{path}: colonnes manquantes: {sorted(missing_columns)}")
    if data.empty:
        raise ValueError(f"{path}: le fichier ne contient aucune ligne.")
    if data["classe"].isna().any() or data["texte"].isna().any():
        raise ValueError(f"{path}: classe ou texte manquant.")

    data = data.copy()
    data["classe"] = data["classe"].astype(str).str.strip()
    data["texte"] = data["texte"].astype(str).str.strip()
    if data["classe"].eq("").any() or data["texte"].eq("").any():
        raise ValueError(f"{path}: classe ou texte vide.")
    return data


def build_model() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(max_iter=2000, random_state=0),
            ),
        ]
    )


def get_source_counts(data: pd.DataFrame) -> tuple[int, int]:
    if "source" not in data.columns:
        return 0, 0
    sources = data["source"].fillna("").astype(str).str.strip().str.casefold()
    genuine = int(sources.isin({"vrai", "vraie", "true", "genuine"}).sum())
    generated = int(
        sources.isin({"genere", "généré", "générée", "generated"}).sum()
    )
    return genuine, generated


def get_true_class_counts(data: pd.DataFrame) -> dict[str, int]:
    if "source" not in data.columns:
        return {}
    source = data["source"].fillna("").astype(str).str.strip().str.casefold()
    genuine_mask = source.isin({"vrai", "vraie", "true", "genuine"})
    return data.loc[genuine_mask].groupby("classe").size().to_dict()


def evaluate_split(
    model: Pipeline,
    data: pd.DataFrame,
    labels: list[str],
    split_name: str,
    dataset_name: str,
) -> tuple[dict[str, float | str], list[dict[str, str | int]]]:
    true_labels = data["classe"].tolist()
    predictions = model.predict(data["texte"])
    report = classification_report(
        true_labels,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )

    overall = {
        "jeu": dataset_name,
        "split": split_name,
        "n_exemples": len(data),
        "accuracy": accuracy_score(true_labels, predictions),
        "f1_macro": f1_score(
            true_labels, predictions, labels=labels, average="macro", zero_division=0
        ),
        "f1_weighted": f1_score(
            true_labels,
            predictions,
            labels=labels,
            average="weighted",
            zero_division=0,
        ),
        "kappa_cohen": cohen_kappa_score(true_labels, predictions),
    }

    per_class = []
    for label in labels:
        class_report = report[label]
        per_class.append(
            {
                "jeu": dataset_name,
                "split": split_name,
                "classe": label,
                "precision": class_report["precision"],
                "recall": class_report["recall"],
                "f1": class_report["f1-score"],
                "support": int(class_report["support"]),
            }
        )

    matrix = confusion_matrix(true_labels, predictions, labels=labels)
    confusion_rows = [
        {
            "jeu": dataset_name,
            "split": split_name,
            "classe_reelle": labels[true_index],
            "classe_predite": labels[predicted_index],
            "effectif": int(matrix[true_index, predicted_index]),
        }
        for true_index in range(len(labels))
        for predicted_index in range(len(labels))
    ]
    return overall, per_class + confusion_rows


def run_experiments(root: Path, output_dir: Path) -> None:
    validation_path = root / "Evaluation_validation" / "validation.csv"
    test_path = root / "Evaluation_validation" / "test.csv"
    validation = load_dataset(validation_path)
    test = load_dataset(test_path)
    holdout_labels = set(validation["classe"]) | set(test["classe"])

    if len(holdout_labels) != EXPECTED_CLASS_COUNT:
        warnings.warn(
            f"Les jeux fixes validation/test contiennent {len(holdout_labels)} "
            f"classes ({sorted(holdout_labels)}), alors que "
            f"{EXPECTED_CLASS_COUNT} sont attendues.",
            stacklevel=1,
        )

    training_files = []
    for experiment, folder in EXPERIMENT_FOLDERS.items():
        paths = sorted((root / folder).glob("*.csv"))
        if not paths:
            raise FileNotFoundError(f"Aucun CSV trouvé dans {root / folder}")
        training_files.extend((experiment, path) for path in paths)

    metrics_rows = []
    class_rows = []
    confusion_rows = []
    for experiment, training_path in training_files:
        training = load_dataset(training_path)
        training_labels = set(training["classe"])
        missing_labels = holdout_labels - training_labels
        if missing_labels:
            raise ValueError(
                f"{training_path}: labels des jeux fixes absents de l'entraînement: "
                f"{sorted(missing_labels)}"
            )

        labels = sorted(training_labels | holdout_labels)
        model = build_model()
        model.fit(training["texte"], training["classe"])

        dataset_name = training_path.stem
        seed_match = re.search(r"_seed(\d+)$", dataset_name)
        seed = int(seed_match.group(1)) if seed_match else None
        condition = re.sub(r"_seed\d+$", "", dataset_name)
        genuine_count, generated_count = get_source_counts(training)
        true_class_counts = get_true_class_counts(training)
        per_class_counts = [true_class_counts.get(label, 0) for label in training_labels]
        balanced_true_count = (
            per_class_counts[0]
            if per_class_counts and len(set(per_class_counts)) == 1
            else None
        )
        for split_name, evaluation_data in (
            ("validation", validation),
            ("test", test),
        ):
            overall, details = evaluate_split(
                model, evaluation_data, labels, split_name, dataset_name
            )
            overall.update(
                {
                    "experience": experiment,
                    "condition": condition,
                    "seed": seed,
                    "n_entrainement": len(training),
                    "n_vrais": genuine_count,
                    "n_vrais_par_classe": balanced_true_count,
                    "n_generes": generated_count,
                    "classes": " | ".join(labels),
                }
            )
            metrics_rows.append(overall)
            class_rows.extend(row for row in details if "classe" in row)
            confusion_rows.extend(row for row in details if "classe_reelle" in row)

        print(f"Terminé: {experiment}/{training_path.name}")

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(output_dir / "metriques.csv", index=False)
    score_columns = ["accuracy", "f1_macro", "f1_weighted", "kappa_cohen"]
    summary = (
        metrics.groupby(
            ["experience", "condition", "n_vrais_par_classe", "split"],
            dropna=False,
        )[score_columns]
        .agg(["mean", "std"])
    )
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.reset_index().to_csv(output_dir / "metriques_moyennes.csv", index=False)
    pd.DataFrame(class_rows).to_csv(output_dir / "metriques_par_classe.csv", index=False)
    pd.DataFrame(confusion_rows).to_csv(
        output_dir / "matrices_confusion.csv", index=False
    )
    print(f"\nRésultats enregistrés dans: {output_dir}")
    print(f"Jeux d'entraînement traités: {len(training_files)}")
    print(f"Classes évaluées: {', '.join(sorted(holdout_labels))}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Évaluer TF-IDF + régression logistique sur les expériences."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Dossier racine contenant les datasets (défaut: dossier du script).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Dossier de sortie (défaut: <root>/resultats).",
    )
    args = parser.parse_args()
    output_dir = args.output_dir or args.root / "resultats"
    run_experiments(args.root, output_dir)


if __name__ == "__main__":
    main()