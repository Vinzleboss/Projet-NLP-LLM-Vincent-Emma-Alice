from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


METRICS = ["accuracy", "f1_macro", "f1_weighted", "kappa_cohen"]
METRIC_TITLES = {
    "accuracy": "Accuracy",
    "f1_macro": "F1 macro",
    "f1_weighted": "F1 pondéré",
    "kappa_cohen": "Kappa de Cohen",
}
EXPERIMENT_ORDER = {"controle": 0, "exp1_prompt": 1, "exp2_ratio": 2}
EXPERIENCE_TITLES = {
    "controle": "Contrôle",
    "exp1_prompt": "Expérience 1 - prompts",
    "exp2_ratio": "Expérience 2 - ratios",
}
PROMPT_ORDER = {"simple": 0, "definition": 1, "detaille": 2, "detail_varie": 3}
COLORS = {
    "controle": "#34495e",
    "exp1_simple": "#d1495b",
    "exp1_definition": "#e76f51",
    "exp1_detaille": "#f4a261",
    "exp1_detail_varie": "#9b5de5",
    "exp2_90_10": "#2a9d8f",
    "exp2_85_15": "#218c74",
    "exp2_80_20": "#1b7f79",
    "exp2_75_25": "#176b87",
    "exp2_50_50": "#386fa4",
}


def condition_label(experience: str, condition: str, count: float) -> str:
    count_text = "effectif variable" if pd.isna(count) else f"{int(count)} vrais/cl."
    if experience == "controle":
        return f"Contrôle\n{count_text}"
    if experience == "exp1_prompt":
        prompt = condition.removeprefix("exp1_")
        return f"Exp1 {prompt}\n{count_text}"
    ratio = condition.removeprefix("exp2_").replace("_", "/")
    return f"Exp2 {ratio}\n{count_text}"


def condition_sort_key(row: pd.Series | object) -> tuple[float, int, int, str]:
    count = getattr(row, "n_vrais_par_classe")
    count_order = float("inf") if pd.isna(count) else float(count)
    experience = getattr(row, "experience")
    condition = getattr(row, "condition")
    if experience == "exp1_prompt":
        prompt = condition.removeprefix("exp1_")
        variant_order = PROMPT_ORDER.get(prompt, 99)
    else:
        variant_order = 0
    return (
        count_order,
        EXPERIMENT_ORDER.get(experience, 99),
        variant_order,
        condition,
    )


def aggregate_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    group_columns = [
        "experience",
        "condition",
        "n_vrais_par_classe",
        "split",
    ]
    aggregate = (
        metrics.groupby(group_columns, dropna=False)[METRICS]
        .agg(["mean", "std"])
        .reset_index()
    )
    aggregate.columns = [
        "_".join(str(part) for part in column if part)
        if isinstance(column, tuple)
        else column
        for column in aggregate.columns
    ]
    counts = metrics.groupby(group_columns, dropna=False).size().reset_index(name="n_seeds")
    return aggregate.merge(counts, on=group_columns, validate="one_to_one")


def make_control_comparison(summary: pd.DataFrame) -> pd.DataFrame:
    control = summary[summary["experience"].eq("controle")]
    generated = summary[summary["experience"].ne("controle")]
    comparison_rows = []
    for row in generated.itertuples(index=False):
        row_values = row._asdict()
        matching = control[
            control["split"].eq(row.split)
            & control["n_vrais_par_classe"].eq(row.n_vrais_par_classe)
        ]
        if len(matching) != 1 or pd.isna(row.n_vrais_par_classe):
            continue
        control_row = matching.iloc[0]
        comparison = {
            "experience": row.experience,
            "condition": row.condition,
            "split": row.split,
            "n_vrais_par_classe": int(row.n_vrais_par_classe),
            "n_seeds_condition": row.n_seeds,
            "n_seeds_controle": int(control_row["n_seeds"]),
        }
        for metric in METRICS:
            difference = row_values[metric + "_mean"] - control_row[metric + "_mean"]
            condition_se = row_values[metric + "_std"] / math.sqrt(row.n_seeds)
            control_se = control_row[metric + "_std"] / math.sqrt(
                control_row["n_seeds"]
            )
            comparison[f"{metric}_condition"] = row_values[metric + "_mean"]
            comparison[f"{metric}_controle"] = control_row[metric + "_mean"]
            comparison[f"{metric}_difference"] = difference
            comparison[f"{metric}_difference_se"] = math.sqrt(
                condition_se**2 + control_se**2
            )
        comparison_rows.append(comparison)
    return pd.DataFrame(comparison_rows)


def plot_score_overview(summary: pd.DataFrame, output_dir: Path) -> None:
    for split in ("validation", "test"):
        for experience in EXPERIMENT_ORDER:
            split_data = summary[
                summary["split"].eq(split)
                & summary["experience"].eq(experience)
            ]
            ordered_rows = sorted(
                (row for _, row in split_data.iterrows()), key=condition_sort_key
            )
            if not ordered_rows:
                continue
            figure, axes = plt.subplots(4, 1, figsize=(15, 15), sharex=True)
            positions = list(range(len(ordered_rows)))
            labels = [
                condition_label(
                    row["experience"], row["condition"], row["n_vrais_par_classe"]
                )
                for row in ordered_rows
            ]
            for axis, metric in zip(axes, METRICS):
                for position, row in zip(positions, ordered_rows):
                    color_key = (
                        row["condition"]
                        if experience != "controle"
                        else "controle"
                    )
                    mean = row[f"{metric}_mean"]
                    standard_deviation = row[f"{metric}_std"]
                    axis.errorbar(
                        position,
                        mean,
                        yerr=0 if pd.isna(standard_deviation) else standard_deviation,
                        fmt="o",
                        capsize=3,
                        markersize=6,
                        color=COLORS.get(color_key, "#666666"),
                    )
                axis.set_ylabel(METRIC_TITLES[metric])
                axis.set_ylim(0, 1)
                axis.grid(axis="y", alpha=0.25)
            axes[-1].set_xticks(positions, labels, rotation=30, ha="right")
            axes[-1].set_xlabel("Condition et nombre d'articles vrais par classe")
            figure.suptitle(
                f"{EXPERIENCE_TITLES[experience]} - scores sur {split}", fontsize=15
            )
            figure.text(
                0.5,
                0.012,
                "Points : moyenne sur les seeds; barres : écart-type.",
                ha="center",
                fontsize=9,
            )
            figure.tight_layout(rect=(0, 0.035, 1, 0.97))
            experience_dir = output_dir / experience
            experience_dir.mkdir(parents=True, exist_ok=True)
            figure.savefig(experience_dir / f"scores_{split}.png", dpi=180)
            plt.close(figure)


def plot_control_differences(comparison: pd.DataFrame, output_dir: Path) -> None:
    for split in ("validation", "test"):
        for experience in ("exp1_prompt", "exp2_ratio"):
            split_data = comparison[
                comparison["split"].eq(split)
                & comparison["experience"].eq(experience)
            ].copy()
            if split_data.empty:
                continue
            split_data = split_data.sort_values(
                by=["n_vrais_par_classe", "condition"]
            )
            labels = [
                condition_label(row.experience, row.condition, row.n_vrais_par_classe)
                for row in split_data.itertuples(index=False)
            ]
            figure, axes = plt.subplots(4, 1, figsize=(15, 15), sharex=True)
            positions = list(range(len(split_data)))
            for axis, metric in zip(axes, METRICS):
                for position, row in enumerate(split_data.itertuples(index=False)):
                    axis.errorbar(
                        position,
                        getattr(row, f"{metric}_difference"),
                        yerr=getattr(row, f"{metric}_difference_se"),
                        fmt="o",
                        capsize=3,
                        markersize=6,
                        color=COLORS.get(row.condition, "#666666"),
                    )
                axis.axhline(0, color="#333333", linewidth=1)
                axis.set_ylabel(f"Δ {METRIC_TITLES[metric]}")
                axis.grid(axis="y", alpha=0.25)
            axes[-1].set_xticks(positions, labels, rotation=30, ha="right")
            axes[-1].set_xlabel("Condition comparée au contrôle de même effectif vrai/classe")
            figure.suptitle(
                f"Écart {EXPERIENCE_TITLES[experience]} - contrôle sur {split}",
                fontsize=15,
            )
            figure.text(
                0.5,
                0.012,
                "Condition - contrôle; barres : erreur-type indépendante des deux moyennes.",
                ha="center",
                fontsize=9,
            )
            figure.tight_layout(rect=(0, 0.035, 1, 0.97))
            folder_name = "exp1_avec_controle" if experience == "exp1_prompt" else "exp2_avec_controle"
            comparison_dir = output_dir / "comparaisons" / folder_name
            comparison_dir.mkdir(parents=True, exist_ok=True)
            figure.savefig(comparison_dir / f"ecarts_{split}.png", dpi=180)
            plt.close(figure)


def plot_exp1_with_control(summary: pd.DataFrame, output_dir: Path) -> None:
    for split in ("validation", "test"):
        exp1 = summary[
            summary["experience"].eq("exp1_prompt") & summary["split"].eq(split)
        ]
        control = summary[
            summary["experience"].eq("controle")
            & summary["split"].eq(split)
            & summary["n_vrais_par_classe"].eq(50)
        ]
        if exp1.empty or len(control) != 1:
            continue
        exp1 = exp1.sort_values(
            by="condition",
            key=lambda values: values.map(
                lambda value: PROMPT_ORDER.get(value.removeprefix("exp1_"), 99)
            ),
        )
        baseline = control.iloc[0]
        positions = list(range(len(exp1)))
        labels = [row.removeprefix("exp1_") for row in exp1["condition"]]
        figure, axes = plt.subplots(4, 1, figsize=(12, 15), sharex=True)
        for axis, metric in zip(axes, METRICS):
            for position, row in enumerate(exp1.itertuples(index=False)):
                axis.errorbar(
                    position,
                    getattr(row, f"{metric}_mean"),
                    yerr=0
                    if pd.isna(getattr(row, f"{metric}_std"))
                    else getattr(row, f"{metric}_std"),
                    fmt="o",
                    capsize=4,
                    color=COLORS.get(row.condition, "#d1495b"),
                    label="Exp1" if position == 0 else None,
                )
            axis.axhline(
                baseline[f"{metric}_mean"],
                color=COLORS["controle"],
                linestyle="--",
                label=f"Contrôle, 50 vrais/classe ({baseline[f'{metric}_mean']:.3f})",
            )
            axis.set_ylabel(METRIC_TITLES[metric])
            axis.set_ylim(0, 1)
            axis.grid(axis="y", alpha=0.25)
        axes[0].legend(loc="best")
        axes[-1].set_xticks(positions, labels)
        axes[-1].set_xlabel("Détail du prompt (50 articles vrais par classe dans chaque condition)")
        figure.suptitle(f"Exp1 et contrôle apparié - {split}", fontsize=15)
        figure.text(
            0.5,
            0.012,
            "Exp1 : moyenne ± écart-type sur les seeds; contrôle : moyenne de référence.",
            ha="center",
            fontsize=9,
        )
        figure.tight_layout(rect=(0, 0.035, 1, 0.97))
        comparison_dir = output_dir / "comparaisons" / "exp1_avec_controle"
        comparison_dir.mkdir(parents=True, exist_ok=True)
        figure.savefig(comparison_dir / f"scores_{split}.png", dpi=180)
        plt.close(figure)


def plot_exp2_with_control(summary: pd.DataFrame, output_dir: Path) -> None:
    for split in ("validation", "test"):
        exp2 = summary[
            summary["experience"].eq("exp2_ratio") & summary["split"].eq(split)
        ].sort_values("n_vrais_par_classe")
        control = summary[
            summary["experience"].eq("controle") & summary["split"].eq(split)
        ].set_index("n_vrais_par_classe")
        exp2 = exp2[exp2["n_vrais_par_classe"].isin(control.index)]
        if exp2.empty:
            continue
        positions = list(range(len(exp2)))
        ratio_labels = [
            row.removeprefix("exp2_").replace("_", "/") for row in exp2["condition"]
        ]
        figure, axes = plt.subplots(4, 1, figsize=(12, 15), sharex=True)
        for axis, metric in zip(axes, METRICS):
            exp2_means = []
            exp2_errors = []
            control_means = []
            control_errors = []
            for row in exp2.itertuples(index=False):
                baseline = control.loc[row.n_vrais_par_classe]
                exp2_means.append(getattr(row, f"{metric}_mean"))
                exp2_errors.append(
                    0 if pd.isna(getattr(row, f"{metric}_std")) else getattr(row, f"{metric}_std")
                )
                control_means.append(baseline[f"{metric}_mean"])
                control_errors.append(
                    0 if pd.isna(baseline[f"{metric}_std"]) else baseline[f"{metric}_std"]
                )
            axis.errorbar(
                [position - 0.08 for position in positions],
                control_means,
                yerr=control_errors,
                fmt="s--",
                capsize=4,
                color=COLORS["controle"],
                label="Contrôle",
            )
            axis.errorbar(
                [position + 0.08 for position in positions],
                exp2_means,
                yerr=exp2_errors,
                fmt="o-",
                capsize=4,
                color="#168f86",
                label="Exp2",
            )
            axis.set_ylabel(METRIC_TITLES[metric])
            axis.set_ylim(0, 1)
            axis.grid(axis="y", alpha=0.25)
        axes[0].legend(loc="best")
        axes[-1].set_xticks(positions, ratio_labels)
        axes[-1].set_xlabel("Ratio généré/vrai (chaque contrôle a le même nombre de vrais par classe)")
        figure.suptitle(f"Exp2 et contrôles appariés - {split}", fontsize=15)
        figure.text(
            0.5,
            0.012,
            "Points : moyenne sur les seeds; barres : écart-type.",
            ha="center",
            fontsize=9,
        )
        figure.tight_layout(rect=(0, 0.035, 1, 0.97))
        comparison_dir = output_dir / "comparaisons" / "exp2_avec_controle"
        comparison_dir.mkdir(parents=True, exist_ok=True)
        figure.savefig(comparison_dir / f"scores_{split}.png", dpi=180)
        plt.close(figure)


def plot_class_f1(class_metrics: pd.DataFrame, summary: pd.DataFrame, output_dir: Path) -> None:
    class_metrics = class_metrics.copy()
    class_metrics["condition"] = class_metrics["jeu"].str.replace(
        r"_seed\d+$", "", regex=True
    )
    for split in ("validation", "test"):
        for experience in EXPERIMENT_ORDER:
            split_data = class_metrics[
                class_metrics["split"].eq(split)
                & class_metrics["jeu"].str.startswith(
                    {"controle": "controle_", "exp1_prompt": "exp1_", "exp2_ratio": "exp2_"}[experience]
                )
            ]
            if split_data.empty:
                continue
            pivot = split_data.pivot_table(
                index="condition", columns="classe", values="f1", aggfunc="mean"
            )
            order = sorted(
                (
                    row
                    for _, row in summary[
                        summary["split"].eq(split)
                        & summary["experience"].eq(experience)
                    ].drop_duplicates(
                        ["experience", "condition", "n_vrais_par_classe"]
                    ).iterrows()
                ),
                key=condition_sort_key,
            )
            condition_order = [row["condition"] for row in order]
            pivot = pivot.reindex(condition_order)
            labels = [
                condition_label(
                    row["experience"], row["condition"], row["n_vrais_par_classe"]
                )
                for row in order
            ]
            figure, axis = plt.subplots(
                figsize=(max(8, 2.2 * len(pivot.columns)), max(6, 0.48 * len(pivot)))
            )
            image = axis.imshow(
                pivot.to_numpy(), aspect="auto", vmin=0, vmax=1, cmap="YlGnBu"
            )
            axis.set_xticks(
                range(len(pivot.columns)), pivot.columns, rotation=25, ha="right"
            )
            axis.set_yticks(range(len(labels)), labels)
            axis.set_title(f"{EXPERIENCE_TITLES[experience]} - F1 par classe sur {split}")
            for row_index in range(pivot.shape[0]):
                for column_index in range(pivot.shape[1]):
                    value = pivot.iloc[row_index, column_index]
                    axis.text(
                        column_index,
                        row_index,
                        "" if pd.isna(value) else f"{value:.2f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if value >= 0.6 else "black",
                    )
            figure.colorbar(image, ax=axis, label="F1", fraction=0.04, pad=0.03)
            figure.tight_layout()
            experience_dir = output_dir / experience
            experience_dir.mkdir(parents=True, exist_ok=True)
            figure.savefig(experience_dir / f"f1_par_classe_{split}.png", dpi=180)
            plt.close(figure)


def plot_confusion_matrices(
    confusion: pd.DataFrame, metrics: pd.DataFrame, output_dir: Path
) -> None:
    confusion = confusion.copy()
    confusion["condition"] = confusion["jeu"].str.replace(
        r"_seed\d+$", "", regex=True
    )
    for split in ("validation", "test"):
        for experience in EXPERIMENT_ORDER:
            split_data = confusion[
                confusion["split"].eq(split)
                & confusion["jeu"].str.startswith(
                    {"controle": "controle_", "exp1_prompt": "exp1_", "exp2_ratio": "exp2_"}[experience]
                )
            ]
            conditions = metrics[
                metrics["split"].eq(split)
                & metrics["experience"].eq(experience)
            ][["experience", "condition", "n_vrais_par_classe", "classes"]].drop_duplicates(
                ["experience", "condition"]
            )
            conditions = conditions.sort_values(
                by=["n_vrais_par_classe", "condition"], na_position="last"
            )
            if conditions.empty:
                continue
            labels = sorted(
                set(
                    label
                    for value in conditions["classes"].dropna()
                    for label in value.split(" | ")
                )
            )
            columns = min(5, len(conditions))
            rows = math.ceil(len(conditions) / columns)
            figure, axes = plt.subplots(
                rows,
                columns,
                figsize=(3.7 * columns, 3.7 * rows),
                squeeze=False,
            )
            image = None
            for axis, condition_row in zip(axes.flat, conditions.itertuples(index=False)):
                condition_rows = split_data[
                    split_data["condition"].eq(condition_row.condition)
                ]
                counts = condition_rows.pivot_table(
                    index="classe_reelle",
                    columns="classe_predite",
                    values="effectif",
                    aggfunc="sum",
                    fill_value=0,
                ).reindex(index=labels, columns=labels, fill_value=0)
                row_totals = counts.sum(axis=1).replace(0, 1)
                normalized = counts.div(row_totals, axis=0)
                image = axis.imshow(normalized.to_numpy(), vmin=0, vmax=1, cmap="Blues")
                axis.set_title(
                    condition_label(
                        condition_row.experience,
                        condition_row.condition,
                        condition_row.n_vrais_par_classe,
                    ),
                    fontsize=9,
                )
                axis.set_xticks(
                    range(len(labels)), labels, rotation=45, ha="right", fontsize=7
                )
                axis.set_yticks(range(len(labels)), labels, fontsize=7)
                for row_index in range(len(labels)):
                    for column_index in range(len(labels)):
                        value = normalized.iloc[row_index, column_index]
                        axis.text(
                            column_index,
                            row_index,
                            f"{value:.0%}",
                            ha="center",
                            va="center",
                            fontsize=7,
                            color="white" if value >= 0.55 else "black",
                        )
            for axis in list(axes.flat)[len(conditions) :]:
                axis.axis("off")
            if image is not None:
                figure.subplots_adjust(right=0.9, top=0.88, wspace=0.45, hspace=0.75)
                colorbar_axis = figure.add_axes([0.93, 0.18, 0.02, 0.65])
                figure.colorbar(
                    image,
                    cax=colorbar_axis,
                    label="Proportion par classe réelle",
                )
            figure.suptitle(
                f"{EXPERIENCE_TITLES[experience]} - matrices sur {split}", fontsize=15
            )
            experience_dir = output_dir / experience
            experience_dir.mkdir(parents=True, exist_ok=True)
            figure.savefig(experience_dir / f"matrices_confusion_{split}.png", dpi=180)
            plt.close(figure)


def create_plots(results_dir: Path, output_dir: Path) -> None:
    metrics_path = results_dir / "metriques.csv"
    class_path = results_dir / "metriques_par_classe.csv"
    confusion_path = results_dir / "matrices_confusion.csv"
    for path in (metrics_path, class_path, confusion_path):
        if not path.exists():
            raise FileNotFoundError(
                f"Résultat manquant: {path}. Lance d'abord run_experiments.py."
            )

    metrics = pd.read_csv(metrics_path)
    if "n_vrais_par_classe" not in metrics.columns:
        raise ValueError(
            "Les résultats ne contiennent pas n_vrais_par_classe. "
            "Relance run_experiments.py avec la version actuelle."
        )
    summary = aggregate_metrics(metrics)
    comparison = make_control_comparison(summary)
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(results_dir / "comparaison_controle.csv", index=False)
    plot_score_overview(summary, output_dir)
    plot_control_differences(comparison, output_dir)
    plot_exp1_with_control(summary, output_dir)
    plot_exp2_with_control(summary, output_dir)
    plot_class_f1(pd.read_csv(class_path), summary, output_dir)
    plot_confusion_matrices(pd.read_csv(confusion_path), metrics, output_dir)
    print(f"Graphiques enregistrés dans: {output_dir}")
    print(
        "Conditions comparées au contrôle:",
        comparison.groupby("experience")["condition"].nunique().to_dict(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Créer les graphiques des expériences et des comparaisons au contrôle."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "resultats",
        help="Dossier des CSV générés par run_experiments.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Dossier des graphiques (défaut: <results-dir>/graphes_par_experience).",
    )
    args = parser.parse_args()
    output_dir = args.output_dir or args.results_dir / "graphes_par_experience"
    create_plots(args.results_dir, output_dir)


if __name__ == "__main__":
    main()