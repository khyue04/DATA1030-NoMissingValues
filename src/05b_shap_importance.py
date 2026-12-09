import argparse
import ast
from importlib import import_module
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
from xgboost import DMatrix

from missing_value_tools import read_split
from preprocess import FEATURES


permutation = import_module("05a_permutation_importance")


def grouped_contributions(model, X):
    prep = model.named_steps["prep"]
    classifier = model.named_steps["model"]
    encoded = prep.transform(X)
    booster = classifier.get_booster()
    columns = {}
    for name, transformer, fields in prep.transformers_:
        if name in ("cont", "ord"):
            start = prep.output_indices_[name].start
            columns.update((field, start + i) for i, field in enumerate(fields))
        elif name == "cat":
            start = prep.output_indices_[name].start
            for field, categories in zip(fields, transformer.categories_, strict=True):
                stop = start + len(categories)
                columns[field] = slice(start, stop)
                start = stop
            if start != prep.output_indices_[name].stop:
                raise ValueError("One-hot columns do not match the feature groups.")
    scores = []
    bases = []
    for start in range(0, len(X), 1000):
        matrix = DMatrix(encoded[start:start + 1000], nthread=2)
        shap = booster.predict(matrix, pred_contribs=True)
        grouped = np.column_stack([
            shap[:, col] if isinstance(col, int) else shap[:, col].sum(axis=1)
            for col in (columns[feature] for feature in FEATURES)
        ])
        np.testing.assert_allclose(
            grouped.sum(axis=1) + shap[:, -1],
            booster.predict(matrix, output_margin=True),
            atol=2e-4, rtol=1e-5,
        )
        scores.append(grouped)
        bases.append(shap[:, -1])
    return np.concatenate(scores), np.concatenate(bases)


def save_local(X, y, contributions, bases, threshold, results_dir, figures_dir):
    margins = bases + contributions.sum(axis=1)
    probabilities = expit(margins)
    cases = np.flatnonzero((y.to_numpy() == 1) & (probabilities >= threshold))
    if not len(cases):
        raise ValueError("No correctly flagged denials at the selected threshold.")
    idx = cases[np.argmin(np.abs(probabilities[cases] - np.median(probabilities[cases])))]
    values = contributions[idx]
    base = float(bases[idx])
    margin = float(margins[idx])
    probability = float(probabilities[idx])
    order = np.argsort(-np.abs(values), kind="stable")
    table = pd.DataFrame({
        "feature": FEATURES,
        "application_value": X.iloc[idx].to_numpy(),
        "shap_log_odds": values,
    }).iloc[order]
    table.assign(
        seed=7, test_row_position=idx, observed_denied=1, threshold=threshold,
        base_log_odds=base, prediction_log_odds=margin, prediction_probability=probability,
    ).to_csv(results_dir / "xgb_shap_local_seed7.csv", index=False)

    labels = [FEATURES[i].replace("_", " ") for i in order[:8]] + ["Other features"]
    moves = np.r_[values[order[:8]], values[order[8:]].sum()]
    starts = base + np.r_[0, np.cumsum(moves[:-1])]
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for i, (start, move) in enumerate(zip(starts, moves)):
        ax.barh(i, abs(move), left=min(start, start + move),
                color="#b24b36" if move >= 0 else "#247f73", height=0.62)
        ax.annotate(f"{move:+.2f}", (max(start, start + move), i),
                    xytext=(4, 0), textcoords="offset points", va="center")
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.margins(x=0.15)
    ax.axvline(base, color="#626b73", linestyle="--", label=f"Baseline: {base:.2f}")
    ax.axvline(margin, color="#151c24", label=f"Prediction: {margin:.2f}")
    ax.set_title(f"One correctly flagged 2024 denial (seed 7)\nPredicted denial probability: {probability:.1%}")
    ax.set_xlabel("Model output (log-odds of denial)")
    ax.legend(loc="best")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(figures_dir / "xgb_shap_local_seed7.png", dpi=300)
    plt.close(fig)
    print(f"Local example: test row {idx} (zero-based), probability={probability:.4f}, "
          f"base={base:.4f}, margin={margin:.4f}", flush=True)


def main():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument("--selection", type=Path, default=root / "results" / "xgb_seeds.csv")
    parser.add_argument("--results-dir", type=Path, default=root / "results")
    parser.add_argument("--figures-dir", type=Path, default=root / "figures")
    args = parser.parse_args()

    train = read_split(args.data_dir / "hmda_train.csv")
    test = read_split(args.data_dir / "hmda_test.csv")
    if set(train["activity_year"].astype(int)) != set(range(2018, 2024)):
        raise ValueError("Expected training years 2018–2023.")
    if set(test["activity_year"].astype(int)) != {2024}:
        raise ValueError("Expected test year 2024.")
    selection = pd.read_csv(args.selection).set_index("seed")
    if not selection.index.is_unique or set(selection.index) != set(permutation.SEEDS):
        raise ValueError("Expected one configuration for each team seed.")
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    X_test, y_test = test[FEATURES], test["denied"]
    tables = []
    for seed in permutation.SEEDS:
        config = selection.loc[seed]
        params = ast.literal_eval(config["best_params"])
        print(f"Training seed {seed} with {params}...", flush=True)
        model, n_trees = permutation.fit_final_model(train[FEATURES], train["denied"], params, seed)
        print(f"Computing TreeSHAP on {len(test):,} applications ({n_trees} trees)...", flush=True)
        contributions, bases = grouped_contributions(model, X_test)
        table = pd.DataFrame({
            "seed": seed, "feature": FEATURES, "mean_abs_shap": np.abs(contributions).mean(axis=0),
        })
        tables.append(table)
        if seed == 7:
            save_local(X_test, y_test, contributions, bases, float(config["threshold"]),
                       args.results_dir, args.figures_dir)

    by_seed = pd.concat(tables, ignore_index=True)
    summary = by_seed.groupby("feature", as_index=False).agg(
        mean_abs_shap=("mean_abs_shap", "mean"), seed_sd=("mean_abs_shap", "std"),
    ).sort_values("mean_abs_shap", ascending=False)
    by_seed.to_csv(args.results_dir / "xgb_shap_global_by_seed.csv", index=False)
    summary.to_csv(args.results_dir / "xgb_shap_global_summary.csv", index=False)
    top = summary.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.barh(top["feature"].str.replace("_", " "), top["mean_abs_shap"],
            xerr=top["seed_sd"], color="#247f73", capsize=3)
    ax.set_title("Global XGBoost TreeSHAP on 2024 applications")
    ax.set_xlabel("Mean absolute SHAP (log-odds; error bars: SD across five seeds)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(args.figures_dir / "xgb_shap_global_five_seeds.png", dpi=300)
    plt.close(fig)
    print(summary.head(10).to_string(index=False))
    print(f"Saved SHAP figures to {args.figures_dir} and tables to {args.results_dir}.")


if __name__ == "__main__":
    main()
