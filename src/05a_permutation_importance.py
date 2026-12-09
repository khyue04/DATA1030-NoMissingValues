"""Explain the five finalized XGBoost models on the 2024 holdout."""

import argparse
import ast
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from missing_value_tools import read_split
from preprocess import FEATURES, make_preprocessor


SEEDS = (7, 42, 123, 1030, 2026)
SHUFFLE_SEED = 7
N_REPEATS = 5
FIXED_PARAMS = {
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "n_jobs": 2,
}


def fit_final_model(X, y, best_params, seed):
    model_params = {**FIXED_PARAMS, **best_params, "random_state": seed}
    X_fit, X_stop, y_fit, y_stop = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )
    prep = make_preprocessor(seed, impute=False)
    X_fit_encoded = prep.fit_transform(X_fit)
    X_stop_encoded = prep.transform(X_stop)
    early_model = XGBClassifier(
        n_estimators=10_000, early_stopping_rounds=50,
        eval_metric="aucpr", **model_params,
    )
    early_model.fit(
        X_fit_encoded, y_fit, eval_set=[(X_stop_encoded, y_stop)], verbose=False
    )
    n_trees = early_model.best_iteration + 1
    model = Pipeline([
        ("prep", make_preprocessor(seed, impute=False)),
        ("model", XGBClassifier(n_estimators=n_trees, **model_params)),
    ])
    return model.fit(X, y), n_trees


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
        raise ValueError("Training CSV must contain 2018–2023 applications only.")
    if set(test["activity_year"].astype(int)) != {2024}:
        raise ValueError("Test CSV must contain 2024 applications only.")

    selection = pd.read_csv(args.selection)
    if selection["seed"].duplicated().any() or set(selection["seed"]) != set(SEEDS):
        raise ValueError("Expected one selected configuration for each team seed.")

    X_train, y_train = train[FEATURES], train["denied"]
    X_test, y_test = test[FEATURES], test["denied"]
    results = []
    for row in selection.set_index("seed").loc[list(SEEDS)].reset_index().itertuples(index=False):
        seed = int(row.seed)
        best_params = ast.literal_eval(row.best_params)
        print(f"Refitting seed {seed} with {best_params}...", flush=True)
        model, n_trees = fit_final_model(X_train, y_train, best_params, seed)
        baseline = average_precision_score(y_test, model.predict_proba(X_test)[:, 1])
        print(f"Seed {seed}: 2024 AP={baseline:.4f}, trees={n_trees}", flush=True)
        importance = permutation_importance(
            model, X_test, y_test, scoring="average_precision",
            n_repeats=N_REPEATS, random_state=SHUFFLE_SEED, n_jobs=1,
        )
        seed_table = pd.DataFrame({
            "seed": seed,
            "feature": FEATURES,
            "test_ap": baseline,
            "n_trees": n_trees,
            "mean_ap_drop": importance.importances_mean,
            "shuffle_sd_ap_drop": importance.importances_std,
        })
        seed_table["rank"] = seed_table["mean_ap_drop"].rank(method="min", ascending=False).astype(int)
        results.append(seed_table)

    by_seed = pd.concat(results, ignore_index=True)
    table = by_seed.groupby("feature", as_index=False).agg(
        mean_ap_drop=("mean_ap_drop", "mean"),
        seed_sd_ap_drop=("mean_ap_drop", "std"),
        first_place_seeds=("rank", lambda ranks: (ranks == 1).sum()),
    ).sort_values("mean_ap_drop", ascending=False)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.results_dir / "xgb_permutation_importance_summary.csv"
    figure_path = args.figures_dir / "xgb_permutation_importance_five_seeds.png"
    by_seed_path = args.results_dir / "xgb_permutation_importance_by_seed.csv"
    by_seed.to_csv(by_seed_path, index=False)
    table.to_csv(csv_path, index=False)

    top = table.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.barh(top["feature"].str.replace("_", " "), top["mean_ap_drop"],
            xerr=top["seed_sd_ap_drop"], color="#247f73", capsize=3)
    ax.axvline(0, color="#626b73", linewidth=0.8)
    ax.set_title("XGBoost permutation importance on 2024 applications")
    ax.set_xlabel("Decrease in average precision (mean ± SD across 5 model seeds)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(figure_path, dpi=300)
    plt.close(fig)
    print(table.head(10).to_string(index=False))
    print(f"Saved {by_seed_path}\nSaved {csv_path}\nSaved {figure_path}")


if __name__ == "__main__":
    main()
