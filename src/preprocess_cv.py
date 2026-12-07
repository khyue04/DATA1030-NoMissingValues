import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    FunctionTransformer,
    StandardScaler,
    OneHotEncoder,
    OrdinalEncoder
)
from sklearn.model_selection import GridSearchCV
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression

from missing_value_tools import (
    read_split,
    continuous_imputer,
    signed_log,
    dti_categories,
    units_levels,
    continuous_ftrs,
    ordinal_ftrs,
    categorical_ftrs,
    missing_audit
)


# Data in data/, results in results/ (both next to src/).
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

# activity_year is deliberately excluded from the predictors.
FEATURES = continuous_ftrs + ordinal_ftrs + categorical_ftrs

# The same five seeds for every model.
SEEDS = [7, 42, 123, 1030, 2026]


# --------------------------------------------------
# 1. Read and validate the year metadata
# --------------------------------------------------

def get_years(data):
    if "activity_year" not in data.columns:
        raise ValueError(
            "activity_year is missing. Rerun the updated "
            "01_data_download_split.py to regenerate the split CSV files."
        )

    years = pd.to_numeric(
        data["activity_year"],
        errors="raise"
    )

    if (
        years.isna().any()
        or not np.isfinite(years).all()
        or (years % 1 != 0).any()
    ):
        raise ValueError(
            "activity_year must contain valid whole years."
        )

    return years.astype(int).to_numpy()


# --------------------------------------------------
# 2. Create the five expanding-year folds
# --------------------------------------------------

def make_year_folds(train):
    years = get_years(train)

    if set(years) != set(range(2018, 2024)):
        raise ValueError(
            "CV data must contain every year from 2018 to 2023 "
            "and no other years."
        )

    if (
        train["denied"].isna().any()
        or not train["denied"].isin([0, 1]).all()
    ):
        raise ValueError(
            "denied must contain only 0 and 1."
        )

    folds = []

    for validation_year in range(2019, 2024):
        # Train on all earlier years.
        train_idx = np.flatnonzero(
            years < validation_year
        )

        # Validate on the next complete year.
        val_idx = np.flatnonzero(
            years == validation_year
        )

        # Training requires both classes, and validation ROC AUC
        # also requires both classes.
        for name, idx in [
            ("training", train_idx),
            ("validation", val_idx)
        ]:
            if train.iloc[idx]["denied"].nunique() != 2:
                raise ValueError(
                    f"Fold validating on {validation_year}: "
                    f"{name} needs both target classes."
                )

        folds.append((train_idx, val_idx))

    return folds


# --------------------------------------------------
# 3. Define an unfitted preprocessor
# --------------------------------------------------

def make_preprocessor(
    random_state,
    impute=True,
    dti_missing="last"
):
    # Continuous features: log scale, then imputation, then scaling.
    # impute=False is for models that accept missing values.
    if impute:
        cont = make_pipeline(
            FunctionTransformer(signed_log, feature_names_out="one-to-one"),
            continuous_imputer(random_state),
            StandardScaler()
        )
    else:
        cont = "passthrough"

    # Ordinal features: preserve the ordering from your helper.
    ordi = make_pipeline(
        OrdinalEncoder(
            categories=[
                dti_categories(dti_missing),
                units_levels
            ],
            handle_unknown="use_encoded_value",
            unknown_value=-1
        ),
        StandardScaler()
    )

    # Categorical features: one-hot encoding.
    return ColumnTransformer(
        transformers=[
            ("cont", cont, continuous_ftrs),
            ("ord", ordi, ordinal_ftrs),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_ftrs
            )
        ],
        sparse_threshold=0
    )

# --------------------------------------------------
# 4. Tune the model using the year-based folds
# --------------------------------------------------

def run_cv(
    model,
    param_grid,
    random_state=0,
    impute=True,
    *,
    train=None,
    n_jobs=-1
):
    if train is None:
        train = read_split(
            DATA_DIR / "hmda_train.csv"
        )

    cv = make_year_folds(train)

    X = train[FEATURES]
    y = train["denied"]

    # Keeping preprocessing inside the pipeline means that
    # every fold fits its own imputer, encoders and scalers
    # using only that fold's training observations.
    pipe = Pipeline([
        (
            "prep",
            make_preprocessor(random_state, impute)
        ),
        ("model", model)
    ])

    grid = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        cv=cv,
        scoring="average_precision",
        n_jobs=n_jobs,
        refit=True,
        error_score="raise"
    )

    grid.fit(X, y)

    # best_score_: mean validation PR-AUC across the five years.
    #
    # refit=True also fits the selected pipeline on ALL
    # development observations from 2018-2023.
    return grid


# --------------------------------------------------
# 5. Evaluate the final model on 2024 when ready
# --------------------------------------------------

def evaluate_final(grid, test_path=None):
    if test_path is None:
        test_path = DATA_DIR / "hmda_test.csv"

    test = read_split(test_path)

    if set(get_years(test)) != {2024}:
        raise ValueError(
            "The final test file must contain only 2024 applications."
        )

    if (
        test["denied"].isna().any()
        or set(test["denied"].unique()) != {0, 1}
    ):
        raise ValueError(
            "The 2024 test data need both binary classes."
        )

    # Uses the already-fitted preprocessing and model.
    # No fitting occurs on the test data.
    # GridSearchCV.score uses the configured PR-AUC scorer.
    return grid.score(
        test[FEATURES],
        test["denied"]
    )


# --------------------------------------------------
# 6. Repeat the whole pipeline for every seed
# --------------------------------------------------

def run_all_seeds(
    model,
    param_grid,
    impute=True,
    *,
    train=None,
    evaluate_test=False,
    n_jobs=-1
):
    if train is None:
        train = read_split(
            DATA_DIR / "hmda_train.csv"
        )

    rows = []

    for seed in SEEDS:
        # A fresh copy of the model for this seed.
        model_seed = clone(model)

        # Give the seed to the model.
        # KNN has no random_state, so it is skipped.
        if "random_state" in model_seed.get_params():
            model_seed.set_params(random_state=seed)

        # run_cv gives the same seed to the imputer.
        grid = run_cv(
            model_seed,
            param_grid,
            random_state=seed,
            impute=impute,
            train=train,
            n_jobs=n_jobs
        )

        row = {
            "seed": seed,
            "best_params": grid.best_params_,
            "cv_score": grid.best_score_
        }

        # Score of the selected parameters in each validation year.
        for fold, year in enumerate(range(2019, 2024)):
            row[f"val_{year}"] = grid.cv_results_[
                f"split{fold}_test_score"
            ][grid.best_index_]

        # 2024 is scored only when the model and grid are final.
        if evaluate_test:
            row["test_score"] = evaluate_final(grid)

        rows.append(row)

        print(
            f"seed {seed}: best {grid.best_params_}, "
            f"CV PR-AUC {grid.best_score_:.4f}"
        )

    return pd.DataFrame(rows)


# --------------------------------------------------
# 7. Run cross-validation and report results
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help=(
            "Evaluate 2024 after model and hyperparameter "
            "choices are final."
        )
    )

    args = parser.parse_args()

    train = read_split(
        DATA_DIR / "hmda_train.csv"
    )

    folds = make_year_folds(train)

    for fold, (train_idx, val_idx) in enumerate(
        folds,
        start=1
    ):
        validation_year = 2018 + fold

        print(
            f"Fold {fold}: "
            f"train 2018-{validation_year - 1} "
            f"({len(train_idx)} rows), "
            f"validate {validation_year} "
            f"({len(val_idx)} rows)"
        )

    print("\nMissing-value audit (2018-2023 only):")
    print(missing_audit(train))

    # Logistic regression with L2 penalty, tuning C.
    # No random_state here: run_all_seeds sets it for every seed.
    results = run_all_seeds(
        model=LogisticRegression(max_iter=1000),
        param_grid={
            "model__C": [0.01, 0.1, 1, 10]
        },
        train=train,
        evaluate_test=args.evaluate_test
    )

    print()
    print(results)

    score_columns = ["cv_score"]
    if args.evaluate_test:
        score_columns.append("test_score")

    print("\nMean and std across seeds:")
    print(results[score_columns].agg(["mean", "std"]))

    results_path = RESULTS_DIR / "lr_seeds.csv"
    results.to_csv(results_path, index=False)
    print("Saved:", results_path)


if __name__ == "__main__":
    main()
