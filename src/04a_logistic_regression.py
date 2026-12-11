import argparse
from pathlib import Path

from sklearn.linear_model import LogisticRegression

from missing_value_tools import read_split, missing_audit
from cross_validation import make_year_folds, run_all_seeds


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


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
        model=LogisticRegression(max_iter=1000, class_weight="balanced"),
        param_grid={
            "model__C": [0.01, 0.03, 0.1, 0.3, 1]
        },
        train=train,
        evaluate_test=args.evaluate_test,
        n_jobs=1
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
