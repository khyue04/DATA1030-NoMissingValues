import argparse
from pathlib import Path

from sklearn.neighbors import KNeighborsClassifier

import cross_validation as cv
from missing_value_tools import missing_audit, read_split


# The script can live directly in Final_Presentation/ or in its src/ folder.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name == "src" else SCRIPT_DIR
RESULTS_DIR = PROJECT_DIR / "results"


def main():
    parser = argparse.ArgumentParser(
        description="Tune KNN for HMDA loan denial using average precision."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Folder containing hmda_train.csv and, for final evaluation, hmda_test.csv."
    )
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Evaluate 2024 after model and hyperparameter choices are final."
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Parallel grid-search jobs (default: 1 to limit memory use)."
    )
    args = parser.parse_args()

    if args.data_dir is not None:
        candidates = [args.data_dir.expanduser().resolve()]
    else:
        candidates = [PROJECT_DIR / "data", PROJECT_DIR]
        old_data_dir = SCRIPT_DIR.parent / "data"
        if old_data_dir not in candidates:
            candidates.append(old_data_dir)

    for data_dir in candidates:
        train_path = data_dir / "hmda_train.csv"
        if train_path.is_file():
            break
    else:
        checked = "\n".join(str(folder / "hmda_train.csv") for folder in candidates)
        parser.error(f"Could not find the training split. Checked:\n{checked}\n"
                     "Use --data-dir to specify the folder containing hmda_train.csv.")

    # The shared 2024 evaluator reads its test file from cv.DATA_DIR.
    cv.DATA_DIR = data_dir
    if args.evaluate_test and not (data_dir / "hmda_test.csv").is_file():
        parser.error(f"2024 evaluation requires {data_dir / 'hmda_test.csv'}")

    print("Training file:", train_path)
    train = read_split(train_path)
    folds = cv.make_year_folds(train)
    for year, (train_idx, val_idx) in enumerate(folds, start=2019):
        print(
            f"Fold {year - 2018}: train 2018-{year - 1} "
            f"({len(train_idx)} rows), validate {year} ({len(val_idx)} rows)"
        )

    print("\nMissing-value audit (2018-2023 only):")
    print(missing_audit(train))

    # Uniform weights give each neighbor one vote. Distance weights give
    # closer neighbors more influence on the predicted denial probability.
    # run_all_seeds applies the shared average_precision scorer for class 1.
    results = cv.run_all_seeds(
        model=KNeighborsClassifier(),
        param_grid={
            "model__n_neighbors": [25, 30, 35, 40, 45],
            "model__weights": ["uniform", "distance"]
        },
        impute=True,
        train=train,
        evaluate_test=args.evaluate_test,
        n_jobs=args.n_jobs
    )

    print("\nAverage precision (AP) by seed and validation year:")
    print(results.to_string(index=False))

    score_columns = ["cv_score"]
    if args.evaluate_test:
        score_columns.append("test_score")
    print("\nMean and standard deviation of AP across seeds:")
    print(results[score_columns].agg(["mean", "std"]))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_path = RESULTS_DIR / "knn_seeds.csv"
    results.to_csv(results_path, index=False)
    print("Saved:", results_path)


if __name__ == "__main__":
    main()
