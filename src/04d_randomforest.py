import argparse
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from cross_validation import DATA_DIR, run_all_seeds
from missing_value_tools import read_split

RESULTS_DIR = DATA_DIR.parent / "results"

PARAM_GRID = {
    "model__max_depth": [10, 30],
    "model__max_features": [0.1, 0.3],
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=DATA_DIR / "hmda_train.csv")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    train = read_split(args.train)
    results = run_all_seeds(
        model=RandomForestClassifier(n_estimators=100, n_jobs=1),
        param_grid=PARAM_GRID,
        train=train,
        n_jobs=1,
    )
    args.results_dir.mkdir(parents=True, exist_ok=True)
    output = args.results_dir / "rf_seeds.csv"
    results.to_csv(output, index=False)

    scores = results["cv_score"]
    print(f"Validation AP across seeds: {scores.mean():.4f} ± {scores.std():.4f}")
    print(f"Saved: {output}")

if __name__ == "__main__":
    main()