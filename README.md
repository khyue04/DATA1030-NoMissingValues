# Mortgage Denial Prediction Using Rhode Island HMDA Data

**DATA 1030 Project**

## Project Overview

This project aims to predict whether a home-purchase mortgage application in Rhode Island will be denied, using Home Mortgage Disclosure Act (HMDA) data from 2018 to 2024.

We compare machine learning models, identify features that contribute most to their predictions, and evaluate how well models trained on earlier years perform on later applications.

Why Rhode Island? RI is the community we live in; a state-level model reflects local lenders, prices, and neighborhoods.

Intended users: lenders for second-look review, regulators and fair-housing groups for auditing, and housing counselors for pre-application checks.

## Key Results

- **XGBoost performed best.** Mean validation average precision (PR-AUC) across the five expanding-year folds, averaged over five seeds:

  | Model | Validation PR-AUC (mean ± SD) |
  |---|---|
  | XGBoost | 0.603 ± 0.0004 |
  | Random forest | 0.595 ± 0.001 |
  | Logistic regression | 0.439 ± 0.0002 |
  | KNN | 0.401 ± 0.0001 |

- **XGBoost held up on the 2024 test set.** PR-AUC was 0.614 ± 0.005, compared with a no-skill baseline of 0.094 (the 2024 denial rate). At the selected threshold: precision 0.650, recall 0.504, F1 0.568, accuracy 0.928. Predicting "not denied" for everyone would already give 0.906 accuracy, so accuracy alone is misleading here.

- **Debt-to-income ratio is the most important feature.** It ranked first in permutation importance for all five seeds: shuffling it lowered 2024 PR-AUC by 0.346 on average. It was also first in mean absolute SHAP. Lender (LEI), loan-to-value ratio, property value and the automated underwriting system result (aus-1) come next in both methods.

## Dataset

We use publicly available HMDA data from the [Consumer Financial Protection Bureau (CFPB)](https://ffiec.cfpb.gov/data-browser/).

Scope: state = RI, years = 2018 - 2024, loan_purpose = 1 (home purchase), action_taken = 1, 2, 3

After filtering for eligible application outcomes, the dataset contains **104,779 records**.

The binary target variable, `denied`, is defined as:

- **0 (Not denied):** Loan originated (`action_taken = 1`) or application approved but not accepted (`action_taken = 2`).
- **1 (Denied):** Application denied (`action_taken = 3`).

The dataset contains 94,870 not-denied applications (90.54%) and 9,909 denied applications (9.46%).

Data split:

- **Development set (2018–2023):** used for model tuning with five expanding-year folds (train on all earlier years, validate on the next year: 2019, 2020, 2021, 2022, 2023).
- **Test set (2024):** held out and used only for final evaluation.

The data files are not stored in this repository. They are downloaded by `src/01_data_download_split.py` (see below).

## Repository Structure

```text
├── data/               # downloaded and split HMDA files (created by step 1, not tracked)
├── figures/            # saved plots
├── report/             # project report (DATA_1030_Project.pdf)
├── results/            # model outputs and metrics (CSV)
├── src/
│   ├── 01_data_download_split.py     # download HMDA data via API, create train/test split
│   ├── 02_eda.ipynb                  # exploratory data analysis
│   ├── 03a_missing_values.py         # missing-value audit and figure
│   ├── 04a_logistic_regression.py    # logistic regression
│   ├── 04b_knn.py                    # k-nearest neighbors
│   ├── 04c_xgboost.ipynb             # XGBoost (tuning, threshold, 2024 test)
│   ├── 04d_randomforest.py           # random forest
│   ├── 05a_permutation_importance.py # XGBoost permutation importance on 2024
│   ├── 05b_shap_importance.py        # XGBoost SHAP values on 2024
│   ├── missing_value_tools.py        # helper: feature lists, data reader, imputer
│   ├── preprocess.py                 # helper: preprocessing pipeline
│   └── cross_validation.py           # helper: year-based folds, tuning across seeds
├── environment.yml
├── .gitignore
├── LICENSE
└── README.md
```

## How to Reproduce

### 1. Set up the environment

Clone the repository and create the conda environment from `environment.yml`:

```bash
git clone https://github.com/khyue04/DATA1030-NoMissingValues.git
cd DATA1030-NoMissingValues
conda env create -f environment.yml
conda activate hmda-project
```

### 2. Download and split the data

Run all code from inside the `src/` folder, because several scripts use paths relative to it (for example `../data/hmda_train.csv`).

```bash
cd src
python 01_data_download_split.py
```

This script:

- calls the HMDA Data Browser API once per year (2018–2024) for Rhode Island home-purchase applications, and skips any year whose CSV is already saved;
- keeps `action_taken` 1, 2 and 3 and creates the `denied` target;
- saves `hmda_train.csv` (2018–2023), `hmda_test.csv` (2024) and `hmda_missing_summary.csv`.

If the server refuses a download (HTTP 403), the script stops and tells you which year's CSV to download manually from the [HMDA Data Browser](https://ffiec.cfpb.gov/data-browser/) and where to save it. Run the script again afterwards.

### 3. (Optional) Exploratory analysis and missing values

```bash
jupyter notebook 02_eda.ipynb
python 03a_missing_values.py
```

### 4. Run a model

Each model is a separate file, so you can run only the model you want. All model files import functions from the three helper files, so `missing_value_tools.py`, `preprocess.py` and `cross_validation.py` must stay in the same `src/` folder as the model files.

Every model is tuned with the same five expanding-year folds, uses average precision (PR-AUC) as the scoring metric, and is repeated for five random seeds (7, 42, 123, 1030, 2026).

```bash
# Logistic regression
python 04a_logistic_regression.py

# K-nearest neighbors
python 04b_knn.py

# Random forest
python 04d_randomforest.py

# XGBoost (notebook)
jupyter notebook 04c_xgboost.ipynb
```

For logistic regression and KNN, add `--evaluate-test` to also score the 2024 test set. Only do this after model and hyperparameter choices are final.

```bash
python 04a_logistic_regression.py --evaluate-test
python 04b_knn.py --evaluate-test
```

Results are saved as CSV files: `lr_seeds.csv`, `knn_seeds.csv`, `rf_seeds.csv`, and for XGBoost `xgb_seeds.csv`, `xgb_cv_all.csv` and `xgb_test.csv`.

### 5. Feature importance (XGBoost)

These scripts need `results/xgb_seeds.csv`, so run the XGBoost notebook first.

```bash
python 05a_permutation_importance.py
python 05b_shap_importance.py
```

They refit the selected XGBoost model for each seed and compute permutation importance and SHAP values on the 2024 applications. Tables are saved to `results/` and figures to `figures/`.
