import numpy as np
import pandas as pd
import requests as rq
from pathlib import Path


# --------------------------------------------------
# 1. Load or download the yearly data
# --------------------------------------------------

url = "https://ffiec.cfpb.gov/v2/data-browser-api/view/csv"

yearly_data = []
data_dir = Path(__file__).resolve().parent.parent / "data"

for year in range(2018, 2025):
    csv_path = data_dir / f"hmda_{year}_RI.csv"

    if csv_path.exists():
        print(f"{year}: loading existing file: {csv_path.name}")

    else:
        params = {
            "years": str(year),
            "states": "RI",
            "loan_purposes": "1"
        }

        print(f"{year}: downloading...")

        response = rq.get(
            url,
            params=params,
            timeout=180
        )

        if response.status_code == 403:
            raise RuntimeError(
                f"The HMDA server refused the {year} download (HTTP 403). "
                f"Download that year's Rhode Island home-purchase CSV "
                f"through the HMDA Data Browser and save it as:\n{csv_path}"
            )

        response.raise_for_status()

        # Avoid saving an HTML error page as a CSV.
        if "text/html" in response.headers.get("Content-Type", "").lower():
            raise RuntimeError(
                f"{year}: the server returned HTML instead of CSV data."
            )

        csv_path.write_bytes(response.content)
        print("Saved to:", csv_path)

    raw_df = pd.read_csv(
        csv_path,
        dtype=str,
        keep_default_na=False
    )

    # Verify that the file matches the requested data.
    required_columns = {
        "activity_year",
        "state_code",
        "loan_purpose"
    }

    missing = required_columns - set(raw_df.columns)

    if missing:
        raise ValueError(
            f"{csv_path.name} is missing columns: {sorted(missing)}"
        )

    if raw_df.empty:
        raise ValueError(
            f"{csv_path.name} contains no observations."
        )

    if not (
        raw_df["activity_year"].eq(str(year)).all()
        and raw_df["state_code"].eq("RI").all()
        and raw_df["loan_purpose"].eq("1").all()
    ):
        raise ValueError(
            f"{csv_path.name} must contain only {year} "
            "Rhode Island home-purchase applications."
        )

    yearly_data.append(raw_df)

# Combine all seven years with a unique row index.
raw_df = pd.concat(yearly_data, ignore_index=True)

print("Rows and columns:", raw_df.shape)
print("Column names:", raw_df.columns.tolist())


# --------------------------------------------------
# 2. Select columns and eligible applications
# --------------------------------------------------

needed_columns = [
    "activity_year",
    "action_taken",
    "loan_amount",
    "income",
    "debt_to_income_ratio",
    "loan_to_value_ratio",
    "property_value",
    "loan_type",
    "occupancy_type",
    "construction_method",
    "total_units",
    "loan_term",
    "county_code",
    "lien_status",
    "conforming_loan_limit",
    "open-end_line_of_credit",
    "business_or_commercial_purpose",
    "interest_only_payment",
    "balloon_payment",
    "submission_of_application",
    "aus-1",
    "applicant_credit_score_type",
    "co-applicant_credit_score_type",
    "tract_population",
    "tract_to_msa_income_percentage",
    "tract_owner_occupied_units",
    "tract_one_to_four_family_homes",
    "tract_median_age_of_housing_units",
    "lei"
]

missing_columns = set(needed_columns) - set(raw_df.columns)
print("Missing columns:", missing_columns)

if missing_columns:
    raise ValueError(
        f"The following columns are missing: {sorted(missing_columns)}"
    )

expected_years = {str(year) for year in range(2018, 2025)}

if set(raw_df["activity_year"].unique()) != expected_years:
    raise ValueError(
        "The data must contain all requested years from 2018 to 2024."
    )

df = raw_df[needed_columns].copy()

# Keep only actions 1, 2, and 3.
df = df.loc[
    df["action_taken"].isin(["1", "2", "3"])
].copy()

# Target: 1 = denied; 0 = not denied.
df["denied"] = (df["action_taken"] == "3").astype(int)

print("Eligible dataset shape:", df.shape)

# Convert activity_year to integers.
df["activity_year"] = pd.to_numeric(
    df["activity_year"],
    errors="raise"
).astype(int)

# Every requested year must still have eligible applications.
if set(df["activity_year"].unique()) != set(range(2018, 2025)):
    raise ValueError(
        "Every year from 2018 to 2024 must have eligible applications."
    )


# --------------------------------------------------
# 3. Define development and test periods
# --------------------------------------------------

train_rows = df["activity_year"].between(2018, 2023)
test_rows = df["activity_year"].eq(2024)

# Use only development data for exploratory summaries.
development_df = df.loc[train_rows].copy()

print("\nDevelopment target counts (2018-2023):")
print(development_df["denied"].value_counts().sort_index())

print(
    f"\nDevelopment denial rate: "
    f"{development_df['denied'].mean():.2%}"
)


# --------------------------------------------------
# 4. Summarize unavailable values in development data
# --------------------------------------------------

feature_df = development_df.drop(
    columns=["activity_year", "action_taken", "denied"]
)

unavailable = (
    feature_df.isna()
    | feature_df.isin(["", "NA", "Exempt"])
)

missing_summary = pd.DataFrame({
    "unavailable_count": unavailable.sum(),
    "unavailable_percent": unavailable.mean() * 100
})

print("\nUnavailable values in development data:")
print(
    missing_summary.sort_values(
        "unavailable_percent",
        ascending=False
    )
)


# --------------------------------------------------
# 5. Define feature types and convert numeric columns
# --------------------------------------------------

numeric_features = [
    "loan_amount",
    "income",
    "loan_to_value_ratio",
    "property_value",
    "loan_term",
    "tract_population",
    "tract_to_msa_income_percentage",
    "tract_owner_occupied_units",
    "tract_one_to_four_family_homes",
    "tract_median_age_of_housing_units"
]

categorical_features = [
    "debt_to_income_ratio",
    "loan_type",
    "occupancy_type",
    "construction_method",
    "total_units",
    "county_code",
    "lien_status",
    "conforming_loan_limit",
    "open-end_line_of_credit",
    "business_or_commercial_purpose",
    "interest_only_payment",
    "balloon_payment",
    "submission_of_application",
    "aus-1",
    "applicant_credit_score_type",
    "co-applicant_credit_score_type",
    "lei"
]

# Fixed conversions only: no imputer or scaler is fitted here.
for column in numeric_features:
    df[column] = pd.to_numeric(
        df[column].replace(["", "NA", "Exempt"], np.nan),
        errors="raise"
    )

# Refresh after converting numeric columns in df.
development_df = df.loc[train_rows].copy()

print("\nNumerical data types:")
print(development_df[numeric_features].dtypes)

print("\nNumerical summary:")
print(development_df[numeric_features].describe())

print("\nCategorical data types:")
print(development_df[categorical_features].dtypes)

print("\nCategorical summary:")
print(
    development_df[categorical_features].describe(include="all")
)


# --------------------------------------------------
# 6. Create predictors and target from ALL years
# --------------------------------------------------

# activity_year and action_taken are not model predictors.
X = df[numeric_features + categorical_features].copy()
y = df["denied"].copy()

# Development data: 2018-2023.
# preprocess_cv.py will create the five expanding-year folds.
X_train = X.loc[train_rows].copy()
y_train = y.loc[train_rows].copy()

# Held-out test data: 2024.
X_test = X.loc[test_rows].copy()
y_test = y.loc[test_rows].copy()

print(f"\nDevelopment (2018-2023): {len(X_train)} rows")
print(f"Reserved test (2024): {len(X_test)} rows")


# --------------------------------------------------
# 7. Save both splits, retaining activity_year
# --------------------------------------------------

for name, X_part, y_part in [
    ("train", X_train, y_train),
    ("test", X_test, y_test)
]:
    split_df = X_part.copy()

    # Retrieve the year from the full df, which includes 2024.
    # Save it as metadata for splitting, not as a model predictor.
    split_df.insert(
        0,
        "activity_year",
        df.loc[X_part.index, "activity_year"]
    )

    split_df["denied"] = y_part

    output_path = data_dir / f"hmda_{name}.csv"
    split_df.to_csv(output_path, index=False)

    print("Saved:", output_path)

# Save the unavailable-value summary for development data only.
missing_summary.to_csv(
    data_dir / "hmda_missing_summary.csv",
    index_label="feature"
)
