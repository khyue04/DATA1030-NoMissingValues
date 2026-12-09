from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    FunctionTransformer,
    StandardScaler,
    OneHotEncoder,
    OrdinalEncoder
)

from missing_value_tools import (
    continuous_imputer,
    signed_log,
    dti_categories,
    units_levels,
    continuous_ftrs,
    ordinal_ftrs,
    categorical_ftrs
)


# activity_year is deliberately excluded from the predictors.
FEATURES = continuous_ftrs + ordinal_ftrs + categorical_ftrs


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
