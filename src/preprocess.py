

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    BINARY_FEATURES,
    EXCLUDED_FEATURES,
    FEATURE_SETS,
    NOMINAL_FEATURES,
    NUMERIC_FEATURES,
    PASS_MARK,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)


def select_features(df, feature_set):
    """Return X (the columns of the chosen feature set) and y (the target)."""
    columns = (
        NUMERIC_FEATURES
        + FEATURE_SETS[feature_set]
        + BINARY_FEATURES
        + NOMINAL_FEATURES
    )
    leaked = [column for column in columns if column in EXCLUDED_FEATURES]
    if leaked:
        raise ValueError(f"Excluded columns found in the features: {leaked}")
    return df[columns], df[TARGET_COLUMN]


def split_data(X, y):
    """Split into train and test with the same pass/fail ratio in both parts."""
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=(y >= PASS_MARK),
    )


def build_preprocessor(feature_set):
    """Build the transformer: scale the numbers, one-hot encode the text."""
    numeric_columns = NUMERIC_FEATURES + FEATURE_SETS[feature_set]
    categorical_columns = BINARY_FEATURES + NOMINAL_FEATURES

    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_encoder, categorical_columns),
        ]
    )

