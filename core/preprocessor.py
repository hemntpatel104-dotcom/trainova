
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class PreprocessingError(ValueError):
    """Raised when preprocessing input is invalid."""


def build_preprocessor(X):
    """Build preprocessing steps based on column data types."""

    if not isinstance(X, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if X.empty:
        raise PreprocessingError("Dataset cannot be empty.")

    if X.columns.has_duplicates:
        raise PreprocessingError("Duplicate column names are not allowed.")

    # Separate numerical and categorical columns
    numerical_columns = X.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = [
        col for col in X.columns
        if col not in numerical_columns
    ]

    transformers = []

    # Numerical preprocessing
    if numerical_columns:
        numerical_pipeline = Pipeline([
            ("imputer", SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )),
            ("scaler", StandardScaler())
        ])

        transformers.append((
            "numerical",
            numerical_pipeline,
            numerical_columns
        ))

    # Categorical preprocessing
    if categorical_columns:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(
                strategy="most_frequent",
                keep_empty_features=True
            )),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore"
            ))
        ])

        transformers.append((
            "categorical",
            categorical_pipeline,
            categorical_columns
        ))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )
