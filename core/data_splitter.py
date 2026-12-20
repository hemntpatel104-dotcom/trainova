
from sklearn.model_selection import train_test_split


class SplitError(ValueError):
    """Raised when dataset splitting fails."""


def split_dataset(
    df,
    target_column,
    test_size=0.2,
    random_state=42,
    stratify=False
):
    """Split dataset into training and testing sets."""

    import pandas as pd

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if df.empty or len(df) < 2:
        raise SplitError("Dataset must contain at least 2 rows.")

    if target_column not in df.columns:
        raise SplitError("Target column not found.")

    if len(df.columns) < 2:
        raise SplitError("Dataset must contain at least one feature.")

    if (
        not isinstance(test_size, (int, float))
        or isinstance(test_size, bool)
        or not 0 < test_size < 1
    ):
        raise SplitError("test_size must be between 0 and 1.")

    X = df.drop(columns=[target_column])
    y = df[target_column]

    if y.isna().any():
        raise SplitError("Target column contains missing values.")

    if stratify:
        if y.value_counts().min() < 2:
            raise SplitError(
                "Each target class needs at least 2 samples for stratification."
            )

    try:
        return train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y if stratify else None
        )
    except ValueError as error:
        raise SplitError(str(error)) from error
