
import pandas as pd
import pytest

from core.data_splitter import split_dataset, SplitError


def sample_dataset():
    return pd.DataFrame({
        "age": [20, 21, 22, 23, 24, 25, 26, 27, 28, 29],
        "salary": [20000, 21000, 22000, 23000, 24000,
                   25000, 26000, 27000, 28000, 29000],
        "target": [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    })


def test_train_test_split():
    df = sample_dataset()

    X_train, X_test, y_train, y_test = split_dataset(
        df, "target"
    )

    assert len(X_train) == 8
    assert len(X_test) == 2
    assert "target" not in X_train.columns


def test_stratified_split():
    df = sample_dataset()

    X_train, X_test, y_train, y_test = split_dataset(
        df, "target", stratify=True
    )

    assert y_train.value_counts().to_dict() == {0: 4, 1: 4}
    assert y_test.value_counts().to_dict() == {0: 1, 1: 1}


def test_invalid_input():
    with pytest.raises(TypeError):
        split_dataset("invalid", "target")


def test_missing_target_column():
    with pytest.raises(SplitError):
        split_dataset(sample_dataset(), "unknown")


def test_missing_target_values():
    df = sample_dataset()
    df.loc[0, "target"] = None

    with pytest.raises(SplitError):
        split_dataset(df, "target")


def test_invalid_test_size():
    with pytest.raises(SplitError):
        split_dataset(sample_dataset(), "target", test_size=1)
