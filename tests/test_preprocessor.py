
import numpy as np
import pandas as pd
import pytest

from core.preprocessor import (
    build_preprocessor,
    PreprocessingError
)


def sample_dataset():
    return pd.DataFrame({
        "age": [20, np.nan, 40, 30],
        "salary": [30000, 50000, np.nan, 40000],
        "city": ["Sagar", "Bhopal", None, "Sagar"]
    })


def test_preprocessor_output():
    df = sample_dataset()

    preprocessor = build_preprocessor(df)
    result = preprocessor.fit_transform(df)

    if hasattr(result, "toarray"):
        result = result.toarray()

    assert result.shape[0] == len(df)
    assert not np.isnan(result).any()


def test_unknown_category():
    df = sample_dataset()
    preprocessor = build_preprocessor(df)

    preprocessor.fit(df)

    new_data = pd.DataFrame({
        "age": [25],
        "salary": [35000],
        "city": ["Jabalpur"]
    })

    result = preprocessor.transform(new_data)

    assert result.shape[0] == 1


def test_invalid_input():
    with pytest.raises(TypeError):
        build_preprocessor("invalid data")


def test_empty_dataset():
    with pytest.raises(PreprocessingError):
        build_preprocessor(pd.DataFrame())
