import pandas as pd
import pytest
from core.data_profiler import (
    profile_dataset,
    DataProfilingError
)
def sample_dataset():
    return pd.DataFrame({
        "age": [20, 25, 30, 35, 100],
        "salary": [20000, 30000, 40000, 50000, 90000],
        "city": ["Sagar", "Bhopal", "Sagar", "Indore", "Bhopal"],
        "active": [True, False, True, True, False]
    })
def test_dataset_overview():
    result = profile_dataset(sample_dataset())

    assert result["dataset_overview"]["total_rows"] == 5
    assert result["dataset_overview"]["total_columns"] == 4

def test_feature_detection():
    result = profile_dataset(sample_dataset())

    assert result["dataset_overview"]["numerical_features"] == 2
    assert result["dataset_overview"]["categorical_features"] == 1
    assert result["dataset_overview"]["boolean_features"] == 1

def test_missing_values():
    df = sample_dataset()
    df.loc[0, "age"] = None

    result = profile_dataset(df)

    assert result["data_quality"]["total_missing_values"] == 1
    assert result["column_profiles"]["age"]["missing_count"] == 1

def test_duplicate_rows():
    df = pd.concat(
        [sample_dataset(), sample_dataset().iloc[[0]]],
        ignore_index=True
    )

    result = profile_dataset(df)

    assert result["data_quality"]["duplicate_rows"] == 1

def test_outlier_analysis():
    result = profile_dataset(sample_dataset())

    assert "age" in result["outlier_analysis"]
    assert result["outlier_analysis"]["age"]["outlier_count"] >= 1

def test_correlation_analysis():
    result = profile_dataset(sample_dataset())

    assert "age" in result["correlation_matrix"]
    assert "salary" in result["correlation_matrix"]

def test_empty_dataset():
    with pytest.raises(DataProfilingError):
        profile_dataset(pd.DataFrame())

def test_invalid_input():
    with pytest.raises(TypeError):
        profile_dataset("invalid dataset")
