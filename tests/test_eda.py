
import pandas as pd
import pytest
import matplotlib.pyplot as plt

from core.eda import generate_eda_report, EDAError


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def sample_dataset():
    return pd.DataFrame({
        "age": [20, 25, 30, 35, 100, 28],
        "salary": [20000, 30000, 40000, 50000, 90000, 35000],
        "city": ["Sagar", "Bhopal", "Sagar", "Indore", "Bhopal", "Sagar"],
        "active": [True, False, True, True, False, True]
    })


def test_eda_report_structure():
    result = generate_eda_report(sample_dataset())

    assert "figures" in result
    assert "insights" in result
    assert "profile" in result

    assert isinstance(result["figures"], dict)
    assert isinstance(result["insights"], list)


def test_numerical_visualizations():
    result = generate_eda_report(sample_dataset())

    assert "distribution_age" in result["figures"]
    assert "distribution_salary" in result["figures"]

    assert "boxplot_age" in result["figures"]
    assert "boxplot_salary" in result["figures"]


def test_categorical_visualizations():
    result = generate_eda_report(sample_dataset())

    assert "countplot_city" in result["figures"]
    assert "countplot_active" in result["figures"]


def test_correlation_heatmap():
    result = generate_eda_report(sample_dataset())

    assert "correlation_heatmap" in result["figures"]


def test_missing_value_insight():
    df = sample_dataset()
    df.loc[0, "age"] = None

    result = generate_eda_report(df)

    assert any(
        "missing values" in insight
        for insight in result["insights"]
    )


def test_duplicate_row_insight():
    df = pd.concat(
        [sample_dataset(), sample_dataset().iloc[[0]]],
        ignore_index=True
    )

    result = generate_eda_report(df)

    assert any(
        "duplicate rows" in insight
        for insight in result["insights"]
    )


def test_invalid_input():
    with pytest.raises(TypeError):
        generate_eda_report("invalid dataset")


def test_empty_dataset():
    with pytest.raises(EDAError):
        generate_eda_report(pd.DataFrame())


def test_invalid_feature_limit():
    with pytest.raises(EDAError):
        generate_eda_report(
            sample_dataset(),
            max_numeric_features=0
        )
