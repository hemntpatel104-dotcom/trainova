
import pandas as pd
import pytest

from sklearn.ensemble import RandomForestClassifier

from core.model_explainer import (
    explain_model,
    ModelExplainabilityError,
)


@pytest.fixture
def trained_model():
    X = pd.DataFrame({
        "age": [20, 25, 30, 35, 40, 45, 50, 55],
        "income": [20000, 25000, 30000, 35000, 40000, 45000, 50000, 55000],
    })

    y = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])

    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)

    return model, X, y


def test_explain_model_structure(trained_model):
    model, X, y = trained_model

    result = explain_model(model, X, y)

    assert list(result.columns) == [
        "feature",
        "importance_mean",
        "importance_std",
    ]


def test_feature_names(trained_model):
    model, X, y = trained_model

    result = explain_model(model, X, y)

    assert set(result["feature"]) == {"age", "income"}


def test_importance_sorted(trained_model):
    model, X, y = trained_model

    result = explain_model(model, X, y)

    values = result["importance_mean"].tolist()

    assert values == sorted(values, reverse=True)


def test_invalid_model():
    X = pd.DataFrame({"age": [20, 30]})
    y = pd.Series([0, 1])

    with pytest.raises(ModelExplainabilityError):
        explain_model(object(), X, y)


def test_invalid_input(trained_model):
    model, X, y = trained_model

    with pytest.raises(ModelExplainabilityError):
        explain_model(model, [20, 30], y)


def test_empty_dataset(trained_model):
    model, X, y = trained_model

    with pytest.raises(ModelExplainabilityError):
        explain_model(model, X.iloc[0:0], y.iloc[0:0])


def test_mismatched_lengths(trained_model):
    model, X, y = trained_model

    with pytest.raises(ModelExplainabilityError):
        explain_model(model, X, y.iloc[:-1])


def test_invalid_repeats(trained_model):
    model, X, y = trained_model

    with pytest.raises(ModelExplainabilityError):
        explain_model(model, X, y, n_repeats=0)
