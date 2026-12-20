
import numpy as np
import pandas as pd
import pytest

from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.pipeline import Pipeline

from core.model_evaluator import (
    evaluate_model,
    ModelEvaluationError
)


def sample_classification_data():
    X = pd.DataFrame({
        "feature": [1, 2, 3, 4, 5, 6, 7, 8]
    })

    y = pd.Series([0, 0, 0, 0, 1, 1, 1, 1])

    return X, y


def sample_regression_data():
    X = pd.DataFrame({
        "feature": [1, 2, 3, 4, 5, 6]
    })

    y = pd.Series([10, 20, 30, 40, 50, 60])

    return X, y


def test_classification_evaluation():
    X, y = sample_classification_data()

    model = DummyClassifier(strategy="most_frequent")
    model.fit(X, y)

    result = evaluate_model(model, X, y, "classification")

    assert result["task"] == "classification"
    assert "accuracy" in result["metrics"]
    assert "precision" in result["metrics"]
    assert "recall" in result["metrics"]
    assert "f1" in result["metrics"]
    assert result["confusion_matrix"].shape == (2, 2)


def test_regression_evaluation():
    X, y = sample_regression_data()

    model = DummyRegressor(strategy="mean")
    model.fit(X, y)

    result = evaluate_model(model, X, y, "regression")

    assert result["task"] == "regression"
    assert "mae" in result["metrics"]
    assert "mse" in result["metrics"]
    assert "rmse" in result["metrics"]
    assert "r2" in result["metrics"]
    assert result["confusion_matrix"] is None


def test_invalid_model():
    X, y = sample_classification_data()

    with pytest.raises(TypeError):
        evaluate_model("invalid", X, y, "classification")


def test_invalid_input():
    X, y = sample_classification_data()

    with pytest.raises(TypeError):
        evaluate_model(
            DummyClassifier(),
            "invalid",
            y,
            "classification"
        )


def test_empty_dataset():
    X = pd.DataFrame()
    y = pd.Series(dtype=float)

    with pytest.raises(ModelEvaluationError):
        evaluate_model(
            DummyRegressor(),
            X,
            y,
            "regression"
        )


def test_invalid_task():
    X, y = sample_classification_data()

    model = DummyClassifier()
    model.fit(X, y)

    with pytest.raises(ModelEvaluationError):
        evaluate_model(model, X, y, "invalid")


def test_mismatched_lengths():
    X, y = sample_classification_data()

    model = DummyClassifier()
    model.fit(X, y)

    with pytest.raises(ModelEvaluationError):
        evaluate_model(
            model,
            X,
            y.iloc[:-1],
            "classification"
        )


def test_missing_target_values():
    X, y = sample_classification_data()
    y.iloc[0] = np.nan

    model = DummyClassifier()
    model.fit(X, pd.Series([0, 0, 0, 0, 1, 1, 1, 1]))

    with pytest.raises(ModelEvaluationError):
        evaluate_model(model, X, y, "classification")
