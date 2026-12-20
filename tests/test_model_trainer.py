
import pandas as pd
import pytest

from core.model_trainer import (
    train_models,
    ModelTrainingError
)


def sample_classification_data():
    X = pd.DataFrame({
        "age": range(30),
        "salary": range(30000, 60000, 1000),
        "city": ["Delhi", "Mumbai", "Bhopal"] * 10
    })

    y = pd.Series([0, 1] * 15)

    return X, y


def sample_regression_data():
    X = pd.DataFrame({
        "area": range(30, 60),
        "bedrooms": [2, 3, 4] * 10,
        "location": ["A", "B", "C"] * 10
    })

    y = pd.Series([value * 2 + 10 for value in range(30)])

    return X, y


def test_classification_training():
    X, y = sample_classification_data()

    result = train_models(
        X, y,
        task="classification",
        cv=3
    )

    assert len(result["leaderboard"]) == 3
    assert result["best_model"] is not None
    assert len(result["trained_models"]) == 3

    # Classification metrics
    assert "mean_accuracy" in result["leaderboard"].columns
    assert "mean_precision" in result["leaderboard"].columns
    assert "mean_recall" in result["leaderboard"].columns
    assert "mean_f1" in result["leaderboard"].columns


def test_regression_training():
    X, y = sample_regression_data()

    result = train_models(
        X, y,
        task="regression",
        cv=3
    )

    assert len(result["leaderboard"]) == 3
    assert result["best_model"] is not None

    # Regression metrics
    assert "mean_r2" in result["leaderboard"].columns
    assert "mean_mae" in result["leaderboard"].columns
    assert "mean_rmse" in result["leaderboard"].columns

    assert (result["leaderboard"]["mean_mae"] >= 0).all()
    assert (result["leaderboard"]["mean_rmse"] >= 0).all()

def test_leaderboard_sorting():
    X, y = sample_classification_data()

    result = train_models(X, y, "classification", cv=3)

    scores = result["leaderboard"]["mean_f1"]

    assert scores.is_monotonic_decreasing



def test_invalid_input():
    with pytest.raises(TypeError):
        train_models(
            "invalid",
            pd.Series([0, 1]),
            "classification"
        )


def test_invalid_task():
    X, y = sample_classification_data()

    with pytest.raises(ModelTrainingError):
        train_models(X, y, task="invalid")


def test_missing_target_values():
    X, y = sample_classification_data()
    y.iloc[0] = None

    with pytest.raises(ModelTrainingError):
        train_models(X, y, "classification", cv=3)


def test_invalid_cv():
    X, y = sample_classification_data()

    with pytest.raises(ModelTrainingError):
        train_models(X, y, "classification", cv=1)


def test_mismatched_lengths():
    X, y = sample_classification_data()

    with pytest.raises(ModelTrainingError):
        train_models(X, y.iloc[:-1], "classification", cv=3)
