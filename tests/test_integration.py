
"""Integration tests for the complete Trainova ML workflow."""

import numpy as np
import pandas as pd

from core.data_splitter import split_dataset
from core.model_trainer import train_models
from core.model_evaluator import evaluate_model
from core.model_saver import (
    save_model,
    load_model,
    predict_batch,
    predict_single,
)


def create_classification_data():
    rng = np.random.default_rng(42)

    age = rng.integers(18, 70, 120)
    income = age * 1000 + rng.integers(5000, 20000, 120)

    return pd.DataFrame({
        "age": age,
        "income": income,
        "city": rng.choice(["Sagar", "Bhopal", "Indore"], 120),
        "target": (age > 43).astype(int),
    })


def create_regression_data():
    rng = np.random.default_rng(42)

    age = rng.integers(18, 65, 120)
    income = age * 1000 + rng.integers(5000, 20000, 120)

    return pd.DataFrame({
        "age": age,
        "income": income,
        "city": rng.choice(["Sagar", "Bhopal", "Indore"], 120),
        "target": age * 1000 + income * 0.2,
    })


def test_classification_end_to_end(tmp_path):
    # 1. Create dataset and split it
    df = create_classification_data()

    X_train, X_test, y_train, y_test = split_dataset(
        df, "target", test_size=0.25, stratify=True
    )

    # 2. Train and compare models
    result = train_models(
        X_train, y_train, task="classification", cv=3
    )

    best_model = result["best_model"]

    # 3. Evaluate the best model
    evaluation = evaluate_model(
        best_model, X_test, y_test, task="classification"
    )

    assert evaluation["task"] == "classification"
    assert evaluation["metrics"]
    assert evaluation["confusion_matrix"] is not None

    # 4. Save and load the complete pipeline
    model_path = tmp_path / "classification_model.pkl"

    save_model(best_model, model_path)
    loaded_model = load_model(model_path)

    # 5. Batch prediction
    predictions = predict_batch(loaded_model, X_test)

    assert len(predictions) == len(X_test)

    # 6. Single-row prediction
    single_input = X_test.iloc[0].to_dict()
    prediction = predict_single(loaded_model, single_input)

    assert prediction in [0, 1]


def test_regression_end_to_end(tmp_path):
    # 1. Create dataset and split it
    df = create_regression_data()

    X_train, X_test, y_train, y_test = split_dataset(
        df, "target", test_size=0.25
    )

    # 2. Train and compare models
    result = train_models(
        X_train, y_train, task="regression", cv=3
    )

    best_model = result["best_model"]

    # 3. Evaluate the best model
    evaluation = evaluate_model(
        best_model, X_test, y_test, task="regression"
    )

    assert evaluation["task"] == "regression"
    assert evaluation["metrics"]
    assert evaluation["confusion_matrix"] is None

    # 4. Save and load the complete pipeline
    model_path = tmp_path / "regression_model.pkl"

    save_model(best_model, model_path)
    loaded_model = load_model(model_path)

    # 5. Batch prediction
    predictions = predict_batch(loaded_model, X_test)

    assert len(predictions) == len(X_test)

    # 6. Single-row prediction
    single_input = X_test.iloc[0].to_dict()
    prediction = predict_single(loaded_model, single_input)

    assert isinstance(prediction, (float, int, np.number))

