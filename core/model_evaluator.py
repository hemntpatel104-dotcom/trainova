
"""model_evaluator.py - Evaluate trained machine learning models."""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


class ModelEvaluationError(ValueError):
    """Raised when model evaluation fails."""


def evaluate_model(model, X_test, y_test, task):
    """Evaluate a trained classification or regression model."""

    if not hasattr(model, "predict"):
        raise TypeError("Model must have a predict method.")

    if not isinstance(X_test, pd.DataFrame):
        raise TypeError("X_test must be a Pandas DataFrame.")

    if X_test.empty:
        raise ModelEvaluationError("Test features cannot be empty.")

    if not isinstance(y_test, (pd.Series, pd.DataFrame)):
        raise TypeError("y_test must be a Pandas Series or DataFrame.")

    if isinstance(y_test, pd.DataFrame) and y_test.shape[1] != 1:
        raise ModelEvaluationError("Target must contain exactly one column.")

    y_test = y_test.squeeze()

    if len(X_test) != len(y_test):
        raise ModelEvaluationError(
            "Features and target lengths do not match."
        )

    if y_test.isna().any():
        raise ModelEvaluationError("Target contains missing values.")

    if task not in ("classification", "regression"):
        raise ModelEvaluationError(
            "Task must be classification or regression."
        )

    try:
        predictions = model.predict(X_test)

        if task == "classification":

            metrics = {
                "accuracy": accuracy_score(y_test, predictions),
                "precision": precision_score(
                    y_test, predictions,
                    average="weighted",
                    zero_division=0
                ),
                "recall": recall_score(
                    y_test, predictions,
                    average="weighted",
                    zero_division=0
                ),
                "f1": f1_score(
                    y_test, predictions,
                    average="weighted",
                    zero_division=0
                )
            }

            matrix = confusion_matrix(y_test, predictions)

            # ROC-AUC is calculated only when probabilities are available.
            if hasattr(model, "predict_proba") and y_test.nunique() == 2:
                probabilities = model.predict_proba(X_test)[:, 1]

                metrics["roc_auc"] = roc_auc_score(
                    y_test, probabilities
                )

            return {
                "task": task,
                "metrics": metrics,
                "confusion_matrix": matrix
            }

        else:

            mse = mean_squared_error(y_test, predictions)

            metrics = {
                "mae": mean_absolute_error(y_test, predictions),
                "mse": mse,
                "rmse": np.sqrt(mse),
                "r2": r2_score(y_test, predictions)
            }

            return {
                "task": task,
                "metrics": metrics,
                "confusion_matrix": None
            }

    except Exception as error:
        raise ModelEvaluationError(
            f"Model evaluation failed: {error}"
        ) from error
