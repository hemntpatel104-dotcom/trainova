
"""model_trainer.py - Train and compare machine learning models."""

import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_validate

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from core.preprocessor import build_preprocessor


class ModelTrainingError(ValueError):
    """Raised when model training fails."""


def train_models(
    X_train,
    y_train,
    task,
    cv=5,
    random_state=42
):
    """Train and compare multiple classification or regression models."""

    if not isinstance(X_train, pd.DataFrame):
        raise TypeError("X_train must be a Pandas DataFrame.")

    if X_train.empty:
        raise ModelTrainingError("Training features cannot be empty.")

    if X_train.columns.has_duplicates:
        raise ModelTrainingError("Duplicate feature columns are not allowed.")

    if not isinstance(y_train, (pd.Series, pd.DataFrame)):
        raise TypeError("y_train must be a Pandas Series or DataFrame.")

    if isinstance(y_train, pd.DataFrame) and y_train.shape[1] != 1:
        raise ModelTrainingError("Target must contain exactly one column.")

    y_train = y_train.squeeze()

    if len(X_train) != len(y_train):
        raise ModelTrainingError("Features and target lengths do not match.")

    if y_train.isna().any():
        raise ModelTrainingError("Target contains missing values.")

    if y_train.nunique() < 2:
        raise ModelTrainingError("Target must contain at least 2 unique values.")

    if task not in ("classification", "regression"):
        raise ModelTrainingError("Task must be classification or regression.")

    if (
        not isinstance(cv, int)
        or isinstance(cv, bool)
        or cv < 2
        or cv > len(X_train)
    ):
        raise ModelTrainingError("Invalid cross-validation value.")

    if task == "classification":

        if y_train.value_counts().min() < cv:
            raise ModelTrainingError(
                "Each class must have at least cv samples."
            )

        models = {
            "Logistic Regression": LogisticRegression(
                max_iter=1000,
                random_state=random_state
            ),
            "Decision Tree": DecisionTreeClassifier(
                random_state=random_state
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=100,
                random_state=random_state
            )
        }
        scoring = {
            "accuracy": "accuracy",
            "precision": "precision_weighted",
            "recall": "recall_weighted",
            "f1": "f1_weighted"
            }

        primary_metric = "f1"

    else:

        models = {
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(
                random_state=random_state
            ),
            "Random Forest": RandomForestRegressor(
                n_estimators=100,
                random_state=random_state
            )
        }

        scoring = {
            "r2": "r2",
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error"
        }

        primary_metric = "r2"

    results = []
    trained_models = {}

    try:
        preprocessor = build_preprocessor(X_train)

        for name, estimator in models.items():

            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("model", estimator)
            ])

            scores = cross_validate(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                scoring=scoring,
                error_score="raise"
            )

            pipeline.fit(X_train, y_train)

            result = {"model": name}

            for metric in scoring:
                values = scores[f"test_{metric}"]

                # Convert negative MAE and RMSE into positive values.
                if metric in ("mae", "rmse"):
                    values = -values

                result[f"mean_{metric}"] = values.mean()
                result[f"std_{metric}"] = values.std()

            results.append(result)
            trained_models[name] = pipeline

    except Exception as error:
        raise ModelTrainingError(
            f"Model training failed: {error}"
        ) from error

    leaderboard = pd.DataFrame(results)

    leaderboard = leaderboard.sort_values(
        by=f"mean_{primary_metric}",
        ascending=False
    ).reset_index(drop=True)

    best_model_name = leaderboard.iloc[0]["model"]

    return {
        "leaderboard": leaderboard,
        "best_model_name": best_model_name,
        "best_model": trained_models[best_model_name],
        "trained_models": trained_models
    }
