
"""model_explainer.py - Explain model feature importance."""

import pandas as pd
from sklearn.inspection import permutation_importance


class ModelExplainabilityError(Exception):
    """Raised when model explanation fails."""


def explain_model(model, X, y, scoring=None, n_repeats=5, random_state=42):
    """Calculate permutation feature importance."""

    if not callable(getattr(model, "predict", None)):
        raise ModelExplainabilityError("Invalid model.")

    if not isinstance(X, pd.DataFrame):
        raise ModelExplainabilityError("X must be a pandas DataFrame.")

    if not isinstance(y, (pd.Series, pd.DataFrame)):
        raise ModelExplainabilityError("y must be a pandas Series or DataFrame.")

    if X.empty or len(X) != len(y):
        raise ModelExplainabilityError("Invalid or empty dataset.")

    if n_repeats < 1:
        raise ModelExplainabilityError("n_repeats must be at least 1.")

    try:
        result = permutation_importance(
            model,
            X,
            y,
            scoring=scoring,
            n_repeats=n_repeats,
            random_state=random_state,
        )

        importance = pd.DataFrame({
            "feature": X.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        })

        return importance.sort_values(
            by="importance_mean",
            ascending=False,
        ).reset_index(drop=True)

    except Exception as error:
        raise ModelExplainabilityError(
            f"Could not explain model: {error}"
        ) from error
