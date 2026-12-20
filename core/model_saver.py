
"""model_saver.py - Save, load and use trained ML models."""

from pathlib import Path

import joblib
import pandas as pd


class ModelSaveError(Exception):
    """Raised when saving, loading or prediction fails."""


def save_model(model, file_path):
    """Save a trained model to a file."""
    if not callable(getattr(model, "predict", None)):
        raise ModelSaveError("Invalid model: predict method not found.")

    try:
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, path)
        return str(path)

    except Exception as error:
        raise ModelSaveError(f"Could not save model: {error}") from error


def load_model(file_path):
    """Load a previously saved model."""
    try:
        path = Path(file_path)

        if not path.is_file():
            raise ModelSaveError("Model file does not exist.")

        model = joblib.load(path)

        if not callable(getattr(model, "predict", None)):
            raise ModelSaveError("Invalid saved model.")

        return model

    except ModelSaveError:
        raise
    except Exception as error:
        raise ModelSaveError(f"Could not load model: {error}") from error


def predict_batch(model, data):
    """Generate predictions for multiple rows."""
    if not callable(getattr(model, "predict", None)):
        raise ModelSaveError("Invalid model.")

    if not isinstance(data, pd.DataFrame):
        raise ModelSaveError("Input must be a pandas DataFrame.")

    if data.empty:
        raise ModelSaveError("Input dataset is empty.")

    try:
        return model.predict(data)

    except Exception as error:
        raise ModelSaveError(f"Prediction failed: {error}") from error


def predict_single(model, input_data):
    """Generate prediction for one input row."""
    if not isinstance(input_data, dict):
        raise ModelSaveError("Input must be a dictionary.")

    data = pd.DataFrame([input_data])
    predictions = predict_batch(model, data)

    return predictions[0].item() if hasattr(
        predictions[0], "item"
    ) else predictions[0]
