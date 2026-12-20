
import pandas as pd
import pytest

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core.model_saver import (
    save_model,
    load_model,
    predict_single,
    predict_batch,
    ModelSaveError,
)


@pytest.fixture
def trained_model():
    X = pd.DataFrame({
        "age": [20, 25, 30, 35, 40, 45],
        "salary": [20000, 25000, 30000, 35000, 40000, 45000],
    })
    y = [0, 0, 0, 1, 1, 1]

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression()),
    ])

    model.fit(X, y)
    return model


def test_save_model(trained_model, tmp_path):
    path = tmp_path / "model.pkl"

    result = save_model(trained_model, path)

    assert path.exists()
    assert result == str(path)


def test_load_model(trained_model, tmp_path):
    path = tmp_path / "model.pkl"
    save_model(trained_model, path)

    loaded_model = load_model(path)
    data = pd.DataFrame({"age": [30], "salary": [30000]})
    assert loaded_model.predict(data).shape == (1,)



def test_save_creates_directory(trained_model, tmp_path):
    path = tmp_path / "models" / "model.pkl"

    save_model(trained_model, path)

    assert path.exists()


def test_load_missing_file(tmp_path):
    with pytest.raises(ModelSaveError):
        load_model(tmp_path / "missing.pkl")


def test_invalid_model_save(tmp_path):
    with pytest.raises(ModelSaveError):
        save_model(object(), tmp_path / "model.pkl")


def test_batch_prediction(trained_model):
    data = pd.DataFrame({
        "age": [25, 40],
        "salary": [25000, 40000],
    })

    predictions = predict_batch(trained_model, data)

    assert len(predictions) == 2


def test_single_prediction(trained_model):
    result = predict_single(
        trained_model,
        {"age": 25, "salary": 25000}
    )

    assert result in [0, 1]


def test_empty_batch_prediction(trained_model):
    with pytest.raises(ModelSaveError):
        predict_batch(trained_model, pd.DataFrame())
