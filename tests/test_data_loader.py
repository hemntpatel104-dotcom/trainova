from io import BytesIO
import pandas as pd
import pytest
from core.data_loader import (
    load_csv,
    get_dataset_overview,
    DatasetLoadError
)

def make_csv(content, filename="test.csv"):
    file = BytesIO(content)
    file.name = filename
    return file
def test_valid_csv():
    file = make_csv(b"name,age\nA,20\nB,25")
    df = load_csv(file)
    assert df.shape == (2, 2)

def test_invalid_extension():
    file = make_csv(b"name,age\nA,20", "test.txt")
    with pytest.raises(DatasetLoadError):
        load_csv(file)

def test_empty_file():
    file = make_csv(b"")
    with pytest.raises(DatasetLoadError):
        load_csv(file)

def test_dataset_overview():
    df = pd.DataFrame({
        "name": ["A", "B", "B"],
        "age": [20, None, None]
    })
    result = get_dataset_overview(df)

    assert result["rows"] == 3
    assert result["columns"] == 2
    assert result["duplicate_rows"] == 1
    assert result["missing_values"]["age"] == 2
