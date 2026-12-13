
from pathlib import Path
from io import BytesIO

import pandas as pd


class DatasetLoadError(ValueError):
    """Raised when a dataset cannot be loaded or validated."""


def load_csv(source, max_file_size_mb=100):
    """
    Load and validate a CSV file.

    source: File path or file-like object (e.g. Streamlit UploadedFile).
    """

    if max_file_size_mb <= 0:
        raise ValueError("Maximum file size must be positive.")

    # Get filename and file content
    if isinstance(source, (str, Path)):
        path = Path(source)
        filename = path.name

        try:
            content = path.read_bytes()
        except OSError as exc:
            raise DatasetLoadError(
                f"Unable to read file: {exc}"
            ) from exc

    else:
        filename = getattr(source, "name", None)

        if not filename:
            raise DatasetLoadError("Filename is missing.")

        try:
            content = source.getvalue()
        except AttributeError:
            try:
                source.seek(0)
                content = source.read()
                source.seek(0)
            except Exception as exc:
                raise DatasetLoadError(
                    "Unable to read uploaded file."
                ) from exc

    # Validate extension
    if Path(filename).suffix.lower() != ".csv":
        raise DatasetLoadError("Only CSV files are supported.")

    # Validate file size
    file_size_mb = len(content) / (1024 * 1024)

    if file_size_mb > max_file_size_mb:
        raise DatasetLoadError(
            f"File exceeds the {max_file_size_mb} MB limit."
        )

    if not content:
        raise DatasetLoadError("The uploaded file is empty.")

    # Read CSV with encoding fallback
    try:
        try:
            df = pd.read_csv(
                BytesIO(content),
                encoding="utf-8-sig"
            )
        except UnicodeDecodeError:
            df = pd.read_csv(
                BytesIO(content),
                encoding="latin-1"
            )

    except pd.errors.EmptyDataError as exc:
        raise DatasetLoadError("CSV contains no data.") from exc

    except pd.errors.ParserError as exc:
        raise DatasetLoadError(
            f"Invalid CSV structure: {exc}"
        ) from exc

    except (UnicodeError, ValueError) as exc:
        raise DatasetLoadError(
            f"Unable to decode CSV: {exc}"
        ) from exc

    # Validate dataset
    if df.empty:
        raise DatasetLoadError(
            "Dataset has no data rows."
        )

    if len(df.columns) == 0:
        raise DatasetLoadError(
            "Dataset contains no columns."
        )

    return df


def get_dataset_overview(df):
    """Generate basic dataset statistics."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    return {
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": df.columns.tolist(),
        "data_types": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_usage_mb": round(
            df.memory_usage(deep=True).sum() / (1024 ** 2),
            3
        )
    }
