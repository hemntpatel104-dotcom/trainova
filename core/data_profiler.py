
import pandas as pd


class DataProfilingError(ValueError):
    """Raised when dataset profiling fails."""


def profile_dataset(df):
    """
    Generate a comprehensive dataset profiling report.

    Includes:
    - Dataset overview
    - Data quality metrics
    - Numerical feature analysis
    - Categorical feature analysis
    - Outlier detection using IQR
    - Numerical correlation analysis
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if df.empty or len(df.columns) == 0:
        raise DataProfilingError("Dataset is empty.")

    total_rows, total_columns = df.shape

    # Separate numerical and categorical columns
    numerical_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = [
        col for col in df.columns
        if col not in numerical_columns
        and not pd.api.types.is_bool_dtype(df[col])
    ]

    boolean_columns = df.select_dtypes(
        include="bool"
    ).columns.tolist()

    # Missing value analysis
    missing_counts = df.isnull().sum()

    missing_percentages = (
        missing_counts / total_rows * 100
    ).round(2)

    total_missing = int(missing_counts.sum())

    # Duplicate analysis
    duplicate_rows = int(df.duplicated().sum())

    # Column-wise profiling
    column_profiles = {}

    for column in df.columns:
        series = df[column]

        column_profiles[column] = {
            "data_type": str(series.dtype),
            "feature_type": (
                "numerical" if column in numerical_columns
                else "boolean" if column in boolean_columns
                else "categorical"
            ),
            "missing_count": int(series.isnull().sum()),
            "missing_percentage": float(
                missing_percentages[column]
            ),
            "unique_values": int(series.nunique()),
            "unique_percentage": round(
                series.nunique() / total_rows * 100, 2
            )
        }

    # Numerical analysis
    numerical_statistics = {}

    if numerical_columns:
        numerical_statistics = (
            df[numerical_columns]
            .describe()
            .round(3)
            .to_dict()
        )

    # Categorical analysis
    categorical_statistics = {}

    for column in categorical_columns + boolean_columns:
        value_counts = (
            df[column]
            .value_counts(dropna=True)
            .head(5)
        )

        categorical_statistics[column] = {
            "top_values": value_counts.to_dict(),
            "unique_values": int(df[column].nunique())
        }

    # Outlier detection using IQR
    outlier_analysis = {}

    for column in numerical_columns:
        series = df[column].dropna()

        if series.empty:
            outlier_analysis[column] = {
                "outlier_count": 0,
                "outlier_percentage": 0.0
            }
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        if iqr == 0:
            outlier_count = 0
        else:
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr

            outlier_count = int(
                ((series < lower_bound) |
                 (series > upper_bound)).sum()
            )

        outlier_analysis[column] = {
            "outlier_count": outlier_count,
            "outlier_percentage": round(
                outlier_count / len(series) * 100, 2
            )
        }

    # Correlation analysis
    correlation_matrix = {}

    if len(numerical_columns) >= 2:
        correlation_matrix = (
            df[numerical_columns]
            .corr()
            .round(3)
            .to_dict()
        )

    # Dataset quality metrics
    total_cells = total_rows * total_columns

    completeness = round(
        (total_cells - total_missing) / total_cells * 100,
        2
    )

    return {
        "dataset_overview": {
            "total_rows": total_rows,
            "total_columns": total_columns,
            "numerical_features": len(numerical_columns),
            "categorical_features": len(categorical_columns),
            "boolean_features": len(boolean_columns),
            "memory_usage_mb": round(
                df.memory_usage(deep=True).sum() / (1024 ** 2),
                3
            )
        },

        "data_quality": {
            "total_missing_values": total_missing,
            "missing_percentage": round(
                total_missing / total_cells * 100, 2
            ),
            "completeness_percentage": completeness,
            "duplicate_rows": duplicate_rows,
            "duplicate_percentage": round(
                duplicate_rows / total_rows * 100, 2
            )
        },

        "column_profiles": column_profiles,

        "numerical_statistics": numerical_statistics,

        "categorical_statistics": categorical_statistics,

        "outlier_analysis": outlier_analysis,

        "correlation_matrix": correlation_matrix
    }
