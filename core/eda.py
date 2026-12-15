import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from core.data_profiler import profile_dataset


class EDAError(ValueError):
    """Raised when EDA generation fails."""


def generate_eda_report(
    df,
    max_numeric_features=8,
    max_categorical_features=8,
    max_categories=10,
    profile=None
):
    """
    Generate visual analysis and automatic insights for a dataset.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if df.empty or len(df.columns) == 0:
        raise EDAError("Dataset is empty.")

    limits = [
        max_numeric_features,
        max_categorical_features,
        max_categories
    ]

    if any(
        not isinstance(value, int)
        or isinstance(value, bool)
        or value <= 0
        for value in limits
    ):
        raise EDAError("Feature and category limits must be positive integers.")

    if profile is None:
        profile = profile_dataset(df)

    numerical_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = [
        col for col in df.columns
        if col not in numerical_columns
    ]

    figures = {}
    insights = []

    # Numerical feature visualizations
    for column in numerical_columns[:max_numeric_features]:

        values = (
            pd.to_numeric(df[column], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )

        if values.empty:
            continue

        # Distribution plot
        fig, ax = plt.subplots(figsize=(7, 4))

        sns.histplot(
            values,
            kde=len(values) > 1,
            ax=ax
        )

        ax.set_title(f"Distribution of {column}")
        ax.set_xlabel(column)
        ax.set_ylabel("Frequency")

        fig.tight_layout()
        figures[f"distribution_{column}"] = fig

        # Boxplot
        fig, ax = plt.subplots(figsize=(7, 3))

        sns.boxplot(
            x=values,
            ax=ax
        )

        ax.set_title(f"Outlier Analysis - {column}")
        ax.set_xlabel(column)

        fig.tight_layout()
        figures[f"boxplot_{column}"] = fig

        # Skewness insight
        if len(values) > 2:
            skewness = values.skew()

            if abs(skewness) > 1:
                direction = (
                    "right" if skewness > 0 else "left"
                )

                insights.append(
                    f"{column} has a strongly {direction}-skewed distribution."
                )

    # Categorical feature visualizations
    for column in categorical_columns[:max_categorical_features]:

        counts = (
            df[column]
            .value_counts(dropna=True)
            .head(max_categories)
        )

        if counts.empty:
            continue

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.bar(
            counts.index.astype(str),
            counts.values
        )

        ax.set_title(f"Category Distribution - {column}")
        ax.set_xlabel(column)
        ax.set_ylabel("Count")

        plt.setp(
            ax.get_xticklabels(),
            rotation=45,
            ha="right"
        )

        fig.tight_layout()
        figures[f"countplot_{column}"] = fig

        if df[column].nunique() > max_categories:
            insights.append(
                f"{column} contains many unique categories. "
                f"Only the top {max_categories} are displayed."
            )

    # Correlation heatmap
    if len(numerical_columns) >= 2:

        numeric_data = (
            df[numerical_columns]
            .replace([np.inf, -np.inf], np.nan)
        )

        correlation = numeric_data.corr()

        if correlation.notna().sum().sum() > 0:
            fig, ax = plt.subplots(
                figsize=(max(7, len(numerical_columns)), 5)
            )

            sns.heatmap(
                correlation,
                annot=len(numerical_columns) <= 10,
                cmap="coolwarm",
                fmt=".2f",
                center=0,
                ax=ax
            )

            ax.set_title("Feature Correlation Heatmap")

            fig.tight_layout()
            figures["correlation_heatmap"] = fig

            # Strong correlation insights
            for i in range(len(numerical_columns)):
                for j in range(i + 1, len(numerical_columns)):

                    value = correlation.iloc[i, j]

                    if pd.notna(value) and abs(value) >= 0.8:
                        first = numerical_columns[i]
                        second = numerical_columns[j]

                        insights.append(
                            f"{first} and {second} have a strong "
                            f"correlation ({value:.2f})."
                        )

    # Data quality insights from existing profiler
    quality = profile["data_quality"]

    if quality["total_missing_values"] > 0:
        insights.append(
            f"Dataset contains {quality['total_missing_values']} "
            "missing values. Consider an appropriate imputation strategy."
        )

    if quality["duplicate_rows"] > 0:
        insights.append(
            f"Dataset contains {quality['duplicate_rows']} duplicate rows."
        )

    # Outlier insights from existing profiler
    for column, details in profile["outlier_analysis"].items():

        if details["outlier_count"] > 0:
            insights.append(
                f"{column} contains {details['outlier_count']} "
                "potential outliers based on the IQR method."
            )

    if not insights:
        insights.append(
            "No major data quality or distribution issues "
            "were identified by the current analysis."
        )

    return {
        "figures": figures,
        "insights": insights,
        "profile": profile
    }
