"""
Reusable data cleaning utilities for the
House Price Prediction project.

The module separates deterministic cleaning
from learned missing value imputation.

All learned statistics must be calculated
using training data only.
"""

import pandas as pd
import numpy as np


# Columns where missing values explicitly
# represent the absence of an amenity.
ABSENCE_COLUMNS = [
    "Alley",
    "Fence",
    "MiscFeature"
]


# Basement categorical features
BASEMENT_CATEGORICAL = [
    "BsmtQual",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2"
]


# Basement numerical features
BASEMENT_NUMERICAL = [
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "BsmtFullBath",
    "BsmtHalfBath"
]


# Garage categorical features
GARAGE_CATEGORICAL = [
    "GarageType",
    "GarageFinish",
    "GarageQual",
    "GarageCond"
]


# Garage numerical features
GARAGE_NUMERICAL = [
    "GarageCars",
    "GarageArea",
    "GarageYrBlt"
]


def clean_structural_missing_values(dataframe):
    """
    Apply deterministic cleaning rules.

    This function does not learn statistical
    information from the dataset.
    """

    df = dataframe.copy()

    # Remove leading and trailing whitespace
    # from categorical features.
    categorical_columns = df.select_dtypes(
        exclude="number"
    ).columns

    for column in categorical_columns:
        df[column] = df[column].astype("string").str.strip()

        # Treat empty strings as missing values
        df[column] = df[column].replace("", pd.NA)

    # Fill documented absence categories
    for column in ABSENCE_COLUMNS:
        df[column] = df[column].fillna("Absent")

    # Pool absence
    no_pool = df["PoolArea"].eq(0)

    df.loc[
        no_pool & df["PoolQC"].isna(),
        "PoolQC"
    ] = "Absent"

    # Fireplace absence
    no_fireplace = df["Fireplaces"].eq(0)

    df.loc[
        no_fireplace & df["FireplaceQu"].isna(),
        "FireplaceQu"
    ] = "Absent"

    # Identify properties without a basement
    no_basement = (
        df["TotalBsmtSF"].eq(0)
        |
        (
            df["TotalBsmtSF"].isna()
            & df["BsmtQual"].isna()
            & df["BsmtCond"].isna()
            & df["BsmtFinType1"].isna()
        )
    )

    # Fill missing basement categories
    for column in BASEMENT_CATEGORICAL:

        df.loc[
            no_basement & df[column].isna(),
            column
        ] = "Absent"

    # Fill missing basement measurements
    for column in BASEMENT_NUMERICAL:

        df.loc[
            no_basement & df[column].isna(),
            column
        ] = 0

    # Identify properties without a garage
    no_garage = (
        df["GarageArea"].eq(0)
        |
        df["GarageCars"].eq(0)
        |
        (
            df["GarageType"].isna()
            & df["GarageArea"].isna()
            & df["GarageCars"].isna()
        )
    )

    # Fill missing garage categories
    for column in GARAGE_CATEGORICAL:

        df.loc[
            no_garage & df[column].isna(),
            column
        ] = "Absent"

    # Fill missing garage measurements
    for column in GARAGE_NUMERICAL:

        df.loc[
            no_garage & df[column].isna(),
            column
        ] = 0

    # Masonry veneer absence
    no_veneer = (
        df["MasVnrArea"].eq(0)
        |
        df["MasVnrType"].eq("None").fillna(False)
    )

    df.loc[
        no_veneer & df["MasVnrType"].isna(),
        "MasVnrType"
    ] = "Absent"

    df.loc[
        no_veneer & df["MasVnrArea"].isna(),
        "MasVnrArea"
    ] = 0

    # Standardize the explicit absence label
    df["MasVnrType"] = df["MasVnrType"].replace(
        "None", "Absent"
    )

    # Correct analytical data types.
    # These numerical codes represent categories.
    for column in ["MSSubClass", "MoSold"]:

        df[column] = (
            df[column]
            .astype("Int64")
            .astype("string")
        )

    return df


def fit_imputation_statistics(training_dataframe):
    """
    Calculate imputation statistics using
    training predictors only.
    """

    df = training_dataframe.copy()

    # Exclude identifiers and target
    df = df.drop(
        columns=["Id", "SalePrice"],
        errors="ignore"
    )

    numerical_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        exclude="number"
    ).columns.tolist()

    # Calculate numerical medians
    numerical_medians = {}

    for column in numerical_columns:

        median = df[column].median()

        numerical_medians[column] = (
            float(median)
            if pd.notna(median)
            else 0.0
        )

    # Calculate categorical modes
    categorical_modes = {}

    for column in categorical_columns:

        mode = df[column].mode(dropna=True)

        categorical_modes[column] = (
            str(mode.iloc[0])
            if not mode.empty
            else "Unknown"
        )

    # Calculate neighborhood-specific
    # LotFrontage medians.
    neighborhood_medians = (
        df.groupby("Neighborhood")["LotFrontage"]
        .median()
        .dropna()
        .to_dict()
    )

    statistics = {
        "numerical_medians": numerical_medians,
        "categorical_modes": categorical_modes,
        "neighborhood_lot_frontage": {
            str(key): float(value)
            for key, value in neighborhood_medians.items()
        }
    }

    return statistics


def apply_imputation(dataframe, statistics):
    """
    Apply previously fitted imputation statistics.

    This function does not calculate new medians
    or modes from validation or test data.
    """

    df = dataframe.copy()

    # Fill LotFrontage using neighborhood medians
    neighborhood_values = df["Neighborhood"].map(
        statistics["neighborhood_lot_frontage"]
    )

    df["LotFrontage"] = df["LotFrontage"].fillna(
        neighborhood_values
    )

    # Fill remaining numerical missing values
    for column, median in (
        statistics["numerical_medians"].items()
    ):

        if column in df.columns:

            df[column] = (
                df[column]
                .astype(float)
                .fillna(median)
            )

    # Fill remaining categorical missing values
    for column, mode in (
        statistics["categorical_modes"].items()
    ):

        if column in df.columns:

            df[column] = (
                df[column]
                .astype("string")
                .fillna(mode)
            )

    return df


def create_missing_value_report(dataframe):
    """
    Generate a feature-level missing value report.
    """

    report = pd.DataFrame({
        "Feature": dataframe.columns,
        "MissingCount": dataframe.isna().sum().values,
        "MissingPercentage": (
            dataframe.isna().mean().values * 100
        )
    })

    return report.sort_values(
        "MissingCount",
        ascending=False
    ).reset_index(drop=True)


def detect_iqr_outliers(dataframe, columns):
    """
    Identify potential outliers using the
    interquartile range method.

    Outliers are reported, not removed.
    """

    records = []

    for column in columns:

        values = dataframe[column].dropna()

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)

        iqr = q3 - q1

        # Skip features with zero IQR because
        # zero-heavy housing features can produce
        # misleading outlier classifications.
        if iqr == 0:
            continue

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = (
            (values < lower_bound)
            |
            (values > upper_bound)
        )

        records.append({
            "Feature": column,
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "LowerBound": lower_bound,
            "UpperBound": upper_bound,
            "OutlierCount": int(outliers.sum()),
            "OutlierPercentage": (
                float(outliers.mean() * 100)
            )
        })

    return pd.DataFrame(records)