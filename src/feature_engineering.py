"""
Feature engineering module for the House Price Prediction project.

This module creates deterministic property features without
learning statistics from other observations.

The same transformations can be applied to development,
holdout, competition and future application datasets.
"""

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


# Define ordinal property quality mapping
QUALITY_MAPPING = {
    "Po": 1,
    "Fa": 2,
    "TA": 3,
    "Gd": 4,
    "Ex": 5
}


# Define ordinal quality columns
QUALITY_COLUMNS = [
    "ExterQual",
    "ExterCond",
    "BsmtQual",
    "BsmtCond",
    "HeatingQC",
    "KitchenQual",
    "FireplaceQu",
    "GarageQual",
    "GarageCond",
    "PoolQC"
]


# Categories representing structurally absent amenities
ABSENCE_VALUES = {
    "none",
    "no basement",
    "no garage",
    "no fireplace",
    "no pool",
    "not applicable",
    "na",
    "absent",
    "missing"
}


# Define required numerical source columns
REQUIRED_NUMERIC_COLUMNS = [
    "TotalBsmtSF",
    "1stFlrSF",
    "2ndFlrSF",
    "GrLivArea",
    "LotArea",
    "GarageArea",
    "GarageCars",
    "YrSold",
    "YearBuilt",
    "YearRemodAdd",
    "FullBath",
    "HalfBath",
    "BsmtFullBath",
    "BsmtHalfBath",
    "TotRmsAbvGrd",
    "BedroomAbvGr",
    "Fireplaces",
    "PoolArea",
    "WoodDeckSF",
    "OpenPorchSF",
    "EnclosedPorch",
    "3SsnPorch",
    "ScreenPorch",
    "OverallQual",
    "OverallCond"
]


def create_features(data):
    """
    Create deterministic engineered property features.

    Parameters
    ----------
    data : pandas.DataFrame
        Property dataset containing original predictors.

    Returns
    -------
    pandas.DataFrame
        Dataset containing original and engineered features.
    """

    # Preserve the original input dataset
    df = data.copy(deep=True)

    # Validate required source columns
    missing_columns = [
        column
        for column in REQUIRED_NUMERIC_COLUMNS + QUALITY_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns missing: {missing_columns}"
        )

    # Convert source numerical columns safely
    for column in REQUIRED_NUMERIC_COLUMNS:

        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

    # -------------------------------------------------
    # 1. Property size features
    # -------------------------------------------------

    df["TotalSF"] = (
        df["TotalBsmtSF"]
        + df["1stFlrSF"]
        + df["2ndFlrSF"]
    )

    df["TotalAboveGroundSF"] = (
        df["1stFlrSF"]
        + df["2ndFlrSF"]
    )

    df["TotalPorchSF"] = (
        df["OpenPorchSF"]
        + df["EnclosedPorch"]
        + df["3SsnPorch"]
        + df["ScreenPorch"]
    )

    df["TotalOutdoorSF"] = (
        df["TotalPorchSF"]
        + df["WoodDeckSF"]
    )

    df["TotalPropertySF"] = (
        df["TotalSF"]
        + df["GarageArea"]
    )

    # -------------------------------------------------
    # 2. Property age features
    # -------------------------------------------------

    df["HouseAge"] = (
        df["YrSold"]
        - df["YearBuilt"]
    ).clip(lower=0)

    df["YearsSinceRemodel"] = (
        df["YrSold"]
        - df["YearRemodAdd"]
    ).clip(lower=0)

    df["IsRemodeled"] = (
        df["YearRemodAdd"]
        > df["YearBuilt"]
    ).astype(int)

    df["IsNewHouse"] = (
        df["HouseAge"] == 0
    ).astype(int)

    df["RemodelAge"] = (
        df["YearRemodAdd"]
        - df["YearBuilt"]
    ).clip(lower=0)

    # -------------------------------------------------
    # 3. Bathroom and room features
    # -------------------------------------------------

    df["TotalBathrooms"] = (
        df["FullBath"]
        + 0.5 * df["HalfBath"]
        + df["BsmtFullBath"]
        + 0.5 * df["BsmtHalfBath"]
    )

    df["TotalFullBathrooms"] = (
        df["FullBath"]
        + df["BsmtFullBath"]
    )

    df["TotalHalfBathrooms"] = (
        df["HalfBath"]
        + df["BsmtHalfBath"]
    )

    df["RoomsPerBedroom"] = (
        df["TotRmsAbvGrd"]
        / df["BedroomAbvGr"].replace(0, np.nan)
    ).fillna(0)

    df["LivingAreaPerRoom"] = (
        df["GrLivArea"]
        / df["TotRmsAbvGrd"].replace(0, np.nan)
    ).fillna(0)

    # -------------------------------------------------
    # 4. Amenity presence indicators
    # -------------------------------------------------

    df["HasGarage"] = (
        (df["GarageCars"] > 0)
        | (df["GarageArea"] > 0)
    ).astype(int)

    df["HasBasement"] = (
        df["TotalBsmtSF"] > 0
    ).astype(int)

    df["HasFireplace"] = (
        df["Fireplaces"] > 0
    ).astype(int)

    df["HasPool"] = (
        df["PoolArea"] > 0
    ).astype(int)

    df["HasSecondFloor"] = (
        df["2ndFlrSF"] > 0
    ).astype(int)

    df["HasWoodDeck"] = (
        df["WoodDeckSF"] > 0
    ).astype(int)

    df["HasPorch"] = (
        df["TotalPorchSF"] > 0
    ).astype(int)

    # -------------------------------------------------
    # 5. Ordinal quality features
    # -------------------------------------------------

    for column in QUALITY_COLUMNS:

        values = df[column].astype("string").str.strip()

        scores = values.map(QUALITY_MAPPING)

        # Structural absence receives a score of zero
        absence_mask = (
            values.str.lower().isin(ABSENCE_VALUES)
        )

        scores = scores.mask(absence_mask, 0)

        # Unknown categories remain missing for later imputation
        df[f"{column}Score"] = scores.astype(float)

    # -------------------------------------------------
    # 6. Interaction features
    # -------------------------------------------------

    df["QualityAreaInteraction"] = (
        df["OverallQual"]
        * df["GrLivArea"]
    )

    df["QualityTotalSFInteraction"] = (
        df["OverallQual"]
        * df["TotalSF"]
    )

    df["QualityConditionInteraction"] = (
        df["OverallQual"]
        * df["OverallCond"]
    )

    df["GarageQualityInteraction"] = (
        df["GarageArea"]
        * df["GarageQualScore"]
    )

    df["KitchenQualityAreaInteraction"] = (
        df["KitchenQualScore"]
        * df["GrLivArea"]
    )

    # -------------------------------------------------
    # 7. Ratio and density features
    # -------------------------------------------------

    df["LivingAreaLotRatio"] = (
        df["GrLivArea"]
        / df["LotArea"].replace(0, np.nan)
    ).fillna(0)

    df["GarageAreaPerCar"] = (
        df["GarageArea"]
        / df["GarageCars"].replace(0, np.nan)
    ).fillna(0)

    df["BasementAreaRatio"] = (
        df["TotalBsmtSF"]
        / df["TotalSF"].replace(0, np.nan)
    ).fillna(0)

    # Replace infinite values safely
    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return df


class HousingFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Scikit-learn-compatible deterministic feature transformer.
    """

    def fit(self, X, y=None):

        if not isinstance(X, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        self.feature_names_in_ = np.asarray(
            X.columns,
            dtype=object
        )

        self.n_features_in_ = len(X.columns)

        transformed = create_features(X)

        self.feature_names_out_ = np.asarray(
            transformed.columns,
            dtype=object
        )

        return self

    def transform(self, X):

        check_is_fitted(self, "feature_names_out_")

        X = X.loc[:, self.feature_names_in_]

        return create_features(X)

    def get_feature_names_out(self, input_features=None):

        check_is_fitted(self, "feature_names_out_")

        return self.feature_names_out_.copy()