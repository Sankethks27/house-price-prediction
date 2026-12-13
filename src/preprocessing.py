"""
Leakage-aware preprocessing utilities for housing regression.

All learned preprocessing must be fitted within the
training portion of each cross-validation fold.
"""

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.feature_engineering import HousingFeatureEngineer


class SkewnessTransformer(BaseEstimator, TransformerMixin):
    """
    Learn which non-negative numerical features are highly
    positively skewed and apply log1p transformations.
    """

    def __init__(self, threshold=1.0):
        self.threshold = threshold

    def fit(self, X, y=None):

        array = np.asarray(X, dtype=float)

        frame = pd.DataFrame(array)

        skewness = frame.skew().to_numpy()

        non_negative = np.all(
            array >= 0,
            axis=0
        )

        # Exclude binary and constant variables
        sufficient_unique_values = np.array([
            len(np.unique(array[:, index])) > 2
            for index in range(array.shape[1])
        ])

        self.log_mask_ = (
            (skewness > self.threshold)
            & non_negative
            & sufficient_unique_values
        )

        self.n_features_in_ = array.shape[1]

        return self

    def transform(self, X):

        check_is_fitted(self, "log_mask_")

        array = np.asarray(
            X,
            dtype=float
        ).copy()

        if array.shape[1] != self.n_features_in_:
            raise ValueError("Unexpected numerical feature count.")

        # Clip unexpected negative values in selected features
        array[:, self.log_mask_] = np.log1p(
            np.clip(
                array[:, self.log_mask_],
                a_min=0,
                a_max=None
            )
        )

        return array

    def get_feature_names_out(self, input_features=None):

        check_is_fitted(self, "log_mask_")

        if input_features is None:

            input_features = [
                f"x{index}"
                for index in range(self.n_features_in_)
            ]

        return np.asarray(
            input_features,
            dtype=object
        )


def select_numerical_features(X):
    """Select numerical predictors."""

    return X.select_dtypes(
        include=np.number
    ).columns.tolist()


def select_categorical_features(X):
    """Select categorical predictors."""

    return X.select_dtypes(
        exclude=np.number
    ).columns.tolist()


def build_preprocessor(
    scale_numeric=True,
    transform_skewness=True,
    min_frequency=0.01
):
    """
    Build an unfitted preprocessing pipeline.

    Numerical preprocessing:
        - Median imputation
        - Optional log transformation
        - Optional standardization

    Categorical preprocessing:
        - Missing-value imputation
        - Rare-category grouping
        - One-hot encoding
        - Unknown-category handling
    """

    numerical_steps = [

        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )
        )
    ]

    if transform_skewness:

        numerical_steps.append(

            (
                "skewness",
                SkewnessTransformer(
                    threshold=1.0
                )
            )
        )

    if scale_numeric:

        numerical_steps.append(

            (
                "scaler",
                StandardScaler()
            )
        )

    numerical_pipeline = Pipeline(
        steps=numerical_steps
    )

    categorical_pipeline = Pipeline(

        steps=[

            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="Missing"
                )
            ),

            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=min_frequency,
                    sparse_output=False
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(

        transformers=[

            (
                "numeric",
                numerical_pipeline,
                select_numerical_features
            ),

            (
                "categorical",
                categorical_pipeline,
                select_categorical_features
            )
        ],

        remainder="drop",

        verbose_feature_names_out=True
    )

    return preprocessor


def build_feature_pipeline(
    scale_numeric=True,
    transform_skewness=True,
    min_frequency=0.01
):
    """
    Build the complete unfitted feature pipeline.
    """

    return Pipeline(

        steps=[

            (
                "feature_engineering",
                HousingFeatureEngineer()
            ),

            (
                "preprocessor",
                build_preprocessor(
                    scale_numeric=scale_numeric,
                    transform_skewness=transform_skewness,
                    min_frequency=min_frequency
                )
            )
        ]
    )