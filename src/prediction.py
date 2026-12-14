"""
Reusable prediction utilities for
House Price Prediction.
"""

import numpy as np
import pandas as pd


def validate_input_schema(data, required_features):
    """
    Verify required prediction features.
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            "Prediction input must be a DataFrame."
        )

    if data.columns.duplicated().any():
        raise ValueError(
            "Duplicate input columns detected."
        )

    missing = [
        feature
        for feature in required_features
        if feature not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required features: {missing}"
        )

    return data[required_features].copy()


def prepare_prediction_input(
    data,
    required_features,
    numerical_features,
    categorical_features
):
    """
    Restore the original model input schema.
    """

    prepared = validate_input_schema(
        data,
        required_features
    )

    for column in numerical_features:

        prepared[column] = pd.to_numeric(
            prepared[column],
            errors="raise"
        )

    for column in categorical_features:

        prepared[column] = (
            prepared[column]
            .astype(object)
            .where(
                prepared[column].notna(),
                np.nan
            )
        )

    return prepared


def predict_house_prices(
    model,
    data,
    required_features
):
    """
    Generate finite, strictly positive house prices.
    """

    prepared = validate_input_schema(
        data,
        required_features
    )

    predictions = np.asarray(
        model.predict(prepared),
        dtype=float
    ).reshape(-1)

    if len(predictions) != len(prepared):
        raise ValueError(
            "Unexpected prediction count."
        )

    if not np.isfinite(predictions).all():
        raise ValueError(
            "Nonfinite predictions detected."
        )

    # House prices must be positive.
    return np.maximum(predictions, 1.0)


def create_submission(ids, predictions):
    """
    Create a Kaggle-compatible submission.
    """

    ids = np.asarray(ids)
    predictions = np.asarray(
        predictions,
        dtype=float
    )

    if len(ids) != len(predictions):
        raise ValueError(
            "Identifier and prediction counts differ."
        )

    if pd.isna(ids).any():
        raise ValueError(
            "Missing property identifiers."
        )

    if len(np.unique(ids)) != len(ids):
        raise ValueError(
            "Duplicate property identifiers."
        )

    if not np.isfinite(predictions).all():
        raise ValueError(
            "Nonfinite predictions detected."
        )

    if (predictions <= 0).any():
        raise ValueError(
            "Predictions must be positive."
        )

    return pd.DataFrame({
        "Id": ids,
        "SalePrice": predictions
    })