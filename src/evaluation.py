"""
Regression evaluation utilities for House Price Prediction.

Provides reusable regression metrics and prediction validation
for baseline and advanced machine learning models.
"""

import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_squared_log_error,
    r2_score
)


def sanitize_predictions(predictions):
    """
    Validate predictions and prevent negative house prices.
    """

    predictions = np.asarray(
        predictions,
        dtype=float
    ).reshape(-1)

    if not np.isfinite(predictions).all():

        raise ValueError(
            "Predictions contain missing or infinite values."
        )

    return np.maximum(
        predictions,
        0.0
    )


def calculate_regression_metrics(y_true, y_pred):
    """
    Calculate regression evaluation metrics.

    Negative predictions are clipped to zero consistently
    across all reported metrics.
    """

    y_true = np.asarray(
        y_true,
        dtype=float
    ).reshape(-1)

    y_pred = sanitize_predictions(y_pred)

    if len(y_true) != len(y_pred):

        raise ValueError(
            "Actual and predicted values have different lengths."
        )

    if not np.isfinite(y_true).all():

        raise ValueError(
            "Actual values contain invalid numbers."
        )

    if (y_true < 0).any():

        raise ValueError(
            "Actual house prices cannot be negative."
        )

    mse = mean_squared_error(
        y_true,
        y_pred
    )

    return {

        "MAE": float(
            mean_absolute_error(y_true, y_pred)
        ),

        "MSE": float(mse),

        "RMSE": float(
            np.sqrt(mse)
        ),

        "RMSLE": float(
            np.sqrt(
                mean_squared_log_error(
                    y_true,
                    y_pred
                )
            )
        ),

        "R2": float(
            r2_score(y_true, y_pred)
        )
    }