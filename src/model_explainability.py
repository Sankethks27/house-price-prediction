"""
Model explainability utilities for the
House Price Prediction project.
"""

import numpy as np
import pandas as pd

from sklearn.inspection import permutation_importance

from src.hyperparameter_tuning import RMSLE_SCORER


RANDOM_STATE = 42


def calculate_permutation_importance(
    model,
    X,
    y,
    n_repeats=5
):
    """
    Calculate model-agnostic permutation importance
    using negative RMSLE scoring.
    """

    result = permutation_importance(
        estimator=model,
        X=X,
        y=y,
        scoring=RMSLE_SCORER,
        n_repeats=n_repeats,
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    importance = pd.DataFrame({
        "Feature": X.columns,
        "ImportanceMean": result.importances_mean,
        "ImportanceStd": result.importances_std
    })

    importance = importance.sort_values(
        "ImportanceMean",
        ascending=False
    ).reset_index(drop=True)

    importance.insert(
        0,
        "Rank",
        np.arange(1, len(importance) + 1)
    )

    return importance


def calculate_residuals(y_true, y_pred):
    """
    Calculate signed prediction residuals.

    Positive residuals indicate underprediction.
    Negative residuals indicate overprediction.
    """

    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)

    if actual.shape != predicted.shape:
        raise ValueError(
            "Actual and predicted shapes must match."
        )

    return actual - predicted


def calculate_absolute_percentage_errors(
    y_true,
    y_pred
):
    """
    Calculate absolute percentage errors.
    """

    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)

    if actual.shape != predicted.shape:
        raise ValueError(
            "Actual and predicted shapes must match."
        )

    if (actual <= 0).any():
        raise ValueError(
            "Actual prices must be positive."
        )

    return (
        np.abs(actual - predicted)
        / actual
        * 100
    )


def assign_price_segments(prices, boundaries):
    """
    Assign properties to price segments using
    development-derived price boundaries.
    """

    lower, upper = boundaries

    return pd.cut(
        prices,
        bins=[
            -np.inf,
            lower,
            upper,
            np.inf
        ],
        labels=[
            "Affordable",
            "Mid-range",
            "Premium"
        ],
        include_lowest=True
    )


def explain_reference_replacement(
    model,
    property_data,
    reference_data,
    features
):
    """
    Explain local prediction sensitivity by replacing
    one property feature with a reference value.

    This is not a SHAP explanation and the resulting
    effects are not additive.
    """

    if len(property_data) != 1:
        raise ValueError(
            "Exactly one property is required."
        )

    original_prediction = float(
        model.predict(property_data)[0]
    )

    records = []

    for feature in features:

        modified = property_data.copy()

        reference_value = reference_data[feature]

        modified.loc[
            modified.index[0],
            feature
        ] = reference_value

        modified_prediction = float(
            model.predict(modified)[0]
        )

        records.append({
            "Feature": feature,
            "OriginalValue": property_data.iloc[0][feature],
            "ReferenceValue": reference_value,
            "OriginalPrediction": original_prediction,
            "ModifiedPrediction": modified_prediction,
            "PredictionEffect": (
                original_prediction
                - modified_prediction
            )
        })

    result = pd.DataFrame(records)

    result["AbsoluteEffect"] = (
        result["PredictionEffect"].abs()
    )

    return result.sort_values(
        "AbsoluteEffect",
        ascending=False
    ).reset_index(drop=True)