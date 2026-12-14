"""
Ensemble learning utilities for
House Price Prediction.
"""

import numpy as np

from sklearn.base import clone

from sklearn.ensemble import (
    VotingRegressor,
    StackingRegressor
)

from sklearn.linear_model import Ridge

from sklearn.model_selection import KFold

from sklearn.pipeline import make_pipeline

from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42


def calculate_inverse_error_weights(errors):
    """
    Convert positive validation errors into
    normalized inverse-error weights.
    """

    errors = np.asarray(
        errors,
        dtype=float
    )

    if errors.ndim != 1 or errors.size == 0:

        raise ValueError(
            "Errors must be a nonempty one-dimensional array."
        )

    if not np.isfinite(errors).all():

        raise ValueError(
            "Errors must be finite."
        )

    if (errors <= 0).any():

        raise ValueError(
            "Errors must be positive."
        )

    inverse_errors = 1.0 / errors

    return inverse_errors / inverse_errors.sum()


def prepare_estimators(pipelines):
    """
    Generate unique estimator names and
    independent unfitted pipeline copies.
    """

    return [

        (
            f"model_{index}",
            clone(pipeline)
        )

        for index, pipeline in enumerate(
            pipelines.values(),
            start=1
        )
    ]


def build_voting_regressor(
    pipelines,
    weights=None
):
    """
    Construct an equal-weight or
    weighted voting ensemble.
    """

    estimators = prepare_estimators(pipelines)

    return VotingRegressor(

        estimators=estimators,

        weights=weights,

        n_jobs=1
    )


def build_stacking_regressor(pipelines):
    """
    Construct a stacking ensemble using
    out-of-fold base-model predictions.
    """

    estimators = prepare_estimators(pipelines)

    internal_cv = KFold(

        n_splits=5,

        shuffle=True,

        random_state=RANDOM_STATE
    )

    # Scale meta-model inputs before regularized regression.
    meta_model = make_pipeline(

        StandardScaler(),

        Ridge(alpha=1.0)
    )

    return StackingRegressor(

        estimators=estimators,

        final_estimator=meta_model,

        cv=internal_cv,

        passthrough=False,

        n_jobs=1
    )