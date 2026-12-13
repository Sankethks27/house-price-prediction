"""
Baseline regression model training utilities.

Every model receives its own unfitted preprocessing pipeline.
Preprocessing is fitted independently within each CV fold.
"""

import time

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline

from sklearn.compose import TransformedTargetRegressor

from sklearn.dummy import DummyRegressor

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet
)

from sklearn.tree import DecisionTreeRegressor

from src.preprocessing import (
    build_feature_pipeline,
    build_preprocessor
)

from src.evaluation import (
    calculate_regression_metrics,
    sanitize_predictions
)


RANDOM_STATE = 42


def get_baseline_models():
    """
    Return six unfitted baseline regression estimators.
    """

    return {

        "Dummy Regressor": DummyRegressor(
            strategy="mean"
        ),

        "Linear Regression": LinearRegression(),

        "Ridge Regression": Ridge(
            alpha=10.0
        ),

        "Lasso Regression": Lasso(
            alpha=0.001,
            max_iter=50000
        ),

        "ElasticNet Regression": ElasticNet(
            alpha=0.001,
            l1_ratio=0.5,
            max_iter=50000,
            random_state=RANDOM_STATE
        ),

        "Decision Tree Regressor": DecisionTreeRegressor(
            max_depth=8,
            min_samples_leaf=5,
            random_state=RANDOM_STATE
        )
    }


def build_regression_pipeline(
    estimator,
    use_log_target=True,
    use_engineered_features=True
):
    """
    Combine preprocessing and regression into one estimator.
    """

    is_tree = isinstance(
        estimator,
        DecisionTreeRegressor
    )

    # The dummy model does not require feature preprocessing
    if isinstance(estimator, DummyRegressor):

        return clone(estimator)

    # Configure preprocessing
    if use_engineered_features:

        preprocessing = build_feature_pipeline(

            scale_numeric=not is_tree,

            transform_skewness=not is_tree,

            min_frequency=0.01
        )

    else:

        preprocessing = build_preprocessor(

            scale_numeric=not is_tree,

            transform_skewness=not is_tree,

            min_frequency=0.01
        )

    # Combine preprocessing and model
    pipeline = Pipeline(

        steps=[

            ("features", preprocessing),

            ("regressor", clone(estimator))
        ]
    )

    # Optionally train on logarithmic target values
    if use_log_target:

        return TransformedTargetRegressor(

            regressor=pipeline,

            func=np.log1p,

            inverse_func=np.expm1
        )

    return pipeline


def evaluate_cross_validation(
    model,
    X,
    y,
    cv,
    model_name
):
    """
    Perform fold-specific training and evaluation.

    Returns fold metrics and out-of-fold predictions.
    """

    fold_records = []

    oof_predictions = np.full(
        len(X),
        np.nan
    )

    prediction_counts = np.zeros(
        len(X),
        dtype=int
    )

    for fold, (train_idx, val_idx) in enumerate(

        cv.split(X, y),

        start=1
    ):

        # Extract training and validation observations
        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        # Create a fresh estimator for every fold
        fold_model = clone(model)

        start_time = time.perf_counter()

        fold_model.fit(
            X_train,
            y_train
        )

        fit_time = (
            time.perf_counter()
            - start_time
        )

        # Generate raw predictions
        train_raw = fold_model.predict(X_train)
        val_raw = fold_model.predict(X_val)

        # Apply consistent prediction validation
        train_predictions = sanitize_predictions(
            train_raw
        )

        val_predictions = sanitize_predictions(
            val_raw
        )

        # Calculate training and validation metrics
        train_metrics = calculate_regression_metrics(

            y_train,

            train_predictions
        )

        val_metrics = calculate_regression_metrics(

            y_val,

            val_predictions
        )

        # Store out-of-fold predictions
        oof_predictions[val_idx] = val_predictions

        prediction_counts[val_idx] += 1

        # Store fold-level results
        record = {

            "Model": model_name,

            "Fold": fold,

            "TrainingRows": len(train_idx),

            "ValidationRows": len(val_idx),

            "FitTimeSeconds": fit_time,

            "NegativeValidationPredictions": int(
                (np.asarray(val_raw) < 0).sum()
            )
        }

        for metric, value in train_metrics.items():

            record[f"Train_{metric}"] = value

        for metric, value in val_metrics.items():

            record[f"Validation_{metric}"] = value

        fold_records.append(record)

        print(

            f"{model_name} | Fold {fold} | "

            f"RMSE: {val_metrics['RMSE']:,.2f} | "

            f"RMSLE: {val_metrics['RMSLE']:.4f}"
        )

    # Validate complete OOF coverage
    assert np.isfinite(oof_predictions).all()

    assert (prediction_counts == 1).all()

    return (

        pd.DataFrame(fold_records),

        oof_predictions
    )