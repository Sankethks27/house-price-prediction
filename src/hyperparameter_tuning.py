"""
Hyperparameter optimization utilities for
the House Price Prediction project.
"""

import numpy as np

from sklearn.base import clone

from sklearn.metrics import make_scorer

from sklearn.model_selection import (
    RandomizedSearchCV,
    GridSearchCV,
    ParameterGrid
)

from src.evaluation import (
    calculate_regression_metrics,
    sanitize_predictions
)


RANDOM_STATE = 42


def rmsle_loss(y_true, y_pred):
    """
    Calculate RMSLE using the existing
    project evaluation framework.
    """

    predictions = sanitize_predictions(y_pred)

    metrics = calculate_regression_metrics(
        y_true,
        predictions
    )

    return metrics["RMSLE"]


# Scikit-learn maximizes scores.
# Negative RMSLE allows lower errors to rank higher.
RMSLE_SCORER = make_scorer(
    rmsle_loss,
    greater_is_better=False
)


def get_search_spaces():
    """
    Return model-specific hyperparameter search spaces.
    """

    return {

        "Ridge": {
            "alpha": [0.1, 1, 5, 10, 20, 50, 100]
        },

        "Lasso": {
            "alpha": [
                0.0001, 0.0003, 0.0005,
                0.001, 0.003, 0.01
            ],
            "max_iter": [10000, 20000]
        },

        "ElasticNet": {
            "alpha": [
                0.0001, 0.0005, 0.001, 0.005
            ],
            "l1_ratio": [
                0.1, 0.3, 0.5, 0.7, 0.9
            ],
            "max_iter": [10000, 20000]
        },

        "LinearRegression": {
            "fit_intercept": [True, False]
        },

        "KNeighborsRegressor": {
            "n_neighbors": [3, 5, 7, 9, 11, 15],
            "weights": ["uniform", "distance"],
            "p": [1, 2]
        },

        "DecisionTreeRegressor": {
            "max_depth": [3, 5, 7, 10, None],
            "min_samples_leaf": [1, 2, 4, 8],
            "min_samples_split": [2, 5, 10]
        },

        "RandomForestRegressor": {
            "n_estimators": [200, 300, 500],
            "max_depth": [None, 10, 20, 30],
            "min_samples_leaf": [1, 2, 4],
            "min_samples_split": [2, 5, 10],
            "max_features": [0.5, 0.7, 1.0]
        },

        "ExtraTreesRegressor": {
            "n_estimators": [200, 300, 500],
            "max_depth": [None, 10, 20, 30],
            "min_samples_leaf": [1, 2, 4],
            "max_features": [0.5, 0.7, 1.0]
        },

        "GradientBoostingRegressor": {
            "n_estimators": [200, 300, 500],
            "learning_rate": [0.01, 0.03, 0.05, 0.1],
            "max_depth": [2, 3, 4],
            "min_samples_leaf": [2, 3, 5],
            "subsample": [0.7, 0.8, 1.0]
        },

        "HistGradientBoostingRegressor": {
            "max_iter": [200, 300, 500],
            "learning_rate": [0.01, 0.03, 0.05, 0.1],
            "max_leaf_nodes": [15, 31, 63],
            "min_samples_leaf": [5, 10, 20],
            "l2_regularization": [0.0, 0.1, 1.0, 5.0]
        },

        "XGBRegressor": {
            "n_estimators": [300, 500, 700],
            "learning_rate": [0.01, 0.03, 0.05],
            "max_depth": [3, 4, 5, 6],
            "subsample": [0.7, 0.8, 1.0],
            "colsample_bytree": [0.6, 0.8, 1.0],
            "reg_alpha": [0.0, 0.01, 0.1, 1.0],
            "reg_lambda": [0.5, 1.0, 5.0, 10.0]
        },

        "LGBMRegressor": {
            "n_estimators": [300, 500, 700],
            "learning_rate": [0.01, 0.03, 0.05],
            "num_leaves": [15, 31, 63],
            "max_depth": [-1, 5, 8],
            "min_child_samples": [5, 10, 20],
            "subsample": [0.7, 0.8, 1.0],
            "colsample_bytree": [0.6, 0.8, 1.0],
            "reg_alpha": [0.0, 0.1, 1.0],
            "reg_lambda": [0.5, 1.0, 5.0]
        },

        "CatBoostRegressor": {
            "iterations": [300, 500, 700],
            "learning_rate": [0.01, 0.03, 0.05],
            "depth": [4, 5, 6, 8],
            "l2_leaf_reg": [1, 3, 5, 10]
        }
    }


def resolve_search_space(pipeline):
    """
    Identify the estimator inside a saved pipeline
    and construct its nested parameter names.

    Supports both standard pipelines and
    TransformedTargetRegressor wrappers.
    """

    parameters = pipeline.get_params(deep=True)

    search_spaces = get_search_spaces()

    candidates = []

    for path, estimator in parameters.items():

        class_name = type(estimator).__name__

        if class_name in search_spaces:

            candidates.append(
                (path, class_name)
            )

    # Support standalone estimators as well.
    if type(pipeline).__name__ in search_spaces:

        candidates.append(
            ("", type(pipeline).__name__)
        )

    if not candidates:

        raise ValueError(
            "No supported regression estimator found."
        )

    # Prefer the deepest matching estimator.
    path, class_name = max(
        candidates,
        key=lambda item: len(item[0])
    )

    prefix = f"{path}__" if path else ""

    search_space = {

        f"{prefix}{name}": values

        for name, values in search_spaces[class_name].items()

        if f"{prefix}{name}" in parameters
    }

    if not search_space:

        raise ValueError(
            f"No valid parameters found for {class_name}."
        )

    return search_space


def create_randomized_search(
    pipeline,
    cv,
    n_iter=10
):
    """
    Construct a reproducible randomized search.
    """

    search_space = resolve_search_space(pipeline)

    combinations = len(
        ParameterGrid(search_space)
    )

    actual_iterations = min(
        n_iter,
        combinations
    )

    return RandomizedSearchCV(

        estimator=clone(pipeline),

        param_distributions=search_space,

        n_iter=actual_iterations,

        scoring=RMSLE_SCORER,

        cv=cv,

        random_state=RANDOM_STATE,

        n_jobs=1,

        refit=True,

        return_train_score=True,

        error_score="raise",

        verbose=1
    )


def build_refinement_grid(
    pipeline,
    best_params,
    max_parameters=3
):
    """
    Create a small grid around the best
    randomized-search configuration.
    """

    search_space = resolve_search_space(pipeline)

    refinement_grid = {}

    for name, best_value in best_params.items():

        if name not in search_space:
            continue

        values = search_space[name]

        if len(values) < 2:
            continue

        position = values.index(best_value)

        start = max(0, position - 1)

        end = min(
            len(values),
            position + 2
        )

        nearby_values = values[start:end]

        refinement_grid[name] = nearby_values

        if len(refinement_grid) >= max_parameters:
            break

    return refinement_grid


def create_grid_search(
    pipeline,
    best_params,
    cv
):
    """
    Construct focused grid-search refinement.
    """

    configured_pipeline = clone(
        pipeline
    ).set_params(**best_params)

    refinement_grid = build_refinement_grid(

        pipeline,

        best_params
    )

    return GridSearchCV(

        estimator=configured_pipeline,

        param_grid=refinement_grid,

        scoring=RMSLE_SCORER,

        cv=cv,

        n_jobs=1,

        refit=True,

        return_train_score=True,

        error_score="raise",

        verbose=1
    )