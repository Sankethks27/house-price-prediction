"""
Advanced regression models for House Price Prediction.

Provides tree-based ensemble algorithms and reusable
leakage-safe regression pipelines.
"""

import numpy as np

from scipy import sparse

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.compose import TransformedTargetRegressor

from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor
)

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

from src.preprocessing import build_feature_pipeline


RANDOM_STATE = 42


def to_dense(matrix):
    """
    Convert sparse preprocessing output into a dense array.

    Some advanced regression algorithms require
    dense numerical input.
    """

    if sparse.issparse(matrix):

        return matrix.toarray()

    return np.asarray(matrix)


def get_advanced_models():
    """
    Return seven unfitted advanced regression models.

    Hyperparameters are initial configurations.
    Formal optimization will occur on Day 7.
    """

    return {

        "Random Forest Regressor": RandomForestRegressor(

            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            max_features=0.7,
            random_state=RANDOM_STATE,
            n_jobs=2
        ),

        "Extra Trees Regressor": ExtraTreesRegressor(

            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            max_features=0.8,
            random_state=RANDOM_STATE,
            n_jobs=2
        ),

        "Gradient Boosting Regressor": GradientBoostingRegressor(

            n_estimators=300,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=3,
            subsample=0.8,
            random_state=RANDOM_STATE
        ),

        "HistGradientBoosting Regressor": HistGradientBoostingRegressor(

            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=10,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=RANDOM_STATE
        ),

        "XGBoost Regressor": XGBRegressor(

            n_estimators=500,
            learning_rate=0.03,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.01,
            reg_lambda=1.0,
            objective="reg:squarederror",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=2,
            verbosity=0
        ),

        "LightGBM Regressor": LGBMRegressor(

            n_estimators=500,
            learning_rate=0.03,
            num_leaves=31,
            max_depth=-1,
            min_child_samples=15,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.01,
            reg_lambda=1.0,
            random_state=RANDOM_STATE,
            n_jobs=2,
            verbosity=-1
        ),

        "CatBoost Regressor": CatBoostRegressor(

            iterations=500,
            learning_rate=0.03,
            depth=6,
            l2_leaf_reg=3,
            loss_function="RMSE",
            random_seed=RANDOM_STATE,
            thread_count=2,
            verbose=False,
            allow_writing_files=False
        )
    }


def build_advanced_pipeline(
    estimator,
    use_log_target=True
):
    """
    Combine feature engineering, preprocessing
    and advanced regression.

    All learned preprocessing is fitted inside
    each cross-validation training fold.
    """

    preprocessing = build_feature_pipeline(

        scale_numeric=False,

        transform_skewness=False,

        min_frequency=0.01
    )

    pipeline = Pipeline(

        steps=[

            ("features", preprocessing),

            (
                "dense",
                FunctionTransformer(
                    to_dense,
                    accept_sparse=True
                )
            ),

            ("regressor", clone(estimator))
        ]
    )

    if use_log_target:

        return TransformedTargetRegressor(

            regressor=pipeline,

            func=np.log1p,

            inverse_func=np.expm1
        )

    return pipeline