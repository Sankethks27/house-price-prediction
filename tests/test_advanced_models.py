"""
Automated tests for advanced regression models.
"""

import unittest

import numpy as np

from scipy.sparse import csr_matrix

from sklearn.base import clone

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

from src.advanced_models import (

    get_advanced_models,

    build_advanced_pipeline,

    to_dense
)


class TestAdvancedModels(unittest.TestCase):

    def setUp(self):

        self.models = get_advanced_models()

    def test_model_count(self):

        self.assertEqual(len(self.models), 7)

    def test_random_forest(self):

        self.assertIsInstance(

            self.models["Random Forest Regressor"],

            RandomForestRegressor
        )

    def test_extra_trees(self):

        self.assertIsInstance(

            self.models["Extra Trees Regressor"],

            ExtraTreesRegressor
        )

    def test_gradient_boosting(self):

        self.assertIsInstance(

            self.models["Gradient Boosting Regressor"],

            GradientBoostingRegressor
        )

    def test_hist_gradient_boosting(self):

        self.assertIsInstance(

            self.models["HistGradientBoosting Regressor"],

            HistGradientBoostingRegressor
        )

    def test_xgboost(self):

        self.assertIsInstance(

            self.models["XGBoost Regressor"],

            XGBRegressor
        )

    def test_lightgbm(self):

        self.assertIsInstance(

            self.models["LightGBM Regressor"],

            LGBMRegressor
        )

    def test_catboost(self):

        self.assertIsInstance(

            self.models["CatBoost Regressor"],

            CatBoostRegressor
        )

    def test_sparse_conversion(self):

        matrix = csr_matrix([

            [1, 0],

            [0, 2]
        ])

        converted = to_dense(matrix)

        self.assertIsInstance(

            converted,

            np.ndarray
        )

        np.testing.assert_array_equal(

            converted,

            [[1, 0], [0, 2]]
        )

    def test_dense_conversion(self):

        matrix = np.array([

            [1, 2],

            [3, 4]
        ])

        np.testing.assert_array_equal(

            to_dense(matrix),

            matrix
        )

    def test_log_target_pipeline(self):

        pipeline = build_advanced_pipeline(

            self.models["Random Forest Regressor"]
        )

        self.assertIsInstance(

            pipeline,

            TransformedTargetRegressor
        )

    def test_all_pipelines_cloneable(self):

        for name, model in self.models.items():

            with self.subTest(model=name):

                pipeline = build_advanced_pipeline(model)

                cloned_pipeline = clone(pipeline)

                self.assertIsNot(

                    pipeline,

                    cloned_pipeline
                )


if __name__ == "__main__":

    unittest.main()