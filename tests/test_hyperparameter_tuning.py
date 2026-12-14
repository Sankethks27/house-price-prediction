"""
Automated tests for hyperparameter optimization.
"""

import unittest

import numpy as np

from sklearn.linear_model import Ridge

from sklearn.pipeline import Pipeline

from sklearn.preprocessing import StandardScaler

from sklearn.compose import TransformedTargetRegressor

from sklearn.model_selection import KFold

from sklearn.model_selection import (
    RandomizedSearchCV,
    GridSearchCV
)

from src.hyperparameter_tuning import (

    rmsle_loss,

    get_search_spaces,

    resolve_search_space,

    create_randomized_search,

    create_grid_search,

    build_refinement_grid
)


class TestHyperparameterTuning(unittest.TestCase):

    def setUp(self):

        self.pipeline = Pipeline([

            ("scaler", StandardScaler()),

            ("regressor", Ridge())
        ])

        self.cv = KFold(

            n_splits=3,

            shuffle=True,

            random_state=42
        )

    def test_perfect_prediction_rmsle(self):

        values = np.array([100, 200, 300])

        self.assertAlmostEqual(

            rmsle_loss(values, values),

            0.0
        )

    def test_positive_prediction_error(self):

        self.assertGreater(

            rmsle_loss(

                [100, 200],

                [120, 180]
            ),

            0
        )

    def test_search_spaces_available(self):

        self.assertIn(

            "Ridge",

            get_search_spaces()
        )

    def test_standard_pipeline_parameters(self):

        space = resolve_search_space(

            self.pipeline
        )

        self.assertIn(

            "regressor__alpha",

            space
        )

    def test_nested_pipeline_parameters(self):

        wrapped = TransformedTargetRegressor(

            regressor=self.pipeline,

            func=np.log1p,

            inverse_func=np.expm1
        )

        space = resolve_search_space(wrapped)

        self.assertIn(

            "regressor__regressor__alpha",

            space
        )

    def test_randomized_search_type(self):

        search = create_randomized_search(

            self.pipeline,

            self.cv,

            n_iter=3
        )

        self.assertIsInstance(

            search,

            RandomizedSearchCV
        )

    def test_randomized_search_budget(self):

        search = create_randomized_search(

            self.pipeline,

            self.cv,

            n_iter=100
        )

        self.assertEqual(

            search.n_iter,

            7
        )

    def test_refinement_grid(self):

        grid = build_refinement_grid(

            self.pipeline,

            {"regressor__alpha": 5}
        )

        self.assertIn(

            5,

            grid["regressor__alpha"]
        )

    def test_grid_search_type(self):

        search = create_grid_search(

            self.pipeline,

            {"regressor__alpha": 5},

            self.cv
        )

        self.assertIsInstance(

            search,

            GridSearchCV
        )

    def test_randomized_search_execution(self):

        X = np.arange(20).reshape(-1, 1)

        y = np.arange(20) + 100

        search = create_randomized_search(

            self.pipeline,

            self.cv,

            n_iter=2
        )

        search.fit(X, y)

        self.assertTrue(

            hasattr(search, "best_estimator_")
        )


if __name__ == "__main__":

    unittest.main()