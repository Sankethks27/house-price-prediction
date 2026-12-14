"""
Automated tests for ensemble regression utilities.
"""

import unittest

import numpy as np

from sklearn.linear_model import Ridge

from sklearn.tree import DecisionTreeRegressor

from sklearn.ensemble import (

    VotingRegressor,

    StackingRegressor
)

from src.ensemble_models import (

    calculate_inverse_error_weights,

    prepare_estimators,

    build_voting_regressor,

    build_stacking_regressor
)


class TestEnsembleModels(unittest.TestCase):

    def setUp(self):

        self.pipelines = {

            "Ridge": Ridge(),

            "Decision Tree": DecisionTreeRegressor(

                max_depth=3,

                random_state=42
            )
        }

    def test_weight_normalization(self):

        weights = calculate_inverse_error_weights(

            [0.1, 0.2, 0.3]
        )

        self.assertAlmostEqual(

            weights.sum(),

            1.0
        )

    def test_better_model_receives_higher_weight(self):

        weights = calculate_inverse_error_weights(

            [0.1, 0.2]
        )

        self.assertGreater(

            weights[0],

            weights[1]
        )

    def test_equal_errors_equal_weights(self):

        weights = calculate_inverse_error_weights(

            [0.2, 0.2]
        )

        np.testing.assert_allclose(

            weights,

            [0.5, 0.5]
        )

    def test_invalid_error(self):

        with self.assertRaises(ValueError):

            calculate_inverse_error_weights(

                [0.0, 0.2]
            )

    def test_nonfinite_error(self):

        with self.assertRaises(ValueError):

            calculate_inverse_error_weights(

                [np.nan, 0.2]
            )

    def test_estimator_names_unique(self):

        estimators = prepare_estimators(

            self.pipelines
        )

        names = [

            name for name, _ in estimators
        ]

        self.assertEqual(

            len(names),

            len(set(names))
        )

    def test_voting_type(self):

        model = build_voting_regressor(

            self.pipelines
        )

        self.assertIsInstance(

            model,

            VotingRegressor
        )

    def test_weighted_voting(self):

        model = build_voting_regressor(

            self.pipelines,

            weights=[0.6, 0.4]
        )

        self.assertEqual(

            model.weights,

            [0.6, 0.4]
        )

    def test_stacking_type(self):

        model = build_stacking_regressor(

            self.pipelines
        )

        self.assertIsInstance(

            model,

            StackingRegressor
        )

    def test_ensemble_prediction(self):

        X = np.arange(30).reshape(-1, 1)

        y = np.arange(30) + 100

        for model in [

            build_voting_regressor(self.pipelines),

            build_stacking_regressor(self.pipelines)
        ]:

            model.fit(X, y)

            predictions = model.predict(X)

            self.assertEqual(

                len(predictions),

                len(y)
            )

            self.assertTrue(

                np.isfinite(predictions).all()
            )


if __name__ == "__main__":

    unittest.main()