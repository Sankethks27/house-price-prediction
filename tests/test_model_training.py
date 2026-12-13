"""
Automated tests for regression training
and evaluation utilities.
"""

import unittest

import numpy as np
import pandas as pd

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.compose import TransformedTargetRegressor

from src.evaluation import (

    calculate_regression_metrics,

    sanitize_predictions
)

from src.model_training import (

    get_baseline_models,

    build_regression_pipeline,

    evaluate_cross_validation
)


class TestModelTraining(unittest.TestCase):

    def test_perfect_predictions(self):

        actual = [100, 200, 300]

        metrics = calculate_regression_metrics(

            actual,

            actual
        )

        self.assertEqual(metrics["MAE"], 0)

        self.assertEqual(metrics["RMSE"], 0)

        self.assertEqual(metrics["RMSLE"], 0)

        self.assertEqual(metrics["R2"], 1)

    def test_negative_prediction_handling(self):

        predictions = sanitize_predictions(

            [-100, 200, 300]
        )

        self.assertEqual(predictions[0], 0)

    def test_invalid_predictions(self):

        with self.assertRaises(ValueError):

            sanitize_predictions(

                [100, np.nan]
            )

    def test_infinite_predictions(self):

        with self.assertRaises(ValueError):

            sanitize_predictions(

                [100, np.inf]
            )

    def test_metric_calculation(self):

        metrics = calculate_regression_metrics(

            [100, 200],

            [110, 190]
        )

        self.assertAlmostEqual(

            metrics["MAE"],

            10
        )

        self.assertAlmostEqual(

            metrics["RMSE"],

            10
        )

    def test_model_count(self):

        models = get_baseline_models()

        self.assertEqual(len(models), 6)

    def test_dummy_model(self):

        models = get_baseline_models()

        self.assertIsInstance(

            models["Dummy Regressor"],

            DummyRegressor
        )

    def test_log_target_pipeline(self):

        model = build_regression_pipeline(

            estimator=Ridge(),

            use_log_target=True
        )

        self.assertIsInstance(

            model,

            TransformedTargetRegressor
        )

    def test_original_target_pipeline(self):

        model = build_regression_pipeline(

            estimator=Ridge(),

            use_log_target=False
        )

        self.assertNotIsInstance(

            model,

            TransformedTargetRegressor
        )

    def test_cross_validation_predictions(self):

        X = pd.DataFrame({

            "Feature": np.arange(20)
        })

        y = pd.Series(

            np.arange(20) * 1000 + 10000
        )

        cv = KFold(

            n_splits=5,

            shuffle=True,

            random_state=42
        )

        results, predictions = evaluate_cross_validation(

            model=DummyRegressor(),

            X=X,

            y=y,

            cv=cv,

            model_name="Test Dummy"
        )

        self.assertEqual(len(results), 5)

        self.assertEqual(len(predictions), 20)

        self.assertTrue(

            np.isfinite(predictions).all()
        )


if __name__ == "__main__":

    unittest.main()