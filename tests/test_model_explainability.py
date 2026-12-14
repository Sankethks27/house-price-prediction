"""
Automated tests for model explainability.
"""

import unittest

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge

from src.model_explainability import (
    calculate_permutation_importance,
    calculate_residuals,
    calculate_absolute_percentage_errors,
    assign_price_segments,
    explain_reference_replacement
)


class TestModelExplainability(unittest.TestCase):

    def setUp(self):

        self.X = pd.DataFrame({
            "Area": np.arange(10, 30),
            "Quality": np.arange(20) % 5
        })

        self.y = (
            100000
            + self.X["Area"] * 1000
            + self.X["Quality"] * 500
        )

        self.model = Ridge().fit(
            self.X,
            self.y
        )

    def test_residual_formula(self):

        result = calculate_residuals(
            [100, 200],
            [90, 220]
        )

        np.testing.assert_allclose(
            result,
            [10, -20]
        )

    def test_perfect_prediction_residual(self):

        result = calculate_residuals(
            [100, 200],
            [100, 200]
        )

        np.testing.assert_allclose(
            result,
            [0, 0]
        )

    def test_percentage_error(self):

        result = calculate_absolute_percentage_errors(
            [100, 200],
            [90, 220]
        )

        np.testing.assert_allclose(
            result,
            [10, 10]
        )

    def test_invalid_actual_price(self):

        with self.assertRaises(ValueError):

            calculate_absolute_percentage_errors(
                [0],
                [100]
            )

    def test_residual_shape_mismatch(self):

        with self.assertRaises(ValueError):

            calculate_residuals(
                [100, 200],
                [100]
            )

    def test_price_segments(self):

        result = assign_price_segments(
            pd.Series([100, 200, 300]),
            (150, 250)
        )

        self.assertEqual(
            result.astype(str).tolist(),
            ["Affordable", "Mid-range", "Premium"]
        )

    def test_permutation_feature_count(self):

        result = calculate_permutation_importance(
            self.model,
            self.X,
            self.y,
            n_repeats=2
        )

        self.assertEqual(len(result), 2)

    def test_permutation_ranking(self):

        result = calculate_permutation_importance(
            self.model,
            self.X,
            self.y,
            n_repeats=2
        )

        self.assertTrue(
            result["ImportanceMean"]
            .is_monotonic_decreasing
        )

    def test_local_explanation(self):

        result = explain_reference_replacement(
            self.model,
            self.X.head(1),
            {"Area": 20, "Quality": 2},
            ["Area", "Quality"]
        )

        self.assertEqual(len(result), 2)

    def test_invalid_local_property_count(self):

        with self.assertRaises(ValueError):

            explain_reference_replacement(
                self.model,
                self.X.head(2),
                {"Area": 20},
                ["Area"]
            )


if __name__ == "__main__":

    unittest.main()