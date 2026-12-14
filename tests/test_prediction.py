"""
Automated tests for prediction utilities.
"""

import unittest

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge

from src.prediction import (
    validate_input_schema,
    prepare_prediction_input,
    predict_house_prices,
    create_submission
)


class TestPrediction(unittest.TestCase):

    def setUp(self):

        self.X = pd.DataFrame({
            "Area": [1000, 1500, 2000, 2500],
            "Quality": [3, 5, 7, 9]
        })

        self.y = [
            100000,
            150000,
            200000,
            250000
        ]

        self.features = [
            "Area",
            "Quality"
        ]

        self.model = Ridge().fit(
            self.X,
            self.y
        )

    def test_valid_schema(self):

        result = validate_input_schema(
            self.X,
            self.features
        )

        self.assertEqual(
            list(result.columns),
            self.features
        )

    def test_missing_feature(self):

        with self.assertRaises(ValueError):

            validate_input_schema(
                self.X[["Area"]],
                self.features
            )

    def test_feature_order(self):

        result = validate_input_schema(
            self.X[["Quality", "Area"]],
            self.features
        )

        self.assertEqual(
            list(result.columns),
            self.features
        )

    def test_prepare_numerical_input(self):

        data = self.X.astype(str)

        result = prepare_prediction_input(
            data,
            self.features,
            self.features,
            []
        )

        self.assertTrue(
            pd.api.types.is_numeric_dtype(
                result["Area"]
            )
        )

    def test_prediction_count(self):

        predictions = predict_house_prices(
            self.model,
            self.X,
            self.features
        )

        self.assertEqual(
            len(predictions),
            len(self.X)
        )

    def test_positive_predictions(self):

        predictions = predict_house_prices(
            self.model,
            self.X,
            self.features
        )

        self.assertTrue(
            (predictions > 0).all()
        )

    def test_submission_columns(self):

        result = create_submission(
            [1, 2],
            [100000, 200000]
        )

        self.assertEqual(
            list(result.columns),
            ["Id", "SalePrice"]
        )

    def test_submission_duplicate_ids(self):

        with self.assertRaises(ValueError):

            create_submission(
                [1, 1],
                [100000, 200000]
            )

    def test_submission_invalid_price(self):

        with self.assertRaises(ValueError):

            create_submission(
                [1, 2],
                [100000, -200000]
            )

    def test_submission_nonfinite_prediction(self):

        with self.assertRaises(ValueError):

            create_submission(
                [1, 2],
                [100000, np.nan]
            )


if __name__ == "__main__":

    unittest.main()