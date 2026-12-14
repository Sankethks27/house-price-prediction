"""
Automated tests for application input validation.
"""

import unittest

import numpy as np
import pandas as pd

from src.input_validation import (
    get_default_property,
    validate_property_input,
    validate_batch_input,
    property_to_dataframe
)


class TestInputValidation(unittest.TestCase):

    def setUp(self):

        self.schema = {

            "Area": {
                "type": "numerical",
                "minimum": 500,
                "maximum": 5000,
                "default": 1500
            },

            "Quality": {
                "type": "categorical",
                "options": ["Good", "Average"],
                "default": "Average",
                "allows_missing": False
            }
        }

        self.values = get_default_property(
            self.schema
        )

    def test_default_property(self):

        self.assertEqual(
            self.values["Area"],
            1500
        )

    def test_valid_property(self):

        self.assertEqual(
            validate_property_input(
                self.values,
                self.schema
            ),
            []
        )

    def test_missing_feature(self):

        self.values.pop("Area")

        self.assertTrue(
            validate_property_input(
                self.values,
                self.schema
            )
        )

    def test_invalid_number(self):

        self.values["Area"] = "invalid"

        self.assertTrue(
            validate_property_input(
                self.values,
                self.schema
            )
        )

    def test_infinite_number(self):

        self.values["Area"] = np.inf

        self.assertTrue(
            validate_property_input(
                self.values,
                self.schema
            )
        )

    def test_out_of_range_number(self):

        self.values["Area"] = 10000

        self.assertTrue(
            validate_property_input(
                self.values,
                self.schema
            )
        )

    def test_invalid_category(self):

        self.values["Quality"] = "Unknown"

        self.assertTrue(
            validate_property_input(
                self.values,
                self.schema
            )
        )

    def test_valid_batch(self):

        data = pd.DataFrame(
            [self.values]
        )

        self.assertEqual(
            validate_batch_input(
                data,
                ["Area", "Quality"]
            ),
            []
        )

    def test_empty_batch(self):

        self.assertTrue(
            validate_batch_input(
                pd.DataFrame(),
                ["Area", "Quality"]
            )
        )

    def test_dataframe_conversion(self):

        result = property_to_dataframe(
            self.values,
            ["Area", "Quality"]
        )

        self.assertEqual(
            result.shape,
            (1, 2)
        )


if __name__ == "__main__":

    unittest.main()