"""
Automated unit tests for deterministic feature engineering
and preprocessing utilities.
"""

import unittest

import numpy as np
import pandas as pd

from src.feature_engineering import (
    create_features,
    REQUIRED_NUMERIC_COLUMNS,
    QUALITY_COLUMNS
)

from src.preprocessing import (
    SkewnessTransformer
)


class TestFeatureEngineering(unittest.TestCase):

    def setUp(self):

        # Create synthetic property records
        self.data = pd.DataFrame({

            column: [1, 2]

            for column in REQUIRED_NUMERIC_COLUMNS
        })

        # Configure quality categories
        for column in QUALITY_COLUMNS:

            self.data[column] = [
                "TA",
                "Gd"
            ]

        # Configure property characteristics
        self.data["TotalBsmtSF"] = [800, 1000]
        self.data["1stFlrSF"] = [1000, 1200]
        self.data["2ndFlrSF"] = [500, 0]

        self.data["YearBuilt"] = [2000, 1990]
        self.data["YrSold"] = [2010, 2010]
        self.data["YearRemodAdd"] = [2005, 1990]

        self.data["GarageCars"] = [2, 0]
        self.data["GarageArea"] = [400, 0]

        self.data["FullBath"] = [2, 1]
        self.data["HalfBath"] = [1, 0]
        self.data["BsmtFullBath"] = [1, 0]
        self.data["BsmtHalfBath"] = [0, 0]

        self.result = create_features(
            self.data
        )

    def test_total_square_feet(self):

        self.assertEqual(
            self.result.loc[0, "TotalSF"],
            2300
        )

    def test_house_age(self):

        self.assertEqual(
            self.result.loc[0, "HouseAge"],
            10
        )

    def test_total_bathrooms(self):

        self.assertEqual(
            self.result.loc[0, "TotalBathrooms"],
            3.5
        )

    def test_garage_indicator(self):

        self.assertEqual(
            self.result.loc[0, "HasGarage"],
            1
        )

        self.assertEqual(
            self.result.loc[1, "HasGarage"],
            0
        )

    def test_quality_encoding(self):

        self.assertEqual(
            self.result.loc[0, "KitchenQualScore"],
            3
        )

    def test_original_data_preserved(self):

        self.assertNotIn(
            "TotalSF",
            self.data.columns
        )

    def test_engineered_feature_count(self):

        self.assertEqual(

            self.result.shape[1]
            -
            self.data.shape[1],

            40
        )

    def test_unknown_quality_category(self):

        sample = self.data.copy()

        sample.loc[0, "KitchenQual"] = "Unknown"

        result = create_features(sample)

        self.assertTrue(

            pd.isna(
                result.loc[0, "KitchenQualScore"]
            )
        )

    def test_absent_amenity_quality(self):

        sample = self.data.copy()

        sample.loc[0, "GarageQual"] = "None"

        result = create_features(sample)

        self.assertEqual(
            result.loc[0, "GarageQualScore"],
            0
        )

    def test_skewness_transformer(self):

        values = np.array([

            [0.0, 1.0],

            [1.0, 2.0],

            [2.0, 3.0],

            [100.0, 4.0]

        ])

        transformer = SkewnessTransformer()

        transformed = transformer.fit_transform(
            values
        )

        self.assertEqual(

            transformed.shape,

            values.shape
        )

        self.assertTrue(

            np.isfinite(transformed).all()
        )


if __name__ == "__main__":

    unittest.main()