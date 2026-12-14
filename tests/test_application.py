"""
Streamlit application smoke tests.
"""

import unittest

from pathlib import Path

from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]

APP_PATH = (
    PROJECT_ROOT / "app" / "app.py"
)


class TestApplication(unittest.TestCase):

    def setUp(self):

        self.app = AppTest.from_file(
            str(APP_PATH),
            default_timeout=120
        ).run()

    def test_home_page(self):

        self.assertEqual(
            len(self.app.exception),
            0
        )

    def test_prediction_page(self):

        self.app.sidebar.radio[0].set_value(
            "Price Prediction"
        ).run()

        self.assertEqual(
            len(self.app.exception),
            0
        )

    def test_batch_page(self):

        self.app.sidebar.radio[0].set_value(
            "Batch Prediction"
        ).run()

        self.assertEqual(
            len(self.app.exception),
            0
        )

    def test_performance_page(self):

        self.app.sidebar.radio[0].set_value(
            "Model Performance"
        ).run()

        self.assertEqual(
            len(self.app.exception),
            0
        )

    def test_explainability_page(self):

        self.app.sidebar.radio[0].set_value(
            "Model Explainability"
        ).run()

        self.assertEqual(
            len(self.app.exception),
            0
        )

    def test_about_page(self):

        self.app.sidebar.radio[0].set_value(
            "About"
        ).run()

        self.assertEqual(
            len(self.app.exception),
            0
        )


if __name__ == "__main__":

    unittest.main()