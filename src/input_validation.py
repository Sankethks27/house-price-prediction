"""
Input validation utilities for the
House Price Prediction application.
"""

import math

import numpy as np
import pandas as pd


def get_default_property(schema):
    """
    Construct a property using deployment
    reference values.
    """

    return {
        feature: details["default"]
        for feature, details in schema.items()
    }


def validate_property_input(values, schema):
    """
    Validate a single property's input values.

    Return a list of validation errors.
    """

    errors = []

    for feature, details in schema.items():

        if feature not in values:

            errors.append(
                f"{feature}: Required feature is missing."
            )

            continue

        value = values[feature]

        if details["type"] == "numerical":

            try:

                numeric_value = float(value)

            except (TypeError, ValueError):

                errors.append(
                    f"{feature}: Must be numerical."
                )

                continue

            if not math.isfinite(numeric_value):

                errors.append(
                    f"{feature}: Must be finite."
                )

                continue

            minimum = details.get("minimum")
            maximum = details.get("maximum")

            if minimum is not None:

                if numeric_value < minimum:

                    errors.append(
                        f"{feature}: Minimum supported "
                        f"value is {minimum}."
                    )

            if maximum is not None:

                if numeric_value > maximum:

                    errors.append(
                        f"{feature}: Maximum supported "
                        f"value is {maximum}."
                    )

        elif details["type"] == "categorical":

            if pd.isna(value):

                if not details.get(
                    "allows_missing", False
                ):

                    errors.append(
                        f"{feature}: Missing value "
                        "is not supported."
                    )

            elif value not in details["options"]:

                errors.append(
                    f"{feature}: Unsupported category."
                )

    return errors


def validate_batch_input(data, required_features):
    """
    Validate the structure of an uploaded CSV.
    """

    errors = []

    if data.empty:

        errors.append(
            "The uploaded dataset is empty."
        )

    if data.columns.duplicated().any():

        errors.append(
            "Duplicate column names detected."
        )

    missing_features = [
        feature
        for feature in required_features
        if feature not in data.columns
    ]

    if missing_features:

        errors.append(
            "Missing required features: "
            + ", ".join(missing_features)
        )

    if len(data) > 10000:

        errors.append(
            "Maximum batch size is 10,000 properties."
        )

    return errors


def property_to_dataframe(values, required_features):
    """
    Convert a validated property into a
    model-compatible DataFrame.
    """

    return pd.DataFrame(
        [values],
        columns=required_features
    )