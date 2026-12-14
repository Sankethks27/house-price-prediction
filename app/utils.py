"""
Reusable Streamlit application utilities.
"""

from pathlib import Path
import json
import sys

import joblib
import pandas as pd
import streamlit as st


# Resolve the project root independently
# of the current working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:

    sys.path.insert(
        0,
        str(PROJECT_ROOT)
    )


MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
IMAGES_DIR = PROJECT_ROOT / "images"
DOCS_DIR = PROJECT_ROOT / "docs"


@st.cache_resource
def load_model():
    """
    Load and cache the trusted deployment model.
    """

    model_path = (
        MODELS_DIR
        / "final_house_price_model.joblib"
    )

    if not model_path.is_file():

        raise FileNotFoundError(
            f"Model artifact not found: {model_path}"
        )

    return joblib.load(model_path)


@st.cache_data
def load_json_report(filename):
    """
    Load a JSON report.
    """

    path = REPORTS_DIR / filename

    with open(path, encoding="utf-8") as file:

        return json.load(file)


@st.cache_data
def load_csv_report(filename):
    """
    Load a CSV report.
    """

    return pd.read_csv(
        REPORTS_DIR / filename
    )


def load_deployment_resources():
    """
    Retrieve the deployment model, metadata
    and feature schema.
    """

    model = load_model()

    metadata = load_json_report(
        "141_final_deployment_metadata.json"
    )

    schema = load_json_report(
        "140_deployment_input_schema.json"
    )

    return model, metadata, schema


def format_currency(value):
    """
    Format a numerical value in US dollars.
    """

    return f"${float(value):,.2f}"


def dataframe_to_csv(data):
    """
    Convert a DataFrame into downloadable CSV bytes.
    """

    return data.to_csv(
        index=False
    ).encode("utf-8")


def show_project_image(filename, caption=None):
    """
    Display an existing project visualization.
    """

    path = IMAGES_DIR / filename

    if path.is_file():

        st.image(
            str(path),
            caption=caption
        )

    else:

        st.info(
            f"Visualization unavailable: {filename}"
        )