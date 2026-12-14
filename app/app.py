"""
Project 3 - House Price Prediction

Interactive machine learning application.

Author: Sanketh
Version: 1.0.0
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import streamlit as st


# -------------------------------------------------
# Project configuration
# -------------------------------------------------

# Locate the root directory of the project.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Convert the project root to a string.
project_root_str = str(PROJECT_ROOT)

# Remove existing occurrences of the project root.
# This prevents incorrect module search priority.
while project_root_str in sys.path:
    sys.path.remove(project_root_str)

# Give the project root the highest import priority.
sys.path.insert(0, project_root_str)

# -------------------------------------------------
# Import reusable application utilities
# -------------------------------------------------

from app.utils import (
    load_deployment_resources,
    load_csv_report,
    format_currency,
    dataframe_to_csv,
    show_project_image
)

from src.input_validation import (
    get_default_property,
    validate_property_input,
    validate_batch_input,
    property_to_dataframe
)

from src.prediction import (
    prepare_prediction_input,
    predict_house_prices
)


# -------------------------------------------------
# Page configuration
# -------------------------------------------------

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# -------------------------------------------------
# Load deployment resources
# -------------------------------------------------

try:

    model, metadata, schema = (
        load_deployment_resources()
    )

except Exception as error:

    st.error(
        "Unable to load deployment resources."
    )

    st.exception(error)

    st.stop()


required_features = metadata["input_features"]

numerical_features = metadata[
    "numerical_features"
]

categorical_features = metadata[
    "categorical_features"
]

metrics = metadata["holdout_metrics"]


# -------------------------------------------------
# Application sidebar
# -------------------------------------------------

st.sidebar.title("🏠 House Price Prediction")

st.sidebar.caption(
    "End-to-End Regression Machine Learning"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Price Prediction",
        "Batch Prediction",
        "Model Performance",
        "Model Explainability",
        "About"
    ]
)

st.sidebar.divider()

st.sidebar.write("**Model Information**")

st.sidebar.write(
    f"Model: {metadata['model_name']}"
)

st.sidebar.write(
    f"Version: {metadata['model_version']}"
)

st.sidebar.write(
    f"Features: {len(required_features)}"
)

st.sidebar.caption(
    "Developed by Sanketh"
)


# -------------------------------------------------
# Important property features
# -------------------------------------------------

BASIC_FEATURES = [

    "OverallQual",
    "GrLivArea",
    "Neighborhood",
    "YearBuilt",
    "YearRemodAdd",
    "LotArea",
    "TotalBsmtSF",
    "GarageCars",
    "GarageArea",
    "FullBath",
    "BedroomAbvGr",
    "OverallCond",
    "HouseStyle",
    "KitchenQual",
    "CentralAir"
]

BASIC_FEATURES = [

    feature
    for feature in BASIC_FEATURES
    if feature in schema
]


# -------------------------------------------------
# Dynamic input widget
# -------------------------------------------------

def render_feature_widget(feature):
    """
    Generate an input widget from the
    saved deployment feature schema.
    """

    details = schema[feature]

    label = feature

    if details["type"] == "numerical":

        minimum = details["minimum"]
        maximum = details["maximum"]
        default = details["default"]

        if minimum is None or maximum is None:

            st.caption(
                f"{feature}: No numerical range available."
            )

            return default

        if minimum == maximum:

            st.caption(
                f"{feature}: Fixed value {default}"
            )

            return default

        integer_features = {

            "MSSubClass",
            "OverallQual",
            "OverallCond",
            "YearBuilt",
            "YearRemodAdd",
            "GarageYrBlt",
            "GarageCars",
            "FullBath",
            "HalfBath",
            "BsmtFullBath",
            "BsmtHalfBath",
            "BedroomAbvGr",
            "KitchenAbvGr",
            "TotRmsAbvGrd",
            "Fireplaces",
            "MoSold",
            "YrSold"
        }

        if feature in integer_features:

            return st.number_input(
                label,
                min_value=int(minimum),
                max_value=int(maximum),
                value=int(default),
                step=1,
                key=f"input_{feature}"
            )

        return st.number_input(
            label,
            min_value=float(minimum),
            max_value=float(maximum),
            value=float(default),
            step=1.0,
            key=f"input_{feature}"
        )

    options = list(details["options"])

    if details.get("allows_missing", False):

        options.append(None)

    if not options:

        return None

    default = details["default"]

    default_index = (
        options.index(default)
        if default in options
        else 0
    )

    return st.selectbox(
        label,
        options=options,
        index=default_index,
        format_func=lambda value: (
            "Missing / Not specified"
            if value is None
            else str(value)
        ),
        key=f"input_{feature}"
    )


# -------------------------------------------------
# Home page
# -------------------------------------------------

def home_page():

    st.title("🏠 House Price Prediction")

    st.subheader(
        "Machine Learning Powered Property Valuation"
    )

    st.write(
        """
        Estimate residential property sale prices
        using a trained regression model based on
        the Ames Housing dataset.

        This application demonstrates an end-to-end
        machine learning workflow, from data
        preparation to model deployment.
        """
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Training Properties",
        f"{metadata['deployment_training_rows']:,}"
    )

    col2.metric(
        "Input Features",
        metadata["input_feature_count"]
    )

    col3.metric(
        "Holdout R²",
        f"{metrics['R2']:.4f}"
    )

    col4.metric(
        "Holdout RMSE",
        format_currency(metrics["RMSE"])
    )

    st.divider()

    st.subheader("Application Capabilities")

    left, right = st.columns(2)

    with left:

        st.markdown(
            """
            ### Price Estimation

            - Interactive property inputs
            - Individual house price prediction
            - Advanced property settings
            - Downloadable prediction results
            """
        )

    with right:

        st.markdown(
            """
            ### Model Analytics

            - Batch CSV predictions
            - Independent holdout metrics
            - Feature importance analysis
            - Residual diagnostics
            """
        )

    st.info(
        "Select Price Prediction from the sidebar "
        "to estimate a property sale price."
    )

    st.warning(
        "This is an educational model, not a "
        "professional real estate appraisal."
    )


# -------------------------------------------------
# Individual price prediction
# -------------------------------------------------

def prediction_page():

    st.title("💰 House Price Prediction")

    st.write(
        "Enter the property characteristics below."
    )

    st.info(
        "Unmodified fields use reference values "
        "from the training dataset."
    )

    values = get_default_property(schema)

    with st.form("property_prediction_form"):

        st.subheader("Basic Property Information")

        columns = st.columns(3)

        for index, feature in enumerate(
            BASIC_FEATURES
        ):

            with columns[index % 3]:

                values[feature] = (
                    render_feature_widget(feature)
                )

        with st.expander(
            "Advanced Property Settings"
        ):

            advanced_features = [

                feature
                for feature in required_features
                if feature not in BASIC_FEATURES
            ]

            advanced_columns = st.columns(3)

            for index, feature in enumerate(
                advanced_features
            ):

                with advanced_columns[index % 3]:

                    values[feature] = (
                        render_feature_widget(feature)
                    )

        submitted = st.form_submit_button(
            "Predict House Price",
            type="primary",
            use_container_width=True
        )

    if submitted:

        errors = validate_property_input(
            values,
            schema
        )

        if errors:

            st.error(
                "Please correct the following inputs."
            )

            for error in errors:

                st.write(error)

            return

        try:

            property_data = property_to_dataframe(
                values,
                required_features
            )

            prepared = prepare_prediction_input(
                property_data,
                required_features,
                numerical_features,
                categorical_features
            )

            prediction = predict_house_prices(
                model,
                prepared,
                required_features
            )[0]

            st.session_state[
                "prediction_result"
            ] = float(prediction)

            st.session_state[
                "prediction_inputs"
            ] = property_data

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )

            return

    if "prediction_result" in st.session_state:

        prediction = st.session_state[
            "prediction_result"
        ]

        st.divider()

        st.success(
            "House price prediction completed."
        )

        st.metric(
            "Estimated Sale Price",
            format_currency(prediction)
        )

        st.caption(
            "Estimated price in US dollars."
        )

        result = st.session_state[
            "prediction_inputs"
        ].copy()

        result["PredictedSalePrice"] = prediction

        with st.expander(
            "View Submitted Property Information"
        ):

            st.dataframe(
                result.T.rename(
                    columns={0: "Value"}
                ),
                use_container_width=True
            )

        st.download_button(
            "Download Prediction",
            data=dataframe_to_csv(result),
            file_name="house_price_prediction.csv",
            mime="text/csv"
        )

        st.warning(
            "This estimate does not include a "
            "calibrated prediction interval and "
            "should not replace a professional appraisal."
        )


# -------------------------------------------------
# Batch prediction page
# -------------------------------------------------

def batch_prediction_page():

    st.title("📂 Batch House Price Prediction")

    st.write(
        "Upload a CSV containing the original "
        "79 property predictors."
    )

    default_property = get_default_property(
        schema
    )

    template = property_to_dataframe(
        default_property,
        required_features
    )

    st.download_button(
        "Download CSV Template",
        data=dataframe_to_csv(template),
        file_name="house_price_input_template.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload property data",
        type=["csv"]
    )

    if uploaded_file is None:

        return

    try:

        data = pd.read_csv(
            uploaded_file,
            dtype={
                column: "string"
                for column in categorical_features
            },
            keep_default_na=False,
            na_values=[""]
        )

    except Exception as error:

        st.error(
            f"Unable to read CSV: {error}"
        )

        return

    st.write(
        f"Uploaded properties: {len(data):,}"
    )

    st.dataframe(
        data.head(10),
        use_container_width=True
    )

    errors = validate_batch_input(
        data,
        required_features
    )

    if errors:

        for error in errors:

            st.error(error)

        return

    if st.button(
        "Generate Batch Predictions",
        type="primary"
    ):

        try:

            with st.spinner(
                "Generating house price predictions..."
            ):

                prepared = prepare_prediction_input(
                    data,
                    required_features,
                    numerical_features,
                    categorical_features
                )

                # Reject infinite numerical inputs.
                numeric_values = prepared[
                    numerical_features
                ].to_numpy(dtype=float)

                if np.isinf(numeric_values).any():

                    raise ValueError(
                        "Infinite numerical inputs detected."
                    )

                predictions = predict_house_prices(
                    model,
                    prepared,
                    required_features
                )

                result = data.copy()

                result[
                    "PredictedSalePrice"
                ] = predictions

                st.session_state[
                    "batch_prediction_result"
                ] = result

        except Exception as error:

            st.error(
                f"Batch prediction failed: {error}"
            )

            return

    if "batch_prediction_result" in st.session_state:

        result = st.session_state[
            "batch_prediction_result"
        ]

        st.success(
            "Batch predictions generated."
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Properties",
            len(result)
        )

        col2.metric(
            "Average Predicted Price",
            format_currency(
                result["PredictedSalePrice"].mean()
            )
        )

        col3.metric(
            "Median Predicted Price",
            format_currency(
                result["PredictedSalePrice"].median()
            )
        )

        st.dataframe(
            result,
            use_container_width=True
        )

        st.download_button(
            "Download Batch Predictions",
            data=dataframe_to_csv(result),
            file_name="batch_house_price_predictions.csv",
            mime="text/csv"
        )


# -------------------------------------------------
# Model performance page
# -------------------------------------------------

def performance_page():

    st.title("📊 Model Performance")

    st.subheader(
        "Independent Holdout Evaluation"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "MAE",
        format_currency(metrics["MAE"])
    )

    col2.metric(
        "RMSE",
        format_currency(metrics["RMSE"])
    )

    col3.metric(
        "R²",
        f"{metrics['R2']:.4f}"
    )

    col4, col5, col6 = st.columns(3)

    col4.metric(
        "RMSLE",
        f"{metrics['RMSLE']:.4f}"
    )

    col5.metric(
        "MAPE",
        f"{metrics['MAPE']:.2f}%"
    )

    col6.metric(
        "Holdout Properties",
        metadata["holdout_rows"]
    )

    st.info(
        "These metrics describe the Day 7 fitted "
        "model evaluated on the independent "
        "Day 8 holdout dataset. The deployment "
        "model was subsequently refitted using "
        "all labeled observations."
    )

    st.subheader("Actual vs Predicted Prices")

    show_project_image(
        "82_holdout_actual_vs_predicted.png"
    )

    st.subheader("Baseline Comparison")

    baseline = load_csv_report(
        "130_holdout_baseline_comparison.csv"
    )

    st.dataframe(
        baseline.round(4),
        use_container_width=True
    )

    show_project_image(
        "80_holdout_baseline_comparison.png"
    )

    st.subheader("Generalization Performance")

    generalization = load_csv_report(
        "131_generalization_comparison.csv"
    )

    st.dataframe(
        generalization.round(4),
        use_container_width=True
    )

    show_project_image(
        "81_generalization_comparison.png"
    )

    st.subheader("Property Price Segments")

    segments = load_csv_report(
        "135_price_segment_performance.csv"
    )

    st.dataframe(
        segments.round(4),
        use_container_width=True
    )

    left, right = st.columns(2)

    with left:

        show_project_image(
            "88_price_segment_rmse.png"
        )

    with right:

        show_project_image(
            "89_price_segment_mape.png"
        )


# -------------------------------------------------
# Explainability page
# -------------------------------------------------

def explainability_page():

    st.title("🔍 Model Explainability")

    st.write(
        "Understand which property characteristics "
        "the fitted model relies on."
    )

    importance = load_csv_report(
        "136_permutation_feature_importance.csv"
    )

    top_count = st.slider(
        "Number of important features",
        min_value=5,
        max_value=30,
        value=15
    )

    top_features = importance.head(
        top_count
    )

    st.subheader("Permutation Feature Importance")

    st.bar_chart(
        top_features.set_index(
            "Feature"
        )["ImportanceMean"]
    )

    st.dataframe(
        top_features.round(5),
        use_container_width=True
    )

    show_project_image(
        "90_permutation_feature_importance.png"
    )

    st.info(
        "Permutation importance measures model "
        "reliance rather than causal effects."
    )

    st.subheader("Individual Prediction Explanation")

    show_project_image(
        "91_local_prediction_explanation.png"
    )

    st.caption(
        "This is a reference-value replacement "
        "explanation for a selected holdout property, "
        "not a live explanation of your current prediction."
    )

    st.subheader("Residual Analysis")

    left, right = st.columns(2)

    with left:

        show_project_image(
            "83_holdout_residual_distribution.png"
        )

    with right:

        show_project_image(
            "84_holdout_residual_scatter.png"
        )


# -------------------------------------------------
# About page
# -------------------------------------------------

def about_page():

    st.title("ℹ️ About This Project")

    st.markdown(
        """
        ## House Price Prediction

        **Author:** Sanketh

        **Project:** Data Science Portfolio - Project 3

        **Dataset:** Ames Housing Dataset

        **Machine Learning Task:** Regression

        **Target Variable:** SalePrice

        ## Technologies

        - Python
        - Pandas
        - NumPy
        - Scikit-learn
        - Matplotlib
        - Seaborn
        - Joblib
        - Streamlit
        - Git and GitHub

        ## Machine Learning Workflow

        1. Data understanding
        2. Data cleaning
        3. Exploratory data analysis
        4. Feature engineering
        5. Baseline regression
        6. Advanced regression
        7. Hyperparameter tuning
        8. Final evaluation and explainability
        9. Application deployment

        ## Limitations

        - Historical housing dataset.
        - Geographically limited training data.
        - Estimates may not generalize to other markets.
        - No calibrated prediction intervals.
        - No professional appraisal certification.
        - No formal fairness validation.

        ## Intended Use

        Educational demonstration and data science
        portfolio development.
        """
    )

    st.subheader("Selected Model")

    st.write(metadata["model_name"])

    st.subheader("Model Card")

    model_card_path = (
        PROJECT_ROOT
        / "docs"
        / "model_card.md"
    )

    if model_card_path.is_file():

        with st.expander("Read Full Model Card"):

            st.markdown(
                model_card_path.read_text(
                    encoding="utf-8"
                )
            )


# -------------------------------------------------
# Page routing
# -------------------------------------------------

if page == "Home":

    home_page()

elif page == "Price Prediction":

    prediction_page()

elif page == "Batch Prediction":

    batch_prediction_page()

elif page == "Model Performance":

    performance_page()

elif page == "Model Explainability":

    explainability_page()

elif page == "About":

    about_page()


# -------------------------------------------------
# Footer
# -------------------------------------------------

st.divider()

st.caption(
    "House Price Prediction | "
    "Developed by Sanketh | "
    "Version 1.0.0"
)