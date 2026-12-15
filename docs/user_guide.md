# House Price Prediction – User Guide

## Access the Application

Live application:

https://sanketh-house-price-prediction.streamlit.app/

## Application Pages

### 1. Home

Provides the project introduction and application overview.

### 2. Price Prediction

Enter property characteristics using the available input
fields and generate an individual house price estimate.

### 3. Batch Prediction

Upload a CSV file containing the required property features.

Generate predictions for multiple properties and download
the resulting CSV file.

### 4. Model Performance

Review the recorded regression evaluation metrics.

### 5. Model Explainability

Explore the available feature importance visualizations
and understand which features influence model predictions.

### 6. About

Review project objectives, methodology and technical details.

## Input Validation

Provide valid property values and follow the required
CSV structure.

Invalid or incomplete inputs may be rejected by the
application validation system.

## Run Locally

From the project root, execute:

    python -m pip install -r app/requirements.txt

    python -m streamlit run app/app.py

## Disclaimer

Predictions are machine learning estimates and are not
certified property valuations.