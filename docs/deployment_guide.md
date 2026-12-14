# House Price Prediction – Deployment Guide

## Deployment Architecture

User Input
    |
Streamlit Application
    |
Input Validation
    |
Saved Machine Learning Pipeline
    |
House Price Prediction
    |
Prediction Display and CSV Download

## Application Entrypoint

app/app.py

## Model Artifact

models/final_house_price_model.joblib

## Deployment Requirements

app/requirements.txt

## Required Metadata

- reports/140_deployment_input_schema.json
- reports/141_final_deployment_metadata.json

## Local Execution

```bash
python -m streamlit run app/app.py
```

## Cloud Deployment

Platform: Streamlit Community Cloud

Repository branch: main

Application entrypoint: app/app.py

Python version: Match the training environment.

## Validation

The application must pass input validation,
prediction consistency and application smoke tests.

## Security

Only load the trusted model artifact generated
by the project training workflow.

Never deserialize model files uploaded by users.

Do not commit credentials or environment secrets.

## Deployment Status

Pending cloud verification.