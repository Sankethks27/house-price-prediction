# Model Card – House Price Prediction

## Model details
Tuned CatBoost Regressor (Tuned), version 1.0.0. Regression; SalePrice in USD; 79 predictors.

## Intended use
Education, portfolio demonstration and exploratory price estimation.

## Out-of-scope use
Not a substitute for professional appraisal, mortgage underwriting or legally binding valuation.

## Training data
Historical Ames Housing data: 1,168 development and 292 holdout properties. Final refit on all 1,460 labeled properties.

## Evaluation results
| Metric | Result |
|---|---:|
| MAE | 14,797.9677 |
| MSE | 745,868,435.8996 |
| RMSE | 27,310.5920 |
| RMSLE | 0.1307 |
| R2 | 0.9028 |
| MAPE | 8.7112 |
These metrics describe the selected model before refitting.

## Explainability
Permutation importance and reference-value replacement; neither establishes causality.

## Limitations and risks
Geographic and temporal limitations, distribution shift, unusual properties, incomplete inputs, no calibrated prediction intervals, no formal fairness or external-market validation. Neighborhood features may reflect historical socioeconomic differences.

## Artifact and deployment
final_house_price_model.joblib; prepared for Day 9 Streamlit development.

# Model Card – House Price Prediction

## Model Overview

- Project: House Price Prediction
- Project version: 1.0.0
- Learning type: Supervised machine learning
- Task: Regression
- Target: Residential property sale price
- Deployment framework: Streamlit
- Original input predictors: 79

## Model Details

The selected deployment model, model version and training
configuration are recorded in:

`reports/141_final_deployment_metadata.json`

## Intended Use

- Educational machine learning demonstrations
- Preliminary property price estimation
- Regression model experimentation
- Data science portfolio demonstration

## Out-of-Scope Use

- Certified property appraisal
- Automated mortgage approval
- Guaranteed investment recommendations
- Unverified predictions in unrelated housing markets

## Input Data

The model uses structured residential property attributes,
including numerical and categorical features.

## Output

The application returns an estimated property sale price.

## Evaluation

The model is evaluated using independent holdout data.

Actual evaluation results are available in:

`reports/158_final_model_performance.csv`

## Explainability

The application includes model explainability and feature
importance information to support interpretation.

Feature importance does not establish causal relationships.

## Limitations

- Predictions depend on input quality.
- Housing market conditions may change over time.
- Historical data may not represent current property prices.
- Unseen property characteristics may reduce accuracy.
- Model performance may vary across locations and price ranges.

## Maintenance

Future improvements should include updated training data,
performance monitoring, drift detection and periodic
model evaluation.