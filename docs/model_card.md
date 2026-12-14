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