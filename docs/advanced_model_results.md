# Day 6 – Advanced Regression Results

## Evaluation Strategy
Seven advanced models; five identical development folds; 35 advanced CV fits; mean RMSLE selection.

## Best Advanced Model
CatBoost Regressor
CV MAE: $14,570.18
CV RMSE: $25,784.48
CV RMSLE: 0.1191
CV R²: 0.8873
Improvement: 4.00%

## Best Overall Model
CatBoost Regressor

## Overall Model Leaderboard
| Rank | Model | Type | CV RMSE | CV RMSLE | CV R² |
|---:|---|---|---:|---:|---:|
| 1 | CatBoost Regressor | Advanced | 25,784.48 | 0.1191 | 0.8873 |
| 2 | Gradient Boosting Regressor | Advanced | 26,439.62 | 0.1219 | 0.8815 |
| 3 | XGBoost Regressor | Advanced | 25,978.04 | 0.1223 | 0.8848 |
| 4 | ElasticNet Regression | Baseline | 29,568.04 | 0.1241 | 0.8417 |
| 5 | Lasso Regression | Baseline | 31,785.12 | 0.1253 | 0.8101 |
| 6 | Ridge Regression | Baseline | 29,711.72 | 0.1256 | 0.8406 |
| 7 | LightGBM Regressor | Advanced | 26,944.26 | 0.1263 | 0.8771 |
| 8 | HistGradientBoosting Regressor | Advanced | 27,478.65 | 0.1310 | 0.8730 |
| 9 | Extra Trees Regressor | Advanced | 27,910.34 | 0.1339 | 0.8661 |
| 10 | Random Forest Regressor | Advanced | 29,015.19 | 0.1397 | 0.8569 |
| 11 | Linear Regression | Baseline | 38,408.69 | 0.1472 | 0.6865 |
| 12 | Decision Tree Regressor | Baseline | 36,201.70 | 0.1794 | 0.7767 |
| 13 | Dummy Regressor | Baseline | 77,160.11 | 0.3979 | -0.0016 |

## Day 7 Shortlisted Models
- CatBoost Regressor
- Gradient Boosting Regressor
- XGBoost Regressor

## Limitations
Development CV estimates only; hyperparameters not formally optimized; importance estimated on one fold and not causal; holdout reserved; artifacts intermediate.

## Next Stage
Day 7 – Hyperparameter Tuning and Ensemble Learning.