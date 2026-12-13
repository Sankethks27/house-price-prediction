# Day 5 – Baseline Regression Results

Five-fold shuffled cross-validation; seed 42; fold-specific preprocessing; holdout reserved.

Best model: ElasticNet Regression
CV MAE: $15,014.10
CV RMSE: $29,568.04
CV RMSLE: 0.1241
CV R²: 0.8417
RMSLE improvement: 68.82%

| Rank | Model | CV RMSE | CV RMSLE | CV R² |
|---:|---|---:|---:|---:|
| 1 | ElasticNet Regression | 29,568.04 | 0.1241 | 0.8417 |
| 2 | Lasso Regression | 31,785.12 | 0.1253 | 0.8101 |
| 3 | Ridge Regression | 29,711.72 | 0.1256 | 0.8406 |
| 4 | Linear Regression | 38,408.69 | 0.1472 | 0.6865 |
| 5 | Decision Tree Regressor | 36,201.70 | 0.1794 | 0.7767 |
| 6 | Dummy Regressor | 77,160.11 | 0.3979 | -0.0016 |

## Limitations
Development CV estimates only; baseline hyperparameters not optimized; independent holdout evaluation required; controlled experiments use Ridge.

## Next Stage
Day 6 – Advanced Regression Models.