# Day 7 – Hyperparameter Tuning and Ensemble Learning

Three shortlisted models, randomized search, focused grid refinement, voting, weighted voting and stacking.

## Search workload

- Randomized Search: 150 CV fits
- Grid Search: 210 CV fits
- Tuned Model Evaluation: 15 CV fits
- Ensemble Evaluation: 15 CV fits

## Final candidate

Tuned CatBoost Regressor (Tuned)

CV MAE: $13,825.61; RMSE: $24,048.80; RMSLE: 0.1142; R²: 0.9027; improvement: 4.12%.

## Leaderboard

| Rank | Model | Stage | RMSE | RMSLE | R² |
|---|---|---|---|---|---|
| 1 | Tuned CatBoost Regressor | Tuned | 24048.80 | 0.1142 | 0.9027 |
| 2 | Weighted Voting Regressor | Ensemble | 24756.17 | 0.1161 | 0.8958 |
| 3 | Voting Regressor | Ensemble | 24783.76 | 0.1162 | 0.8956 |
| 4 | Stacking Regressor | Ensemble | 24525.05 | 0.1162 | 0.8984 |
| 5 | CatBoost Regressor | Original | 25784.48 | 0.1191 | 0.8873 |
| 6 | Tuned Gradient Boosting Regressor | Tuned | 25659.50 | 0.1203 | 0.8877 |
| 7 | Tuned XGBoost Regressor | Tuned | 26302.49 | 0.1218 | 0.8814 |
| 8 | Gradient Boosting Regressor | Original | 26439.62 | 0.1219 | 0.8815 |
| 9 | XGBoost Regressor | Original | 25978.04 | 0.1223 | 0.8848 |
| 10 | ElasticNet Regression | Original | 29568.04 | 0.1241 | 0.8417 |
| 11 | Lasso Regression | Original | 31785.12 | 0.1253 | 0.8101 |
| 12 | Ridge Regression | Original | 29711.72 | 0.1256 | 0.8406 |
| 13 | LightGBM Regressor | Original | 26944.26 | 0.1263 | 0.8771 |
| 14 | HistGradientBoosting Regressor | Original | 27478.65 | 0.1310 | 0.8730 |
| 15 | Extra Trees Regressor | Original | 27910.34 | 0.1339 | 0.8661 |
| 16 | Random Forest Regressor | Original | 29015.19 | 0.1397 | 0.8569 |
| 17 | Linear Regression | Original | 38408.69 | 0.1472 | 0.6865 |
| 18 | Decision Tree Regressor | Original | 36201.70 | 0.1794 | 0.7767 |
| 19 | Dummy Regressor | Original | 77160.11 | 0.3979 | -0.0016 |

## Limitations
Development scores informed selection and may be optimistic. Weights are heuristic. Search counts exclude refits and internal stacking fits. Holdout reserved for Day 8.
