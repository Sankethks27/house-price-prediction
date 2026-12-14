# Day 8 – Final Model Evaluation

## Selected model
Tuned CatBoost Regressor (Tuned); 1,168 development rows, 292 holdout rows, 79 predictors.

## Independent holdout performance
| Metric | Result |
|---|---:|
| MAE | 14,797.9677 |
| MSE | 745,868,435.8996 |
| RMSE | 27,310.5920 |
| RMSLE | 0.1307 |
| R2 | 0.9028 |
| MAPE | 8.7112 |

## Generalization
Development RMSLE: 0.1142; holdout RMSLE: 0.1307; gap: 0.0165; baseline RMSE improvement: 69.20%.

## Top 10 important predictors
1. OverallQual
2. 2ndFlrSF
3. 1stFlrSF
4. TotalBsmtSF
5. GrLivArea
6. YearBuilt
7. OverallCond
8. YearRemodAdd
9. FullBath
10. LotArea

## Deployment and competition
Refitted on 1,460 labeled rows; generated 1,459 competition predictions. Holdout metrics describe the earlier model.

## Limitations
Historical Ames data may not generalize. Importance is not causal; local effects are not additive. Competition performance is unknown locally. No additional independent test set after refitting.