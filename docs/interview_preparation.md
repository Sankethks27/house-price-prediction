# House Price Prediction – Interview Preparation

## 1. What problem does the project solve?

The project estimates residential property sale prices
using supervised machine learning regression.

## 2. Why is this a regression problem?

The target variable is a continuous numerical value
representing the sale price of a property.

## 3. Why is data preprocessing important?

Preprocessing improves data consistency and prepares
numerical and categorical features for model training.

## 4. Why is feature engineering important?

Feature engineering can represent meaningful property
characteristics and relationships that improve prediction.

## 5. Why use cross-validation?

Cross-validation evaluates model performance across
multiple data partitions and supports model selection.

## 6. Why maintain an independent holdout dataset?

An independent holdout dataset provides a final evaluation
on data not used for model selection or optimization.

## 7. What is MAE?

Mean Absolute Error measures the average absolute
difference between actual and predicted values.

## 8. What is RMSE?

Root Mean Squared Error measures prediction error while
placing greater emphasis on larger errors.

## 9. What is R-squared?

R-squared measures the proportion of target variation
explained by the model relative to a mean-based baseline.

## 10. What is data leakage?

Data leakage occurs when information unavailable at
prediction time influences model training or evaluation.

## 11. Why use hyperparameter optimization?

Hyperparameter optimization helps identify model
configurations that generalize effectively.

## 12. How was the model deployed?

The trained model was integrated into a Streamlit
application and hosted on Streamlit Community Cloud.

## 13. How does batch prediction work?

The application accepts a CSV file, validates its features,
applies the required preprocessing and generates predictions
for multiple records.

## 14. How did you validate the application?

The project uses automated tests, manual acceptance tests,
dependency validation and cloud deployment verification.

## 15. What would you improve?

I would introduce updated datasets, uncertainty estimates,
automated monitoring, drift detection and production-grade
deployment practices.

## 16. Which model performed best?

Refer to the actual selected model in the deployment
metadata and explain why it was selected using the
recorded evaluation results.