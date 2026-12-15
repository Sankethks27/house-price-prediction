# House Price Prediction

### End-to-End Regression Machine Learning

![Python](https://img.shields.io/badge/Python-Data%20Science-blue?logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Regression-green)
![Status](https://img.shields.io/badge/Status-In%20Progress-orange)

## Project Overview

An end-to-end Data Science and Machine Learning project
designed to predict residential property sale prices
using the Ames Housing dataset.

The project covers data understanding, preprocessing,
exploratory data analysis, advanced feature engineering,
regression modeling, hyperparameter optimization,
model evaluation, explainability and cloud deployment.

## Business Objective

Develop a machine learning solution that estimates
residential property sale prices based on historical
property characteristics.

## Dataset

Source:

[Kaggle – House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)

| Attribute | Value |
|---|---:|
| Training Records | 1,460 |
| Competition Test Records | 1,459 |
| Total Records | 2,919 |
| Predictor Features | 79 |
| Target Variable | SalePrice |
| Problem Type | Regression |
| Currency | USD |

## Technology Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- SciPy
- Scikit-learn
- Jupyter Notebook
- Git and GitHub
- Streamlit

## Project Workflow

```mermaid
flowchart TD
    A[Data Collection] --> B[Data Understanding]
    B --> C[Data Cleaning]
    C --> D[Exploratory Data Analysis]
    D --> E[Feature Engineering]
    E --> F[Regression Modeling]
    F --> G[Hyperparameter Optimization]
    G --> H[Final Model Evaluation]
    H --> I[Model Explainability]
    I --> J[Application Deployment]
```

## Day 1 – Data Understanding

Completed activities:

- Project environment setup
- Dataset loading
- Dataset schema validation
- Numerical and categorical feature analysis
- Missing value assessment
- Identifier validation
- Descriptive statistics
- Target variable analysis
- Business rule validation
- Dataset fingerprint generation
- Analytical report generation

### Initial Visualizations

![Missing Values](images/01_training_missing_values.png)

![Sale Price Distribution](images/02_sale_price_distribution.png)

![Log Sale Price Distribution](images/04_log_sale_price_distribution.png)

### Notebook

[Day 1 – Data Understanding](notebooks/01_data_understanding.ipynb)

## Day 2 – Data Cleaning and Preprocessing

Completed activities:

- Reproducible development and holdout split.
- Raw dataset fingerprint validation.
- Structural missing value treatment.
- Feature-specific cleaning rules.
- Analytical data type correction.
- Training-only statistical imputation.
- Neighborhood-based LotFrontage imputation.
- Duplicate and identifier validation.
- Preliminary numerical outlier detection.
- Housing business rule validation.
- Reusable Python cleaning module.
- Processed dataset generation.
- Final data quality validation.

### Dataset Partitioning

| Dataset | Records |
|---|---:|
| Development | 1,168 |
| Internal Holdout | 292 |
| Competition Test | 1,459 |

### Cleaning Results

| Metric | Result |
|---|---:|
| Original Labeled Records Preserved | 1,460 |
| Competition Records Preserved | 1,459 |
| Numerical Predictors | 34 |
| Categorical Predictors | 45 |
| Total Predictors | 79 |
| Remaining Missing Values | 0 |
| Rows Removed | 0 |
| Features Removed | 0 |
| Outliers Removed | 0 |
| Processed Datasets | 6 |
| Final Validation Checks | 22/22 |

### Data Cleaning Visualizations

![Missing Value Reduction](images/08_missing_value_reduction.png)

![Feature Type Correction](images/09_feature_type_correction.png)

![Potential Numerical Outliers](images/10_numerical_outlier_counts.png)

### Data Leakage Prevention

Statistical imputation parameters were calculated
using the development dataset only.

Structurally cleaned datasets are preserved for
leakage-safe cross-validation preprocessing.

### Notebook

[Day 2 – Data Cleaning](notebooks/02_data_cleaning.ipynb)

### Documentation

[Data Cleaning Strategy](docs/data_cleaning_strategy.md)

## Day 3 – Exploratory Data Analysis

Performed comprehensive exploratory analysis
using the development dataset.

### Analysis Completed

- Target variable distribution analysis.
- Numerical descriptive statistics.
- Categorical feature analysis.
- Rare category investigation.
- Pearson and Spearman correlation analysis.
- Multicollinearity investigation.
- Neighborhood price analysis.
- Property quality analysis.
- Garage and basement analysis.
- Property age and renovation analysis.
- Monthly and yearly sales analysis.
- Multivariate analysis.
- Statistical association analysis.
- Skewness and outlier investigation.

### EDA Deliverables

| Metric | Result |
|---|---:|
| Development Records Analyzed | 1,168 |
| Numerical Predictors | 34 |
| Categorical Predictors | 45 |
| Total Predictors | 79 |
| Analytical Visualizations | 25 |
| Business Insights | 10 |
| Feature Engineering Recommendations | 13 |
| Records Removed | 0 |
| Final Validation Checks | 26/26 |

### Key Visualizations

#### Target Distribution

![Sale Price Distribution](images/12_eda_sale_price_distribution.png)

#### Correlation Analysis

![Correlation Heatmap](images/20_correlation_heatmap.png)

#### Property Quality Analysis

![Overall Quality](images/23_overall_quality_vs_sale_price.png)

#### Neighborhood Analysis

![Neighborhood Prices](images/27_neighborhood_median_prices.png)

#### Multivariate Analysis

![Multivariate Analysis](images/33_multivariate_property_analysis.png)

### Business Insights

The actual calculated business findings
are available in the following document:

[EDA Business Insights](docs/eda_business_insights.md)

### Notebook

[Day 3 – Exploratory Data Analysis](notebooks/03_exploratory_data_analysis.ipynb)

### Data Leakage Prevention

EDA was restricted to the development dataset.

The internal holdout and competition test
datasets remain separate from exploratory
feature selection and transformation decisions.

## Day 4 – Advanced Feature Engineering

Implemented reusable feature engineering and
machine learning preprocessing pipelines
for residential property price prediction.

### Engineered Feature Groups

| Feature Group | Features Created |
|---|---:|
| Property Size | 5 |
| Property Age and Renovation | 5 |
| Bathrooms and Rooms | 5 |
| Amenity Indicators | 7 |
| Ordinal Quality Scores | 10 |
| Interaction Features | 5 |
| Ratio Features | 3 |
| Total | 40 |

### Feature Engineering Results

| Metric | Result |
|---|---:|
| Original Predictors | 79 |
| Engineered Features | 40 |
| Total Predictors | 119 |
| Numerical Predictors | 74 |
| Categorical Predictors | 45 |
| Development Records | 1,168 |
| Holdout Records | 292 |
| Competition Records | 1,459 |
| Analytical Visualizations | 8 |
| Final Validation Checks | 30/30 |
| Automated Unit Tests | 10/10 |

### Preprocessing Pipelines

Two reusable preprocessing configurations
were implemented:

- Linear regression preprocessing.
- Tree-based regression preprocessing.

Both configurations support missing-value
handling, categorical encoding, rare-category
grouping and unseen category handling.

### Key Visualizations

#### Engineered Feature Groups

![Engineered Features](images/37_engineered_feature_groups.png)

#### Engineered Feature Correlations

![Engineered Correlations](images/41_engineered_target_correlations.png)

#### Original vs Engineered Features

![Feature Comparison](images/42_original_engineered_comparison.png)

#### Skewness Transformation

![Skewness Transformation](images/43_skewness_transformation_comparison.png)

### Reusable Source Code

- [Feature Engineering Module](src/feature_engineering.py)
- [Preprocessing Module](src/preprocessing.py)
- [Automated Tests](tests/test_feature_engineering.py)

### Documentation

[Feature Engineering Strategy](docs/feature_engineering_strategy.md)

### Notebook

[Day 4 – Advanced Feature Engineering](notebooks/04_feature_engineering.ipynb)

### Data Leakage Prevention

Deterministic feature engineering preserves
dataset separation.

Learned preprocessing will be fitted independently
within each cross-validation training fold during
model development.

## Project Progress

| Day | Stage | Status |
|---|---|---|
| 1 | Data Understanding | Completed |
| 2 | Data Cleaning | Completed |
| 3 | Exploratory Data Analysis | Completed |
| 4 | Feature Engineering | Completed |
| 5 | Baseline Regression | Completed |
| 6 | Advanced Regression | Completed |
| 7 | Hyperparameter Optimization | Completed |
| 8 | Final Model Evaluation | Completed |
| 9 | Application Deployment | Pending |
| 10 | Professional Portfolio | Pending |

## Data Availability

Raw competition datasets are excluded from version control.

Download the original files from the official Kaggle
competition and place them in data/raw/.

## Author

Sanketh

Data Science | Machine Learning | Data Analytics

## Disclaimer

This project is intended for educational and professional
portfolio demonstration purposes. Predictions should not
be used as professional property valuations without
additional validation.

<!-- DAY5_START -->
## Day 5 ? Baseline Regression Models

Implemented six baseline regression algorithms using
five-fold cross-validation and fold-specific preprocessing.

### Models Evaluated

- Dummy Regressor
- Linear Regression
- Ridge Regression
- Lasso Regression
- ElasticNet Regression
- Decision Tree Regressor

### Best Baseline Model

| Metric | Result |
|---|---:|
| Model | ElasticNet Regression |
| CV MAE | $15,014.10 |
| CV RMSE | $29,568.04 |
| CV RMSLE | 0.1241 |
| CV R? | 0.8417 |
| RMSLE Improvement over Dummy | 68.82% |

### Model Development

- Six baseline regression models.
- Five-fold cross-validation.
- Thirty baseline cross-validation fits.
- Ten controlled experiment fits.
- Out-of-fold prediction analysis.
- Residual and prediction error analysis.
- Reusable regression training utilities.
- Complete saved baseline model pipeline.

### Key Visualizations

![RMSLE Comparison](images/46_baseline_rmsle_comparison.png)

![RMSE Comparison](images/47_baseline_rmse_comparison.png)

![Training vs Validation](images/49_training_validation_comparison.png)

![Actual vs Predicted](images/53_actual_vs_predicted_prices.png)

![Residual Diagnostics](images/54_residual_diagnostics.png)

### Documentation

[Baseline Model Results](docs/baseline_model_results.md)

[Day 5 Notebook](notebooks/05_baseline_regression.ipynb)

### Evaluation Note

All reported model performance values are development
cross-validation results. The internal holdout dataset
remains reserved for final evaluation.
<!-- DAY5_END -->

<!-- DAY6_START -->
## Day 6 ? Advanced Regression Models

Implemented seven advanced regression algorithms
using five-fold cross-validation.

### Advanced Models Evaluated

- Random Forest Regressor
- Extra Trees Regressor
- Gradient Boosting Regressor
- HistGradientBoosting Regressor
- XGBoost Regressor
- LightGBM Regressor
- CatBoost Regressor

### Best Advanced Model

| Metric | Result |
|---|---:|
| Model | CatBoost Regressor |
| CV MAE | $14,570.18 |
| CV RMSE | $25,784.48 |
| CV RMSLE | 0.1191 |
| CV R? | 0.8873 |
| Improvement over baseline | 4.00% |

### Best Overall Model

| Metric | Result |
|---|---:|
| Model | CatBoost Regressor |
| Model Type | Advanced |
| CV MAE | $14,570.18 |
| CV RMSE | $25,784.48 |
| CV RMSLE | 0.1191 |
| CV R? | 0.8873 |

### Day 7 Shortlisted Models

- CatBoost Regressor
- Gradient Boosting Regressor
- XGBoost Regressor

### Key Achievements

- Seven advanced regression algorithms.
- Thirteen total regression models.
- Thirty-five advanced cross-validation fits.
- Seventy-five cumulative cross-validation fits.
- Model stability and overfitting analysis.
- Out-of-fold prediction diagnostics.
- Permutation feature importance.
- Reusable model artifacts.

### Key Visualizations

![Advanced RMSLE](images/56_advanced_rmsle_comparison.png)

![Overall Leaderboard](images/59_overall_model_leaderboard.png)

![Overfitting Analysis](images/61_advanced_overfitting_analysis.png)

![Actual vs Predicted](images/63_advanced_actual_vs_predicted.png)

![Feature Importance](images/66_advanced_feature_importance.png)

### Documentation

[Advanced Model Results](docs/advanced_model_results.md)

[Day 6 Notebook](notebooks/06_advanced_regression.ipynb)

### Evaluation Note

All performance metrics are development
cross-validation estimates.

The internal holdout dataset remains reserved
for final independent evaluation.
<!-- DAY6_END -->

<!-- DAY7_START -->
## Day 7 ? Hyperparameter Tuning and Ensemble Learning

Optimized three shortlisted regression models using
randomized search and focused grid-search refinement.

### Ensemble Models

- Voting Regressor
- Weighted Voting Regressor
- Stacking Regressor

### Final Model Candidate

| Metric | Result |
|---|---:|
| Model | Tuned CatBoost Regressor |
| Stage | Tuned |
| CV MAE | $13,825.61 |
| CV RMSE | $24,048.80 |
| CV RMSLE | 0.1142 |
| CV R? | 0.9027 |
| Improvement over Day 6 | 4.12% |

### Training Summary

| Item | Count |
|---|---:|
| Original models | 13 |
| Tuned models | 3 |
| Ensemble models | 3 |
| Total candidates | 19 |
| Randomized search CV fits | 150 |
| Grid search CV fits | 210 |
| Day 7 top-level CV fits | 390 |

### Key Visualizations

![Optimization](images/70_hyperparameter_optimization.png)

![Tuning Improvement](images/71_tuning_improvement.png)

![Ensemble Comparison](images/74_tuned_ensemble_comparison.png)

![Final Leaderboard](images/75_final_model_leaderboard.png)

![Final Predictions](images/78_final_candidate_predictions.png)

### Documentation

[Day 7 Notebook](notebooks/07_hyperparameter_tuning.ipynb)

[Hyperparameter Tuning Results](docs/hyperparameter_tuning_results.md)

### Evaluation Note

These results represent development model-selection
performance. Independent holdout evaluation is
reserved for Day 8.
<!-- DAY7_END -->

<!-- DAY8_START -->
## Day 8 ? Final Model Evaluation and Explainability

The selected regression model was evaluated on
292 independent holdout observations.

### Final Holdout Performance

| Metric | Result |
|---|---:|
| Model | Tuned CatBoost Regressor |
| MAE | $14,797.97 |
| RMSE | $27,310.59 |
| RMSLE | 0.1307 |
| R? | 0.9028 |
| MAPE | 8.71% |

### Model Explainability

- Permutation importance for 79 original predictors.
- Individual prediction sensitivity analysis.
- Residual and prediction error diagnostics.
- Property price segment evaluation.

### Deployment Preparation

| Item | Count |
|---|---:|
| Development observations | 1168 |
| Independent holdout observations | 292 |
| Deployment training observations | 1460 |
| Competition predictions | 1459 |
| Original predictors | 79 |

### Key Visualizations

![Holdout Predictions](images/82_holdout_actual_vs_predicted.png)

![Residual Analysis](images/84_holdout_residual_scatter.png)

![Feature Importance](images/90_permutation_feature_importance.png)

![Local Explanation](images/91_local_prediction_explanation.png)

### Documentation

[Day 8 Notebook](notebooks/08_final_model_evaluation.ipynb)

[Final Model Evaluation](docs/final_model_evaluation.md)

[Model Card](docs/model_card.md)

### Evaluation Note

The reported holdout metrics describe the selected
model trained on the development dataset.

The final deployment configuration was subsequently
refitted using all 1,460 labeled observations.
<!-- DAY8_END -->

---

## Day 9 – Streamlit Application and Cloud Deployment

### Live Application

[Launch House Price Prediction Application](https://sanketh-house-price-prediction.streamlit.app/)

The House Price Prediction machine learning model has been deployed
as an interactive web application using Streamlit Community Cloud.

The application provides a user-friendly interface for estimating
residential property prices using the trained regression model.

### Application Features

- Individual house price prediction.
- Batch house price prediction using CSV files.
- Dynamic inputs for all 79 original predictors.
- Basic and advanced property settings.
- Automated data preprocessing.
- Independent holdout model performance metrics.
- Model explainability and feature importance visualizations.
- Downloadable prediction results.
- Input validation and error handling.
- Cloud-based application accessibility.

### Application Pages

| Page | Description |
|---|---|
| Home | Project overview and application introduction |
| Price Prediction | Predict the price of an individual property |
| Batch Prediction | Generate predictions for multiple properties |
| Model Performance | View regression evaluation metrics |
| Model Explainability | Understand important prediction features |
| About | Project information and methodology |

### Deployment Information

| Attribute | Value |
|---|---|
| Project | House Price Prediction |
| Machine Learning Task | Supervised Regression |
| Programming Language | Python |
| Framework | Streamlit |
| Platform | Streamlit Community Cloud |
| Model | Final selected regression model |
| Input Features | 79 |
| Application Pages | 6 |
| Prediction Types | Individual and Batch |
| Model Storage | Serialized deployment artifact |
| Deployment Branch | main |
| Application Entry Point | app/app.py |
| Automated Tests | Passed |
| Cloud Deployment | Recorded as successful |
| Deployment Date | December 14, 2026 |

### Application Architecture

```text
User Input / CSV Upload
          |
          v
Streamlit Application
          |
          v
Input Validation
          |
          v
Data Preprocessing
          |
          v
Trained Regression Model
          |
          v
House Price Prediction
          |
          v
Results and CSV Download
```

### Application Screenshots

#### 1. Application Home

![Application Home](images/94_application_home.png)

#### 2. House Price Prediction

![Price Prediction](images/96_application_prediction_result.png)

#### 3. Model Performance

![Model Performance](images/98_application_model_performance.png)

#### 4. Model Explainability

![Model Explainability](images/99_application_explainability.png)

#### 5. Streamlit Cloud Deployment

![Cloud Deployment](images/101_streamlit_cloud_deployment.png)

### Run the Application Locally

Clone the repository:

```bash
git clone https://github.com/Sankethks27/house-price-prediction.git
```

Navigate to the project directory:

```bash
cd house-price-prediction
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install -r app/requirements.txt
```

Launch the Streamlit application:

```bash
python -m streamlit run app/app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

### Automated Testing

Install the testing dependency:

```bash
python -m pip install pytest
```

Execute the automated tests:

```bash
python -m pytest -v tests
```

The testing process helps ensure the reliability of the
application, prediction pipeline and input validation modules.

### Deployment Documentation

| File | Description |
|---|---|
| notebooks/09_application_deployment.ipynb | Application deployment notebook |
| app/app.py | Main Streamlit application |
| app/utils.py | Reusable application utilities |
| app/requirements.txt | Cloud deployment dependencies |
| src/input_validation.py | Property input validation |
| src/prediction.py | Reusable prediction functions |
| reports/day9_import_validation.csv | Import validation results |
| reports/day9_application_acceptance.csv | Manual acceptance testing results |
| reports/day9_deployment_summary.json | Deployment validation summary |
| reports/day9_cloud_deployment.json | Cloud deployment evidence |

### Skills Demonstrated

- End-to-end machine learning deployment
- Streamlit application development
- Regression model integration
- Model serialization and deserialization
- Reusable Python modules
- Input validation and exception handling
- Automated software testing
- Dependency management
- Git and GitHub version control
- Cloud deployment
- Technical documentation

### Day 9 Summary

Day 9 focused on transforming the trained machine learning
model into an interactive house price prediction application.

The application integrates data preprocessing, regression
prediction, model evaluation and explainability into a
single interface.

The project demonstrates the transition from machine learning
experimentation to a cloud-deployed application.

---

---

## Day 10 – Final Project Documentation and Completion

### Project Deliverables

- End-to-end machine learning workflow
- Documented Jupyter notebooks
- Reusable Python source modules
- Trained regression model
- Independent holdout evaluation
- Model explainability visualizations
- Interactive Streamlit application
- Individual and batch predictions
- Automated testing
- Cloud deployment
- Professional technical documentation

### Project Documentation

| Document | Description |
|---|---|
| [Executive Summary](docs/executive_summary.md) | Business problem, solution and value |
| [Model Card](docs/model_card.md) | Model information and responsible use |
| [User Guide](docs/user_guide.md) | Application usage instructions |
| [Project Limitations](docs/project_limitations.md) | Limitations and future improvements |
| [Interview Preparation](docs/interview_preparation.md) | Technical interview questions |
| [Release Notes](docs/release_notes.md) | Project release information |

### Final Technical Validation

![Final Validation](images/102_final_project_validation.png)

### Project Deliverables Overview

![Project Deliverables](images/103_final_project_deliverables.png)

### Final Model Performance

The actual independent holdout evaluation results are
available in:

[Final Model Performance](reports/158_final_model_performance.csv)

### Live Application

[Launch House Price Prediction](https://sanketh-house-price-prediction.streamlit.app/)

### Skills Demonstrated

Python, Pandas, NumPy, Exploratory Data Analysis,
Feature Engineering, Regression, Scikit-learn,
Hyperparameter Optimization, Model Evaluation,
Model Explainability, Streamlit, Pytest, Git,
GitHub and Cloud Deployment.

### Author

Sanketh

### Disclaimer

This project is intended for educational and portfolio
demonstration purposes. Predictions should not replace
professional property valuations.

---