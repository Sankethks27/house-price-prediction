# Data Cleaning and Preprocessing Strategy

## Project

House Price Prediction – End-to-End Regression
Machine Learning

## Dataset

Ames Housing Dataset

## Objective

Prepare validated property datasets for
exploratory analysis and regression modeling
while preserving original observations and
preventing data leakage.

## Dataset Partitioning

| Dataset | Records |
|---|---:|
| Development | 1,168 |
| Internal Holdout | 292 |
| Competition Test | 1,459 |

Random State: 42

Holdout Size: 20%

## Missing Value Treatment

### Structural Missing Values

Missing property amenities are represented
using explicit absence categories and zero
measurements where supported by property
characteristics.

### Numerical Missing Values

Remaining missing numerical values are
imputed using development dataset medians.

### Categorical Missing Values

Remaining missing categorical values are
imputed using development dataset modes.

### LotFrontage

Neighborhood-specific median imputation
is applied with a global development median
as the fallback.

## Data Type Correction

MSSubClass and MoSold are treated as
categorical variables.

The original 79 predictors are preserved.

| Feature Type | Count |
|---|---:|
| Numerical | 34 |
| Categorical | 45 |
| Total | 79 |

## Outlier Treatment

Potential outliers are identified using
the interquartile range method.

No observations are automatically removed.

## Data Leakage Prevention

- Development and holdout datasets are separated.
- Imputation statistics are fitted on development data.
- Competition data is not used to fit statistics.
- SalePrice is excluded from imputation calculations.
- Statistical preprocessing must be refitted
  within cross-validation training folds.
- The internal holdout is reserved for final evaluation.

## Processed Datasets

- development_structural.csv
- holdout_structural.csv
- competition_structural.csv
- development_clean.csv
- holdout_clean.csv
- competition_test_clean.csv

## Limitations

Median and mode imputation may reduce natural
feature variability.

Structural absence rules are based on the
available property measurements and may
require further investigation when related
features are inconsistent.

The final preprocessing strategy will be
evaluated during regression model development.

## Validation

The Day 2 notebook generates a comprehensive
data quality and validation report.

Refer to:

reports/41_day2_validation.csv