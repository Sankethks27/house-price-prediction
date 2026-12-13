# Exploratory Data Analysis – Business Insights

## Project
House Price Prediction – End-to-End Regression

## Analysis Scope
- Development records: 1,168
- Numerical predictors: 34
- Categorical predictors: 45
- Internal holdout and competition test excluded.

## Key Business Insights

### 1. Property Prices

Median sale price is $165,000, compared with a mean of $181,442.

### 2. Target Distribution

Original skewness is 1.743; log-transformed skewness is 0.125.

### 3. Numerical Association

OverallQual has the strongest absolute Pearson association (0.786).

### 4. Categorical Association

Neighborhood has the highest descriptive correlation ratio (0.729).

### 5. Neighborhood

NridgHt has the highest eligible median price ($314,813).

### 6. Neighborhood

MeadowV has the lowest eligible median price ($89,500).

### 7. Property Quality

Overall quality Pearson correlation is 0.786.

### 8. Property Age

Property age Pearson correlation is -0.517.

### 9. Sales Timing

Month 6 has the highest observed count (206).

### 10. Outlier Investigation

48 target outliers and 1 unusual large-property candidates were flagged. No records removed.

## Feature Engineering Recommendations

- **TotalSF**: Combined floor area (Priority: High)
- **HouseAge**: Property age at sale (Priority: High)
- **YearsSinceRemodel**: Renovation recency (Priority: High)
- **TotalBathrooms**: Weighted bathroom count (Priority: High)
- **HasGarage**: Binary amenity indicator (Priority: Medium)
- **HasBasement**: Binary amenity indicator (Priority: Medium)
- **HasFireplace**: Binary amenity indicator (Priority: Medium)
- **HasPool**: Binary amenity indicator (Priority: Medium)
- **QualityAreaInteraction**: Quality and size interaction (Priority: High)
- **QualityEncoding**: Ordinal encoding (Priority: High)
- **SkewedNumericalFeatures**: Evaluate logarithmic transformations (Priority: High)
- **RareCategories**: Training-only category grouping (Priority: Medium)
- **LogSalePrice**: Evaluate log1p target transformation (Priority: High)

## Limitations
- Correlation does not establish causation.
- Imputation may affect descriptive relationships.
- Small groups require cautious interpretation.
- Historical observations do not guarantee future prices.
- Outlier candidates require further investigation.
- Feature recommendations require cross-validation.

## Next Stage
Day 4 – Advanced Feature Engineering.