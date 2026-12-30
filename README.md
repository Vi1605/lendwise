# LendWise: Credit Default Risk

Predicts which loan applicants may have repayment difficulties, using the Kaggle Home Credit Default Risk data (not included here).

## Validation results

| Model | ROC AUC | PR AUC |
|---|---|---|
| Logistic regression | 0.745 | 0.227 |
| Gradient boosting | 0.755 | 0.242 |

![Calibration chart](reports/calibration.png)

At a 20% risk cut-off, 92% of applicants are approved and estimated profit is 9.5% higher than approving everyone. This assumes a 10% margin and a 50% loss, which are illustrative figures.

## Status

In progress. The test set has not been scored yet.

## Final Test Results

The selected gradient boosting model was evaluated on the untouched test dataset.

| Metric | Test Result |
|---|---|
| ROC AUC | 0.759 |
| PR AUC | 0.243 |
| Brier Score | 0.0678 |

The model performed similarly on validation and test data, suggesting reasonable generalisation.

These results are from a historical dataset and do not establish suitability for real-world lending decisions.

## Model Explainability

Permutation importance was used to identify the features most useful for predicting repayment difficulties.

The five most important features were:

1. EXT_SOURCE_3
2. EXT_SOURCE_2
3. EXT_SOURCE_1
4. AMT_GOODS_PRICE
5. AMT_CREDIT

The three external credit-related scores were the strongest predictors.

Loan amounts, employment history and applicant age also contributed to model predictions.

Feature importance measures predictive usefulness and does not establish causation.

The analysis was performed using a sample of 5,000 validation applications.

## Fairness Analysis

An exploratory fairness audit was conducted using the validation dataset and a hypothetical 20% predicted-risk approval cut-off.

| Measure | Group F | Group M |
|---|---|---|
| Applicants | 40,677 | 20,823 |
| Approval rate | 93.4% | 88.7% |
| Actual repayment difficulty rate | 7.0% | 10.1% |
| False negative rate | 74.0% | 65.7% |

The approval-rate difference was 4.7 percentage points.

The false negative rate was higher for Group F, indicating that a larger share of applicants who experienced repayment difficulties were classified as lower risk.

The XNA group contained only two applicants and was excluded from the main comparison.

These differences do not establish discrimination or fairness. Further investigation would be required before considering real-world deployment.

## Automated Testing

The project includes automated tests using pytest.

Tests verify:
- Dataset splitting and absence of overlap between splits.
- Matching feature and target lengths.
- Valid model probability outputs between 0 and 1.
- Predicted class probabilities sum to 1.

Run the tests with:

python -m pytest tests/ -v

Both tests passed successfully.

## Project Overview

LendWise is an end-to-end machine learning project that predicts the probability of repayment difficulties using historical loan application data.

The project demonstrates data exploration, preprocessing, predictive modelling, model evaluation, business decision analysis, explainability, fairness auditing and automated testing.

### Dataset

- Source: Kaggle Home Credit Default Risk
- Applications: 307,511
- Original features: 122 columns, including the target
- Target: Repayment difficulties (1) or no recorded difficulties (0)
- Train/validation/test split: 60% / 20% / 20%

### Technologies

- Python
- pandas
- scikit-learn
- matplotlib
- pytest
- Git and GitHub

### Key Findings

- Gradient boosting outperformed logistic regression on validation data.
- Final test ROC AUC: 0.759
- Final test PR AUC: 0.243
- Final test Brier score: 0.0678
- External credit-related scores were the strongest predictors.
- A hypothetical 20% risk cut-off approved approximately 92% of validation applicants.
- Exploratory fairness analysis identified differences in approval and error rates across groups.

### Limitations

- Historical dataset may not represent current lending conditions.
- Business profit assumptions are illustrative.
- Fairness analysis is exploratory and does not establish discrimination or fairness.
- The model is a portfolio demonstration and is not intended for real lending decisions.
