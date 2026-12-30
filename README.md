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
