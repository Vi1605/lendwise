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
