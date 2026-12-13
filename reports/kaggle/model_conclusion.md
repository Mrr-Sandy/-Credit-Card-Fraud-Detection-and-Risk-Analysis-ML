# Kaggle dataset: model comparison

Data: 283,726 payments after removing 1,081 duplicate rows, 473 of them fraud (0.167%).
Test set: 56,746 payments with 95 fraud, never seen in training.

| Model | Metrics won | Mean rank | F1 | F1 range (95%) | Caught | Missed | False alarms |
|---|---|---|---|---|---|---|---|
| Random Forest | 5 of 7 | 1.57 | 0.793 | 0.730 to 0.854 | 71 | 24 | 13 |
| Logistic Regression | 2 of 7 | 2.14 | 0.103 | 0.083 to 0.125 | 83 | 12 | 1431 |
| Decision Tree | 0 of 7 | 2.29 | 0.234 | 0.190 to 0.276 | 74 | 21 | 463 |

**Leader by majority: Random Forest.** It wins 5 of 7 metrics.

- Random Forest wins: Precision, F1, ROC-AUC, PR-AUC, MCC.
- Logistic Regression wins: Recall, Balanced accuracy.
- Decision Tree wins: none.

## Reading the numbers

Fraud is under 0.2% of payments here, so accuracy would be above 99.8% even for a model that never flags anything. Precision, recall, PR-AUC and MCC are the numbers that matter.

All models use a 0.5 cut-off. A lower cut-off catches more fraud and raises more false alarms.
