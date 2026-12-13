# Model comparison: conclusion

All 3 algorithms were scored on the same held-out test set with 7 metrics. The model that wins the most metrics leads.

| Model | Metrics won | Mean rank | F1 | F1 range (95%) |
|---|---|---|---|---|
| Random Forest | 7 of 7 | 1.00 | 0.860 | 0.781 to 0.923 |
| Decision Tree | 1 of 7 | 1.86 | 0.838 | 0.753 to 0.905 |
| Logistic Regression | 0 of 7 | 3.00 | 0.780 | 0.695 to 0.853 |

**Leader by majority: Random Forest.** It wins 7 of 7 metrics.

- Random Forest wins: Precision, Recall, F1, ROC-AUC, PR-AUC, MCC, Balanced accuracy.
- Decision Tree wins: Recall.
- Logistic Regression wins: none.

## How much to trust this

The F1 range of Random Forest overlaps with Logistic Regression and Decision Tree. With only 50 fraud cases in the test set, part of the gap can be luck, so the lead is a hint and not proof.

The final choice is yours. This script does not change the model used by the app.
