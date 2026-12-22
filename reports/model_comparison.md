# Model Comparison

| Model | Size MB | Train time s | Predict ms | Train acc % | Val acc % | Gap % | Eligible | Status |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.006 | 1.8434 | 7.1678 | 79.59 | 79.54 | 0.05 | Yes | eligible_but_below_accuracy_tolerance |
| KNN | 3.3035 | 0.5479 | 16.9796 | 82.12 | 80.52 | 1.6 | Yes | eligible_but_below_accuracy_tolerance |
| Decision Tree | 0.0385 | 1.0956 | 7.7834 | 83.66 | 82.32 | 1.35 | Yes | eligible_but_below_accuracy_tolerance |
| Gaussian NB | 0.0075 | 0.5729 | 8.6236 | 63.39 | 63.32 | 0.08 | Yes | eligible_but_below_accuracy_tolerance |
| Random Forest | 14.1929 | 9.7292 | 25.4283 | 85.79 | 83.53 | 2.26 | Yes | finalist_runner_up |
| Hist Gradient Boosting | 0.2499 | 9.6018 | 10.7138 | 85.69 | 83.97 | 1.72 | Yes | champion |

**Champion:** Hist Gradient Boosting
