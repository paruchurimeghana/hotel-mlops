# Model Comparison

| Model | Size MB | Train time s | Predict ms | Train acc % | Val acc % | Gap % | Eligible | Status |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.006 | 0.8026 | 5.5719 | 79.59 | 79.54 | 0.05 | Yes | eligible_but_below_accuracy_tolerance |
| KNN | 3.1469 | 0.3651 | 9.7329 | 82.12 | 80.52 | 1.6 | Yes | eligible_but_below_accuracy_tolerance |
| Decision Tree | 0.0381 | 0.8683 | 5.4881 | 83.66 | 82.32 | 1.35 | Yes | eligible_but_below_accuracy_tolerance |
| Gaussian NB | 0.0074 | 0.4078 | 5.608 | 63.39 | 63.32 | 0.08 | Yes | eligible_but_below_accuracy_tolerance |
| Random Forest | 13.9921 | 6.1534 | 17.1431 | 85.79 | 83.53 | 2.26 | Yes | finalist_runner_up |
| Hist Gradient Boosting | 0.2436 | 4.6493 | 8.0799 | 85.69 | 83.97 | 1.72 | Yes | champion |

**Champion:** Hist Gradient Boosting
