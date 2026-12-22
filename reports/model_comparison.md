# Model Comparison

| Model | Size MB | Train time s | Predict ms | Train acc % | Val acc % | Gap % | Eligible | Status |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.006 | 1.3907 | 3.4876 | 79.59 | 79.54 | 0.05 | Yes | eligible_but_below_accuracy_tolerance |
| KNN | 3.3035 | 0.2726 | 6.3582 | 82.12 | 80.52 | 1.6 | Yes | eligible_but_below_accuracy_tolerance |
| Decision Tree | 0.0385 | 0.5467 | 3.4386 | 83.66 | 82.32 | 1.35 | Yes | eligible_but_below_accuracy_tolerance |
| Gaussian NB | 0.0075 | 0.2883 | 3.4931 | 63.39 | 63.32 | 0.08 | Yes | eligible_but_below_accuracy_tolerance |
| Random Forest | 14.1929 | 2.6954 | 9.958 | 85.79 | 83.53 | 2.26 | Yes | finalist_runner_up |
| Hist Gradient Boosting | 0.2499 | 3.6159 | 5.0179 | 85.69 | 83.97 | 1.72 | Yes | champion |

**Champion:** Hist Gradient Boosting
