# Evaluation

Written by `assignment/report_evaluation.py`.

RMSE: root mean square error, in days. MAE: mean absolute error. Median error: median absolute error. Bias: mean of prediction − target. Intervals are 95% bootstrap intervals over women (10,000 resamples). A method beats the reference when the interval of the difference is entirely below 0.

## 1. Clean data (scenario A)

134 women. Each woman's last cycle is predicted from all her earlier cycles.

| Method | RMSE (days) | 95% interval | Difference from the mean | 95% interval | Verdict | MAE | Median error | Bias | Within 1 / 2 / 3 days |
| --- | ---: | --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| Mean of her history (baseline) | 3.17 | [2.47, 3.97] |  |  | reference | 2.24 | 1.72 | +0.03 | 34% / 59% / 72% |
| Median of her history | 3.15 | [2.44, 3.98] | -0.02 | [-0.18, 0.12] | no detectable difference | 2.21 | 2.00 | -0.13 | 42% / 65% / 80% |
| Population mean (same for everyone) | 3.96 | [2.93, 5.18] | +0.78 | [0.10, 1.41] | worse than the reference | 2.70 | 2.26 | -0.08 | 22% / 46% / 68% |
| Model, next start assumed logged | 3.18 | [2.38, 4.14] | +0.00 | [-0.29, 0.29] | no detectable difference | 2.12 | 1.50 | +0.03 | 39% / 61% / 75% |
| Model, missed log possible | 3.18 | [2.38, 4.14] | +0.00 | [-0.29, 0.29] | no detectable difference | 2.12 | 1.51 | +0.04 | 39% / 61% / 75% |

Cross-check: the model with the next start assumed logged differs from the exact formula (κ + sum of lengths) / (γ + number of cycles) by 0.005 day on average, 0.044 at most.

### By number of history cycles

| History cycles | Women | RMSE mean | RMSE model (logged) | Difference | 95% interval | Verdict |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 2 to 5 | 28 | 3.58 | 3.29 | -0.29 | [-0.81, 0.45] | no detectable difference |
| 6 to 11 | 51 | 3.75 | 3.94 | +0.19 | [-0.34, 0.61] | no detectable difference |
| 12 or more | 55 | 2.23 | 2.17 | -0.06 | [-0.27, 0.17] | no detectable difference |

### By regularity of the history

Median CLD: median absolute difference between consecutive cycles of the history.

| Median CLD (days) | Women | RMSE mean | RMSE model (logged) | Median error, mean | Median error, model |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 to 1 | 38 | 3.02 | 2.74 | 1.21 | 0.87 |
| 1.5 to 2 | 44 | 2.47 | 2.39 | 1.55 | 1.17 |
| 2.5 to 3 | 21 | 2.23 | 1.91 | 1.91 | 1.72 |
| more than 3 | 31 | 4.51 | 4.89 | 3.00 | 2.77 |

## 2. Data with simulated missed logs (scenarios B and C)

20 simulated datasets per row. RMSE is computed on all women of the 20 datasets together.
The interval comes from resampling women, each with her 20 rows.

### Scenario B, variant `history_only`

2,666 predictions (133.3 women per dataset). 47% of histories contain a missed log; 0% of targets do.

| Method | RMSE (days) | 95% interval | Difference from the mean | 95% interval | Verdict | MAE | Median error | Bias | Within 1 / 2 / 3 days |
| --- | ---: | --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| Mean of her history (baseline) | 5.58 | [5.13, 6.04] |  |  | reference | 4.00 | 3.00 | +2.56 | 20% / 38% / 52% |
| Median of her history | 4.23 | [3.64, 4.87] | -1.35 | [-1.69, -1.01] | beats the reference | 2.58 | 2.00 | +0.57 | 41% / 61% / 77% |
| Population mean (same for everyone) | 4.56 | [3.86, 5.44] | -1.02 | [-1.69, -0.28] | beats the reference | 3.73 | 3.62 | +2.25 | 12% / 26% / 39% |
| Model, next start assumed logged | 3.18 | [2.39, 4.15] | -2.40 | [-3.08, -1.65] | beats the reference | 2.12 | 1.51 | +0.02 | 39% / 61% / 75% |
| Model, missed log possible | 3.89 | [3.35, 4.55] | -1.69 | [-2.09, -1.25] | beats the reference | 3.16 | 2.75 | +2.16 | 14% / 32% / 56% |

Dataset by dataset: RMSE of the mean 5.56 ± 0.50, model (logged) 3.18 ± 0.03, model (missed possible) 3.89 ± 0.16. The model (logged) has the lower RMSE in 20 of 20 datasets, the model (missed possible) in 20 of 20.

Against the median: Model (logged) -1.05 days [-1.65, -0.49], beats the median.
Against the median: Model (missed possible) -0.34 days [-0.79, 0.09], no detectable difference.

### Scenario B, variant `anywhere`

2,649 predictions (132.4 women per dataset). 47% of histories contain a missed log; 8% of targets do.

| Method | RMSE (days) | 95% interval | Difference from the mean | 95% interval | Verdict | MAE | Median error | Bias | Within 1 / 2 / 3 days |
| --- | ---: | --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| Mean of her history (baseline) | 9.85 | [9.22, 10.46] |  |  | reference | 5.88 | 3.18 | -0.03 | 19% / 36% / 49% |
| Median of her history | 9.84 | [9.14, 10.52] | -0.01 | [-0.17, 0.15] | no detectable difference | 4.83 | 2.00 | -2.02 | 38% / 56% / 70% |
| Population mean (same for everyone) | 9.67 | [8.92, 10.44] | -0.18 | [-0.52, 0.21] | no detectable difference | 5.77 | 3.67 | -0.34 | 11% / 24% / 36% |
| Model, next start assumed logged | 9.66 | [8.89, 10.41] | -0.19 | [-0.47, 0.09] | no detectable difference | 4.48 | 1.69 | -2.56 | 36% / 56% / 69% |
| Model, missed log possible | 9.31 | [8.60, 10.00] | -0.54 | [-0.76, -0.33] | beats the reference | 5.23 | 2.93 | -0.42 | 13% / 29% / 52% |

Dataset by dataset: RMSE of the mean 9.80 ± 1.00, model (logged) 9.59 ± 1.19, model (missed possible) 9.25 ± 1.09. The model (logged) has the lower RMSE in 14 of 20 datasets, the model (missed possible) in 19 of 20.

Against the median: Model (logged) -0.18 days [-0.39, 0.03], no detectable difference.
Against the median: Model (missed possible) -0.53 days [-0.71, -0.35], beats the median.

### Scenario C, variant `history_only`

2,626 predictions (131.3 women per dataset). 68% of histories contain a missed log; 0% of targets do.

| Method | RMSE (days) | 95% interval | Difference from the mean | 95% interval | Verdict | MAE | Median error | Bias | Within 1 / 2 / 3 days |
| --- | ---: | --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| Mean of her history (baseline) | 8.69 | [8.23, 9.16] |  |  | reference | 6.32 | 4.55 | +5.35 | 13% / 25% / 36% |
| Median of her history | 7.28 | [6.64, 7.97] | -1.41 | [-1.80, -1.00] | beats the reference | 3.84 | 2.00 | +2.13 | 38% / 55% / 70% |
| Population mean (same for everyone) | 6.06 | [5.56, 6.64] | -2.63 | [-3.25, -1.99] | beats the reference | 5.44 | 5.66 | +4.59 | 4% / 12% / 19% |
| Model, next start assumed logged | 3.21 | [2.41, 4.17] | -5.49 | [-6.40, -4.50] | beats the reference | 2.14 | 1.55 | -0.02 | 39% / 61% / 75% |
| Model, missed log possible | 5.20 | [4.78, 5.67] | -3.49 | [-3.95, -3.02] | beats the reference | 4.61 | 4.43 | +4.02 | 6% / 15% / 25% |

Dataset by dataset: RMSE of the mean 8.66 ± 0.77, model (logged) 3.20 ± 0.14, model (missed possible) 5.20 ± 0.22. The model (logged) has the lower RMSE in 20 of 20 datasets, the model (missed possible) in 20 of 20.

Against the median: Model (logged) -4.08 days [-5.03, -3.15], beats the median.
Against the median: Model (missed possible) -2.08 days [-2.73, -1.45], beats the median.

### Scenario C, variant `anywhere`

2,585 predictions (129.2 women per dataset). 67% of histories contain a missed log; 17% of targets do.

| Method | RMSE (days) | 95% interval | Difference from the mean | 95% interval | Verdict | MAE | Median error | Bias | Within 1 / 2 / 3 days |
| --- | ---: | --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| Mean of her history (baseline) | 14.03 | [13.37, 14.67] |  |  | reference | 9.42 | 5.46 | -0.31 | 11% / 22% / 32% |
| Median of her history | 14.70 | [13.92, 15.44] | +0.67 | [0.43, 0.91] | worse than the reference | 8.06 | 3.00 | -3.52 | 34% / 47% / 59% |
| Population mean (same for everyone) | 13.83 | [13.05, 14.62] | -0.20 | [-0.61, 0.22] | no detectable difference | 9.34 | 5.93 | -1.11 | 4% / 11% / 17% |
| Model, next start assumed logged | 14.68 | [13.79, 15.56] | +0.65 | [0.19, 1.09] | worse than the reference | 7.40 | 1.94 | -5.63 | 33% / 51% / 63% |
| Model, missed log possible | 13.58 | [12.83, 14.33] | -0.45 | [-0.78, -0.13] | beats the reference | 8.70 | 4.88 | -1.65 | 5% / 12% / 22% |

Dataset by dataset: RMSE of the mean 13.97 ± 1.33, model (logged) 14.62 ± 1.30, model (missed possible) 13.54 ± 1.14. The model (logged) has the lower RMSE in 5 of 20 datasets, the model (missed possible) in 14 of 20.

Against the median: Model (logged) -0.02 days [-0.38, 0.33], no detectable difference.
Against the median: Model (missed possible) -1.11 days [-1.41, -0.83], beats the median.

## 3. Where the differences come from

### Does her history contain a missed log? (variant `history_only`, targets are single biological cycles)

| Scenario | History contains a missed log | Predictions | RMSE mean | RMSE median | RMSE model (logged) | Model − mean | 95% interval | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| B | no | 1,408 | 3.37 | 3.34 | 3.37 | -0.00 | [-0.35, 0.33] | no detectable difference |
| B | yes | 1,258 | 7.30 | 5.04 | 2.96 | -4.34 | [-5.26, -3.32] | beats the reference |
| C | no | 847 | 3.37 | 3.34 | 3.26 | -0.11 | [-0.49, 0.27] | no detectable difference |
| C | yes | 1,779 | 10.30 | 8.55 | 3.18 | -7.12 | [-8.24, -5.93] | beats the reference |

### Does the target contain a missed log? (variant `anywhere`)

| Scenario | Target contains a missed log | Predictions | RMSE mean | RMSE model (logged) | RMSE model (missed possible) |
| --- | --- | ---: | ---: | ---: | ---: |
| B | no | 2,431 | 5.48 | 3.21 | 3.87 |
| B | yes | 218 | 29.07 | 31.93 | 29.78 |
| C | no | 2,154 | 8.19 | 3.19 | 5.11 |
| C | yes | 431 | 29.07 | 35.24 | 31.24 |

## 4. Other designs on the clean data

### Unseen women (5 folds)

The four numbers are fitted on the women of the other folds. 134 women predicted.

| Method | RMSE (days) | 95% interval | Difference from the mean | 95% interval | Verdict | MAE | Median error | Bias | Within 1 / 2 / 3 days |
| --- | ---: | --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| Mean of her history (baseline) | 3.17 | [2.47, 3.97] |  |  | reference | 2.24 | 1.72 | +0.03 | 34% / 59% / 72% |
| Median of her history | 3.15 | [2.44, 3.98] | -0.02 | [-0.18, 0.12] | no detectable difference | 2.21 | 2.00 | -0.13 | 42% / 65% / 80% |
| Model, next start assumed logged | 3.19 | [2.39, 4.15] | +0.01 | [-0.29, 0.29] | no detectable difference | 2.14 | 1.52 | +0.02 | 39% / 62% / 75% |
| Model, missed log possible | 3.18 | [2.39, 4.14] | +0.01 | [-0.29, 0.29] | no detectable difference | 2.14 | 1.51 | +0.04 | 39% / 62% / 75% |

A woman's prediction changes by 0.07 day on average (0.26 at most) when she is left out of the fit.

- fold 0: fitted on 107 other women, 1750 epochs
- fold 1: fitted on 107 other women, 2000 epochs
- fold 2: fitted on 107 other women, 1750 epochs
- fold 3: fitted on 107 other women, 1250 epochs
- fold 4: fitted on 108 other women, 1500 epochs

### The paper's design: 10 history cycles and 1 target

**Fitted with the authors' `fit()` exactly as configured.** 94 women. authors' fit(), stopped after 15 epochs; mean cycle 29.21, spread between women 5.28, missed-log probability 0.0692.

| Method | RMSE (days) | 95% interval | Difference from the mean | 95% interval | Verdict | MAE | Median error | Bias | Within 1 / 2 / 3 days |
| --- | ---: | --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| Mean of her history (baseline) | 3.11 | [2.29, 4.11] |  |  | reference | 2.16 | 1.50 | +0.31 | 31% / 62% / 76% |
| Median of her history | 3.08 | [2.22, 4.15] | -0.03 | [-0.23, 0.12] | no detectable difference | 2.08 | 1.50 | +0.11 | 44% / 66% / 80% |
| Model, next start assumed logged | 3.11 | [2.25, 4.17] | -0.00 | [-0.14, 0.11] | no detectable difference | 2.11 | 1.41 | +0.25 | 38% / 62% / 76% |
| Model, missed log possible | 3.53 | [2.81, 4.39] | +0.42 | [0.18, 0.69] | worse than the reference | 2.64 | 2.05 | +1.70 | 26% / 49% / 66% |

**Fitted with our fit.** 94 women. our fit, 1750 epochs; mean cycle 29.38, spread between women 2.43, missed-log probability 0.0004.

| Method | RMSE (days) | 95% interval | Difference from the mean | 95% interval | Verdict | MAE | Median error | Bias | Within 1 / 2 / 3 days |
| --- | ---: | --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| Mean of her history (baseline) | 3.11 | [2.29, 4.11] |  |  | reference | 2.16 | 1.50 | +0.31 | 31% / 62% / 76% |
| Median of her history | 3.08 | [2.22, 4.15] | -0.03 | [-0.23, 0.12] | no detectable difference | 2.08 | 1.50 | +0.11 | 44% / 66% / 80% |
| Model, next start assumed logged | 3.20 | [2.18, 4.44] | +0.09 | [-0.27, 0.40] | no detectable difference | 2.06 | 1.49 | +0.31 | 44% / 63% / 77% |
| Model, missed log possible | 3.20 | [2.18, 4.44] | +0.09 | [-0.26, 0.40] | no detectable difference | 2.06 | 1.50 | +0.32 | 44% / 63% / 76% |

### Shortened histories

Same women, same targets, same fitted numbers. Only the number of history cycles given to each method changes.

| History cycles given | Women | RMSE mean | RMSE median | RMSE model (logged) | Model − mean | 95% interval | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 94 | 4.58 | 4.58 | 3.93 | -0.66 | [-1.82, 0.30] | no detectable difference |
| 2 | 94 | 4.03 | 4.03 | 3.73 | -0.30 | [-1.36, 0.61] | no detectable difference |
| 3 | 94 | 3.66 | 3.70 | 3.60 | -0.06 | [-0.91, 0.61] | no detectable difference |
| 5 | 94 | 3.41 | 3.42 | 3.45 | +0.04 | [-0.56, 0.53] | no detectable difference |
| 10 | 94 | 3.11 | 3.08 | 3.21 | +0.10 | [-0.27, 0.43] | no detectable difference |

## 5. Prediction intervals of the model

The model gives a probability to every length. An 80% interval should contain the target 80% of the time.

| Data | Version of the model | 50% interval: targets inside | width (days) | 80% interval: targets inside | width (days) | 95% interval: targets inside | width (days) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | next start assumed logged | 88% | 7.5 | 98% | 14.3 | 99% | 21.8 |
| A | missed log possible | 88% | 7.5 | 98% | 14.3 | 99% | 21.9 |
| B, history_only | next start assumed logged | 88% | 7.5 | 98% | 14.3 | 99% | 21.9 |
| B, history_only | missed log possible | 89% | 8.4 | 99% | 18.2 | 100% | 42.8 |
| B, anywhere | next start assumed logged | 81% | 7.6 | 90% | 14.3 | 91% | 21.9 |
| B, anywhere | missed log possible | 82% | 8.4 | 91% | 18.2 | 98% | 42.8 |
| C, history_only | next start assumed logged | 88% | 7.6 | 98% | 14.3 | 99% | 21.9 |
| C, history_only | missed log possible | 91% | 9.5 | 100% | 29.0 | 100% | 49.1 |
| C, anywhere | next start assumed logged | 74% | 7.6 | 82% | 14.3 | 83% | 21.9 |
| C, anywhere | missed log possible | 75% | 9.4 | 86% | 28.7 | 97% | 49.0 |

## 6. Day by day

On day t the period has not started for t days. Only the women whose target is longer than t are still counted.
The model updates its prediction. "Mean, static" keeps the day-0 prediction, as the baselines of the paper do.
"Mean, updated" never predicts a day that has already passed: it predicts max(mean, t + 1).

### Clean data (scenario A)

| Day | Predictions still counted | Mean, static | Mean, updated | Model (logged) | Model (missed possible) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 134 | 3.17 | 3.17 | 3.18 | 3.18 |
| 14 | 134 | 3.17 | 3.17 | 3.18 | 3.18 |
| 21 | 134 | 3.17 | 3.17 | 3.36 | 3.36 |
| 28 | 65 | 3.67 | 3.31 | 4.00 | 4.01 |
| 30 | 35 | 4.59 | 3.85 | 4.14 | 4.14 |
| 35 | 9 | 7.76 | 6.17 | 5.07 | 5.07 |
| 40 | 2 | 12.59 | 9.22 | 7.19 | 7.16 |

### Scenario B, variant `anywhere` (20 datasets together)

| Day | Predictions still counted | Mean, static | Mean, updated | Model (logged) | Model (missed possible) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2,649 | 9.85 | 9.85 | 9.66 | 9.31 |
| 14 | 2,649 | 9.85 | 9.85 | 9.65 | 9.31 |
| 21 | 2,649 | 9.85 | 9.85 | 9.50 | 9.36 |
| 28 | 1,400 | 12.57 | 12.41 | 11.71 | 11.39 |
| 30 | 856 | 15.48 | 14.97 | 14.05 | 12.86 |
| 35 | 383 | 22.43 | 19.40 | 17.90 | 13.68 |
| 40 | 256 | 27.14 | 19.61 | 18.10 | 10.33 |

### Scenario C, variant `anywhere` (20 datasets together)

| Day | Predictions still counted | Mean, static | Mean, updated | Model (logged) | Model (missed possible) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2,585 | 14.03 | 14.03 | 14.68 | 13.58 |
| 14 | 2,585 | 14.03 | 14.03 | 14.67 | 13.58 |
| 21 | 2,585 | 14.03 | 14.03 | 14.39 | 13.52 |
| 28 | 1,477 | 17.08 | 16.95 | 17.28 | 15.55 |
| 30 | 990 | 19.96 | 19.57 | 20.11 | 16.80 |
| 35 | 568 | 25.60 | 23.40 | 23.25 | 15.61 |
| 40 | 463 | 28.16 | 22.73 | 21.91 | 11.88 |

