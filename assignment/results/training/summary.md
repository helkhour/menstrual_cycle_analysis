# Training runs

Written by `assignment/report_training.py` from `fits.csv`.

## 1. Clean data (scenario A)

134 women, 1476 history cycles, 1750 epochs. Fitted values are the average of the last 250 epochs.

| Number | Start value | Fitted value |
| --- | ---: | ---: |
| κ | 30 | 158.3 |
| γ | 1 | 5.39 |
| α | 2 | 0.138 |
| β | 20 | 367 |
| Mean cycle length κ/γ (days) | 30.00 | 29.38 |
| Spread between women √κ/γ (days) | 5.48 | 2.33 |
| Mean missed-log probability α/(α+β) | 0.0909 | 0.0004 |

## 2. Data with simulated missed logs (scenarios B and C)

One fit per dataset. Values are mean ± standard deviation over the 20 seeds.

| Scenario | Variant | Women kept | Cycles over 90 days removed | Mean cycle (days) | Spread between women (days) | Fitted missed-log probability | True share of history cycles with a missed log | Epochs (median) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B | anywhere | 132.4 | 5.8 | 29.35 ± 0.04 | 2.35 ± 0.06 | 0.073 ± 0.007 | 0.075 ± 0.007 | 1500 |
| B | history_only | 133.3 | 5.2 | 29.36 ± 0.03 | 2.33 ± 0.05 | 0.074 ± 0.007 | 0.076 ± 0.007 | 1500 |
| C | anywhere | 129.2 | 25.6 | 29.33 ± 0.07 | 2.30 ± 0.11 | 0.137 ± 0.010 | 0.143 ± 0.011 | 1500 |
| C | history_only | 131.3 | 23.3 | 29.32 ± 0.06 | 2.28 ± 0.09 | 0.139 ± 0.009 | 0.145 ± 0.010 | 1500 |

## 3. Same fit repeated with other random draws

Five runs per dataset (the main fit and four repeats). Values are lowest to highest.
"Averaged" is the average over the last 250 epochs, which is what the fits keep. "Last epoch" is shown for comparison.

| Dataset | Mean cycle, averaged (days) | Mean cycle, last epoch (days) | Spread between women, averaged (days) | Spread between women, last epoch (days) | Missed-log probability, averaged | Epochs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A / history_only / seed 0 | 29.36 to 29.38 | 29.14 to 29.65 | 2.30 to 2.38 | 2.29 to 2.37 | 0.0003 to 0.0005 | 1500 to 2000 |
| B / anywhere / seed 0 | 29.38 to 29.40 | 29.31 to 29.71 | 2.31 to 2.46 | 2.29 to 2.43 | 0.0769 to 0.0772 | 1250 to 1750 |
| B / history_only / seed 0 | 29.38 to 29.39 | 29.42 to 29.65 | 2.30 to 2.46 | 2.28 to 2.43 | 0.0769 to 0.0771 | 1250 to 1750 |
| C / anywhere / seed 0 | 29.38 to 29.41 | 29.30 to 29.62 | 2.31 to 2.44 | 2.29 to 2.40 | 0.1198 to 0.1201 | 1250 to 1750 |
| C / history_only / seed 0 | 29.38 to 29.40 | 29.31 to 29.64 | 2.32 to 2.37 | 2.30 to 2.35 | 0.1237 to 0.1241 | 1500 to 1500 |

Largest difference of mean cycle length between two runs on the same dataset: 0.03 day with the average, 0.51 day with the last epoch.

## 4. One setting changed at a time

Three datasets: A, B and C (variant `history_only`, seed 0). The first row of each block is the main fit.

| Dataset | Setting | Epochs | Mean cycle (days) | Spread between women (days) | Missed-log probability |
| --- | --- | ---: | ---: | ---: | ---: |
| A | main fit (repository settings, convergence rule on fixed draws) | 1750 | 29.38 | 2.33 | 0.0004 |
| A | the authors' stopping rule, 5 runs (lowest to highest) | 5 to 29 | 28.95 to 29.85 | 5.22 to 5.32 | 0.0542 to 0.0830 |
| A | no stopping rule, 1000 epochs | 1000 | 29.16 | 2.53 | 0.0009 |
| A | start values of the paper (180, 6, 2, 20) | 1500 | 29.37 | 2.24 | 0.0005 |
| A | start values (60, 2, 0.01, 0.1) | 1500 | 29.37 | 2.33 | 0.0004 |
| A | start values (60, 2, 1, 1) | 2000 | 29.38 | 2.29 | 0.0009 |
| A | 2000 draws per step instead of 500 | 1500 | 29.36 | 2.27 | 0.0005 |
| A | up to 100 missed starts per cycle instead of 10 | 1750 | 29.38 | 2.33 | 0.0004 |
| A | the paper's settings (its start values, 100 missed starts, 1000 draws) | 1250 | 29.37 | 2.24 | 0.0007 |
| B | main fit (repository settings, convergence rule on fixed draws) | 1500 | 29.38 | 2.38 | 0.0770 |
| B | the authors' stopping rule, 5 runs (lowest to highest) | 3 to 13 | 29.44 to 30.01 | 5.29 to 5.44 | 0.0756 to 0.0861 |
| B | no stopping rule, 1000 epochs | 1000 | 29.45 | 2.54 | 0.0767 |
| B | start values of the paper (180, 6, 2, 20) | 500 | 29.37 | 2.21 | 0.0770 |
| B | start values (60, 2, 0.01, 0.1) | 2250 | 29.37 | 2.29 | 0.0771 |
| B | start values (60, 2, 1, 1) | 2000 | 29.38 | 2.26 | 0.0770 |
| B | 2000 draws per step instead of 500 | 1000 | 29.39 | 2.34 | 0.0768 |
| B | up to 100 missed starts per cycle instead of 10 | 1500 | 29.38 | 2.38 | 0.0770 |
| B | recorded cycles over 90 days kept | 1500 | 29.40 | 2.36 | 0.0813 |
| B | the paper's settings (its start values, 100 missed starts, 1000 draws) | 500 | 29.37 | 2.21 | 0.0769 |
| C | main fit (repository settings, convergence rule on fixed draws) | 1500 | 29.38 | 2.35 | 0.1239 |
| C | the authors' stopping rule, 5 runs (lowest to highest) | 3 to 15 | 29.05 to 30.00 | 5.27 to 5.40 | 0.0960 to 0.1168 |
| C | no stopping rule, 1000 epochs | 1000 | 29.37 | 2.50 | 0.1239 |
| C | start values of the paper (180, 6, 2, 20) | 750 | 29.37 | 2.19 | 0.1244 |
| C | start values (60, 2, 0.01, 0.1) | 3000 | 29.37 | 2.21 | 0.1251 |
| C | start values (60, 2, 1, 1) | 1500 | 29.37 | 2.30 | 0.1252 |
| C | 2000 draws per step instead of 500 | 1250 | 29.37 | 2.26 | 0.1239 |
| C | up to 100 missed starts per cycle instead of 10 | 1500 | 29.38 | 2.35 | 0.1239 |
| C | recorded cycles over 90 days kept | 1250 | 29.42 | 2.43 | 0.1599 |
