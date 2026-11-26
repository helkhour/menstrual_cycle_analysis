# Implementation details

The section numbers follow the data, training and evaluation in [my report](REPORT.md).

## 2. Preparing the data

### 2.1 Which data, and why

I considered several data sources.

First, I wanted to use the Clue dataset, which is the one used in the paper. It is not public. The paper says that researchers have to contact Clue and set up a data use agreement. A later Clue study gives a usual response time of 4 to 6 weeks. [Data availability statement](https://doi.org/10.1038/s44294-026-00142-x)

Then I looked for datasets online. I found several, but most of them seemed to be generated and not based on real data. For example, [this Kaggle dataset](https://www.kaggle.com/datasets/akshayas02/menstrual-cycle-data-with-factors-dataset) says in its description that it contains synthetic data for 100 users. The file that comes with the authors' repository (`data/cycle_length_data/cycle_lengths.npz`) is also simulated by their own code (5,000 people × 11 cycles), so I do not train on it.

For the sake of time, I chose to stick to a real dataset, to avoid having to check the generated ones by hand. It also keeps me close to the paper, which uses real data. I used the Fehring dataset: Fehring RJ, *Menstrual Cycle Data* (2012), Marquette University. The link, the download steps and the other datasets I looked at are in [`assignment/DATA.md`](assignment/DATA.md).

This file gives, for each woman, her cycle lengths in order. This is exactly the input of the model, so it was a good fit.

Here is the format of the data. The raw file has 1,665 rows and 80 columns, for 159 women. One row is one cycle of one woman. I only use four columns:

| `ClientID` | `CycleNumber` | `LengthofCycle` | `Age` |
| --- | ---: | ---: | ---: |
| nfp8122 | 1 | 29 | 36 |
| nfp8122 | 2 | 27 | |
| nfp8122 | 3 | 29 | |
| nfp8122 | 4 | 27 | |

The age is only filled on the first row of each woman. The other 76 columns (fertility signs, bleeding scores, demographics) are not used.

### 2.2 Cleaning

The data was simply transformed following these rules, applied in this order. The script is [`assignment/clean_data.py`](assignment/clean_data.py), with one function per rule (R1 to R6 in the script).

1. Keep only the woman's identifier, the cycle number, the cycle length and the age.
2. Remove the repeated rows. Four women appear twice in the file, so 16 rows are removed.
3. Order the cycles of each woman. If her cycle numbers have a break, keep only her most recent run of consecutive cycles, because a break could hide a pregnancy or a pause. No woman has a break in this file.
4. Remove the cycles longer than 90 days, as the paper does, and the cycles shorter than 10 days. There are none in this file: the cycles last between 18 and 54 days.
5. Keep the women with at least 3 cycles: two cycles of history and one cycle to predict. This removes 25 women and their 39 cycles.
6. Mark the last cycle of each woman as the target. Her earlier cycles are her history.

An example of the cleaned records is in [the report](REPORT.md#2-which-data-i-used).

### 2.3 The cleaned data

We end up with the following clean data: 134 women and 1,610 cycles. Values are n, or mean ± standard deviation, median.

| Summary statistic | Cleaned Fehring data | Paper, selected cohort (first 11 cycles) |
| --- | --- | --- |
| Total number of women | 134 | 186,106 |
| Total number of cycles | 1,610 | 2,047,166 |
| Number of cycles per woman | 12.01 ± 6.50, 12.00 | 11.00 ± 0.00, 11.00 |
| Cycle length, days | 29.27 ± 3.86, 28.50 | 30.71 ± 7.90, 29.00 |
| Age, years (114 women with a recorded age) | 31.23 ± 5.59, 31.00 | 25.59 ± 3.61, 25.00 |

I took two implementation choices that are a bit different than the paper's approach : 

**I do not filter on age.** The paper only keeps users between 21 and 33 years old, because cycles are less variable at these ages. Here, only 73 of the 134 women are known to be in this range: 41 are older and 20 have no recorded age. Filtering would leave very few women. So I am looking at a broader and older population than the paper, with a median age of 31 against 25. This does not favour the model or the baseline, because both predict the same women. But the results describe these women, and the population numbers that the model learns cannot be compared one to one with the paper's. In this data, the 41 women older than 33 have slightly shorter and more regular cycles than the 73 women between 21 and 33: 28.6 days against 29.6 on average, and the standard deviation of a woman's own cycle lengths has a median of 1.9 days against 2.5.

**I do not keep exactly 11 cycles per woman.** The paper uses the first 11 cycles of each user: 10 to train and 1 to predict. Here, only 94 women have at least 11 cycles, which would leave 1,034 cycles. Instead, I use all the cycles of each woman. A woman has between 3 and 45 cycles, so her history has between 2 and 44 cycles (median 11). Section 4.5 tests the paper's design on these 94 women.

Three other facts are used later:

- 5 women have at least 28 cycles.
- For one woman, the standard deviation of her cycle lengths has a median of 2.2 days.
- The median CLD of a woman has a median of 2.0 days. The CLD (cycle length difference) is the absolute difference between two consecutive cycle lengths.

![Description of the cleaned data](assignment/results/figures/data_overview.png)

*Figure 2.1. The cleaned data. A: length of every cycle. B: number of cycles per woman. C: standard deviation of each woman's cycle lengths; the second line is the standard deviation that a Poisson distribution assumes for a mean of 29.3 days (5.4 days). D: median CLD of each woman. Script: `assignment/figures_data.py`.*

Panel C matters for section 5. A Poisson distribution has a variance equal to its mean. For a cycle of 29.3 days it assumes a standard deviation of 5.4 days. 95% of the women vary less than that.

### 2.4 Limits of the training data

1. **Size.** 134 women, against 186,106 in the paper. The four population numbers and the RMSE will both be uncertain.
2. **Who the women are.** They took part in a natural family planning study. They were trained and motivated to chart every cycle. They are not a sample of app users.
3. **Regular cycles.** The standard deviation of the recorded lengths is 3.9 days, against 7.9 in the paper. I introduce known missed logs in section 2.5.
4. **Age.** The women are older than in the paper (median 31 against 25), because I do not filter on age (section 2.3).
5. **The last cycle is not a random cycle.** A woman's record stops when the study ends or when she leaves it, for example because she is pregnant. 
6. **No ground truth for missed logs**, as in the paper.

### 2.5 Simulated missed logs

I treat each cleaned length as one cycle for the simulation.

Script: [`assignment/inject_skips.py`](assignment/inject_skips.py).

**Procedure, for each woman with biological cycle lengths x₁ … xₙ**

1. Draw her probability of missing a log: π from a Beta(a, b) distribution.
2. Her record contains n − 1 period starts between two cycles: the start of cycle 2 up to the start of cycle n. Each of these period starts is missed with probability π, independently of the others.
3. Merge the cycles on both sides of every missed period start. The merged cycle is their sum. The result is her recorded cycle lengths.
4. Save the truth: π, which period starts were missed, and how many biological cycles each recorded cycle contains.

**Example** (woman `nfp8046`, scenario B, seed 0, π = 0.145)

- Biological: 25, 24, 24, 27, 26, 28, 24, 27, 25, 23, 25, 23, 26
- Recorded: 25, **48**, 27, 26, 28, 24, **52**, 23, 25, 23, 26
- Two period starts were missed: 24 + 24 = 48 and 27 + 25 = 52.

**Scenarios**

| Scenario | Distribution of π | Mean of π | Purpose |
| --- | --- | ---: | --- |
| A | no missed log | 0 | The cleaned data, unchanged |
| B | Beta(2, 20) | 0.09 | The values the authors use to simulate data |
| C | Beta(2, 8) | 0.20 | A heavier case |

**Variants**

- `history_only`: the start of the last cycle is always logged. The target is one biological cycle.
- `anywhere`: the start of the last cycle can be missed too. The target can be a merged cycle.

Both variants use the same random draws. They differ only at the start of the last cycle. Scenarios B and C are repeated with 20 random seeds.

**What the simulated data looks like** (averages over the seeds)

| Scenario | Variant | Period starts missed | Women with a missed log in their history | Targets containing a missed log | Recorded length, mean ± SD (max) | Recorded cycles longer than 90 days |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| A | both | 0.0% | 0.0% | 0.0% | 29.3 ± 3.9 (54) | 0.00% |
| B | history_only | 8.2% | 48.6% | 0.0% | 31.7 ± 9.9 (189) | 0.35% |
| B | anywhere | 9.1% | 48.2% | 9.2% | 31.9 ± 10.4 (219) | 0.40% |
| C | history_only | 17.7% | 71.1% | 0.0% | 34.9 ± 16.4 (282) | 1.73% |
| C | anywhere | 19.5% | 70.1% | 19.7% | 35.6 ± 17.3 (282) | 1.94% |

Scenario B gives a standard deviation of recorded lengths of about 10 days. The paper's cohort has 7.9 days.

**Limits of this simulation**

- The missed logs follow the assumption of the model: each period start is missed independently, with one probability per woman. So the simulation shows whether the model works when its assumption is true. It does not show that real users miss logs this way.
- A few recorded cycles are longer than 90 days. The paper removes such cycles, and I remove them too before training (section 3.2).
- In the `anywhere` variant a few women are left with no recorded history cycle (less than one woman per seed). They cannot be predicted, so they are removed before training by the rule of at least 3 recorded cycles (section 3.2).

## 3. Training the model

In the model, each woman has her own usual cycle length (λ) and her own probability of missing a log (π). Training does not learn them woman by woman. It learns four numbers that describe the population: κ and γ for the cycle length, α and β for the missed logs. What it needs as input is the history of each woman, which is her recorded cycle lengths except the last one. The last cycle (the target) is never used in training.

These four numbers are easier to read as three quantities, which I use in all the results: the mean cycle length (κ/γ, in days), the spread between women (√κ/γ, in days), which says how much the usual cycle length changes from one woman to another, and the mean missed-log probability (α/(α+β)).

### 3.1 Running the authors' code on my data

To train the model on my data, I ran the authors' code without changing any of their files.

The only thing I had to add is a way to use histories of different lengths. The authors' functions take a table with one row per person and the same number of cycles for everyone: the paper uses 10 cycles for every user. Our women have between 2 and 44 history cycles, and the brief asks to use all of them. So I wrote [`assignment/ragged.py`](assignment/ragged.py), which calls the authors' functions like this:

1. Group the women by number of history cycles. Each group is a table with the same number of cycles for everyone, which the authors' functions accept.
2. Draw the candidate pairs (λ, π) once, with the authors' function `draw_params`.
3. For each group, compute the log-likelihood of each woman's history with the authors' function `data_loglik_per_individual`.
4. Add the losses of all the groups. This sum is the training loss.

This is still the same model. The training objective of the paper is a sum over people, and each woman adds one term, whatever her number of cycles. The paper's equations already write the number of cycles as Cᵢ, one value per person.

### 3.2 Settings

I started from the same values as the authors' repository: (κ, γ, α, β) = (30, 1, 2, 20). In readable terms, the model starts with a mean cycle length of 30 days, a spread between women of 5.5 days and a mean missed-log probability of 0.09. I also kept the other settings of their config file (`scripts/generative_model_config/generative_poisson_with_skipped_cycles`). The paper reports other values (start values (180, 6, 2, 20), S = 100, M = 1,000). I tried them too, and the result does not change (section 3.4, Result 4).

| Setting | Value |
| --- | --- |
| Start values (κ, γ, α, β) | (30, 1, 2, 20) |
| Largest number of missed starts in one recorded cycle, S | 10 |
| Number of draws of (λ, π) per step, M | 500 |
| Optimiser | Adam, learning rate 0.01 |
| One epoch | One optimisation step on all the women |
| Stopping rule | See 3.3 |

Before training, I reapply two cleaning rules, because merging cycles changes the lengths: recorded cycles longer than 90 days are removed, and a woman is kept only if at least 3 recorded cycles remain. The last remaining recorded cycle is the target, and the earlier ones are the history.

### 3.3 When to stop training

**The authors' rule.** Stop when two consecutive training losses differ by less than 0.0001 × the loss, or after 1,000 epochs.

**What it does on our data.** On the clean data, five runs stopped after 29, 5, 15, 6 and 24 epochs. The spread between women was still 5.2 to 5.3 days. Its start value is 5.5 days and its value after full training is 2.3 days. So the rule stops training when the model has barely moved from its start values. The same happens on the data with missed logs (3 to 15 epochs).

**Why.** The training loss is computed with random draws, so it changes from one step to the next even when the four numbers do not move. On our data this noise is about 0.8, and the stop threshold is about 0.3. Two consecutive losses are closer than the threshold by chance within a few steps. In the authors' example one epoch contains 50 optimisation steps, so the same rule stops after 950 steps. With 134 women one epoch is one step.

**What I use instead.** The same tolerance, applied to a loss that has no noise.

1. Every 250 epochs, compute the loss with one fixed set of 5,000 draws. The same draws are used at every check.
2. Stop when this loss improved by less than 0.0001 × the loss since the previous check.
3. Stop in any case after 5,000 epochs.
4. Keep, as fitted numbers, the average of the four numbers over the last 250 epochs. The average is taken on their logarithms, which are the quantities the optimiser changes.

Point 4 is needed because the numbers never stop moving. Each step uses new random draws, so the mean cycle length κ/γ moves by about ±0.3 day from one step to the next (Figure 3.1, panel 2). The value at the last epoch depends on where training stops. The average does not. Result 3 below measures the difference.

### 3.4 Results

Scripts: [`assignment/train.py`](assignment/train.py) runs the fits, [`assignment/report_training.py`](assignment/report_training.py) builds the tables and the figure. All tables: [`assignment/results/training/summary.md`](assignment/results/training/summary.md). One row per fit: [`assignment/results/training/fits.csv`](assignment/results/training/fits.csv).

138 fits in total, about 35 minutes on 10 processes of a laptop:

- 81 main fits, one per dataset: the clean data (A), and scenarios B and C with 2 variants × 20 seeds each;
- 20 repeat fits: the same fit with other random draws, on 5 datasets;
- 37 sensitivity fits: one setting changed at a time, on 3 datasets.

All 81 main fits stopped by the rule of 3.3, after 1,250 to 2,000 epochs (median 1,500). One fit takes about 1.5 minutes on one processor core.

**Result 1. Clean data (scenario A): 134 women, 1,476 history cycles**

| Number | Start value | Fitted value |
| --- | ---: | ---: |
| κ | 30 | 158.3 |
| γ | 1 | 5.39 |
| α | 2 | 0.138 |
| β | 20 | 367 |
| Mean cycle length κ/γ (days) | 30.00 | 29.38 |
| Spread between women √κ/γ (days) | 5.48 | 2.33 |
| Mean missed-log probability α/(α+β) | 0.0909 | 0.0004 |

How to read it:

- The fitted mean cycle length (29.4 days) equals the average of the women's own means (29.4 days).
- The fitted spread between women (2.3 days) is lower than the standard deviation of the women's own means (2.85 days). This is expected: a woman's own mean is computed on a few cycles, so it also contains the variation from cycle to cycle.
- The model estimates a very low missed-log probability on the clean data: the missed-log probability goes from 0.09 to 0.0004.
- On clean data α and β are not determined one by one. The data only says that α/(α+β) is close to 0. α keeps going down and β keeps going up as training goes on.

**Result 2. Data with simulated missed logs (scenarios B and C)**

Values are mean ± standard deviation over the 20 seeds.

| Scenario | Variant | Women kept | Cycles over 90 days removed | Mean cycle (days) | Spread between women (days) | Fitted missed-log probability | True share of history cycles with a missed log |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B | history_only | 133.3 | 5.2 | 29.36 ± 0.03 | 2.33 ± 0.05 | 0.074 ± 0.007 | 0.076 ± 0.007 |
| B | anywhere | 132.4 | 5.8 | 29.35 ± 0.04 | 2.35 ± 0.06 | 0.073 ± 0.007 | 0.075 ± 0.007 |
| C | history_only | 131.3 | 23.3 | 29.32 ± 0.06 | 2.28 ± 0.09 | 0.139 ± 0.009 | 0.145 ± 0.010 |
| C | anywhere | 129.2 | 25.6 | 29.33 ± 0.07 | 2.30 ± 0.11 | 0.137 ± 0.010 | 0.143 ± 0.011 |

How to read it:

- The mean cycle length and the spread between women stay the same as on the clean data (29.4 and 2.3 days). The merged cycles do not pull them up. The model explains a long recorded cycle by a missed log, not by a longer biological cycle.
- The fitted missed-log probability is close to the truth: 0.073 against 0.075 in B, 0.138 against 0.144 in C. Across the 40 datasets of a scenario, fitted and true values move together (correlation 0.96 in B, 0.97 in C).
- The 90-day rule hides the heaviest cases. In scenario C, seed 0, the fitted probability is 0.124 with the rule and 0.160 without it. Three biological cycles merged are about 88 days and four are about 117 days. So a recorded cycle with two missed logs is often removed, and one with three missed logs always is. The model never sees them.

![Training on the three scenarios](assignment/results/figures/training_convergence.png)

*Figure 3.1. Training on scenarios A, B and C (variant `history_only`, seed 0). Panel 1: the loss with fixed draws, at each check of the stopping rule. Panel 2: mean cycle length. Panel 3: spread between women; the vertical line shows where the authors' stopping rule ended training. Panel 4: mean missed-log probability; the thin lines are the true shares of history cycles with a missed log. Script: `assignment/report_training.py`.*

**Result 3. The same fit repeated with other random draws**

Five runs per dataset. Values are lowest to highest. "Averaged" is what the fits keep (point 4 of section 3.3). "Last epoch" is what the authors' code would keep.

| Dataset | Mean cycle, averaged (days) | Mean cycle, last epoch (days) | Spread between women, averaged (days) | Missed-log probability, averaged |
| --- | ---: | ---: | ---: | ---: |
| A | 29.36 to 29.38 | 29.14 to 29.65 | 2.30 to 2.38 | 0.0003 to 0.0005 |
| B, history_only, seed 0 | 29.38 to 29.39 | 29.42 to 29.65 | 2.30 to 2.46 | 0.0769 to 0.0771 |
| B, anywhere, seed 0 | 29.38 to 29.40 | 29.31 to 29.71 | 2.31 to 2.46 | 0.0769 to 0.0772 |
| C, history_only, seed 0 | 29.38 to 29.40 | 29.31 to 29.64 | 2.32 to 2.37 | 0.1237 to 0.1241 |
| C, anywhere, seed 0 | 29.38 to 29.41 | 29.30 to 29.62 | 2.31 to 2.44 | 0.1198 to 0.1201 |

How to read it:

- With the value of the last epoch, the mean cycle length changes by up to 0.51 day from one run to another. With the average, by up to 0.03 day.
- The spread between women still changes by up to 0.16 day between runs. It is the slowest number to settle (Figure 3.1, panel 3), so it depends a little on the epoch at which the rule stops.
- The missed-log probability is stable.

**Result 4. One setting changed at a time** (dataset A; the same table for B and C is in `summary.md`)

| Setting | Epochs | Mean cycle (days) | Spread between women (days) | Missed-log probability |
| --- | ---: | ---: | ---: | ---: |
| Main fit | 1750 | 29.38 | 2.33 | 0.0004 |
| The authors' stopping rule, 5 runs | 5 to 29 | 28.95 to 29.85 | 5.22 to 5.32 | 0.054 to 0.083 |
| No stopping rule, 1,000 epochs (the authors' maximum) | 1000 | 29.16 | 2.53 | 0.0009 |
| Start values of the paper (180, 6, 2, 20) | 1500 | 29.37 | 2.24 | 0.0005 |
| Start values (60, 2, 0.01, 0.1) | 1500 | 29.37 | 2.33 | 0.0004 |
| Start values (60, 2, 1, 1) | 2000 | 29.38 | 2.29 | 0.0009 |
| 2,000 draws per step instead of 500 | 1500 | 29.36 | 2.27 | 0.0005 |
| Up to 100 missed starts per cycle instead of 10 | 1750 | 29.38 | 2.33 | 0.0004 |
| The paper's settings (its start values, S = 100, M = 1,000) | 1250 | 29.37 | 2.24 | 0.0007 |

The two rows with the authors' stopping rule and with 1,000 epochs keep the value of the last epoch, as the authors' code does. The other rows keep the average of the last 250 epochs.

How to read it:

- Only the stopping rule changes the result. With the authors' rule the model stays at its start values.
- The start values, the number of draws and the largest number of missed starts do not change the result. All differences are inside the range of Result 3.
- 1,000 epochs is not quite enough from the repository's start values: the spread between women is 2.53 instead of 2.3.
- The fitted values (κ = 158, γ = 5.4) are close to the start values of the paper (180, 6).

## 4. Evaluating the predictions

### 4.1 The question and the short answer

Does my model beat the baseline?

**Short answer.**

1. **On the real data, no.** RMSE is 3.18 days for the model and 3.17 days for the mean. The difference is +0.00 day, with a 95% interval of −0.29 to +0.29. It is a tie.
2. **When the histories contain missed logs, yes, clearly.** With simulated missed logs in the history, RMSE is 3.18 days for the model against 5.58 for the mean (scenario B), and 3.21 against 8.69 (scenario C). The model wins in 20 of 20 datasets. It also beats the median.
3. **When the target itself can contain a missed log, only by a small margin.** The errors are then dominated by the long targets that nobody can predict. The version of the model that allows a missed log beats the mean by 0.54 day (B) and 0.45 day (C).

The real data has no labels for missed logs, so I can only verify which starts were hidden in the simulations. Answers 2 and 3 rest on simulated missed logs that follow the assumption of the model (section 2.5).

### 4.2 Method, step by step

Scripts: [`assignment/evaluate.py`](assignment/evaluate.py) makes the predictions. [`assignment/report_evaluation.py`](assignment/report_evaluation.py) computes the errors. All tables: [`assignment/results/evaluation/summary.md`](assignment/results/evaluation/summary.md).

1. **Datasets.** The 81 datasets of Step 3: the clean data (A), and scenarios B and C with 2 variants × 20 seeds each.
2. **History and target.** For each woman, the target is her last recorded cycle. Her history is all her earlier recorded cycles. No method receives the target.
3. **Five methods.**

| Method | Prediction |
| --- | --- |
| Mean | Mean of her history. The baseline of the brief. |
| Median | Median of her history. |
| Population mean | One number for everyone: the mean of all history cycles of the dataset. |
| Model (logged) | The model, assuming the next period start will be logged (s = 0). |
| Model (missed possible) | The model, allowing a missed log in the next cycle (s ≥ 0). |

4. **How the model predicts.**
   - It uses the four numbers fitted in Step 3 on the same dataset. They were fitted on histories only.
   - It uses the authors' `predict()` on its per-day path, at day 0. The other path of `predict()` multiplies the prediction by (1 − π), which makes it about 2 days too low when the mean missed-log probability is 0.09. The per-day path is also the one the authors' evaluation script uses.
   - It uses 20,000 draws of (λ, π). The repository's config uses 500. I measured the effect in the case without missed logs, where the exact prediction is known: with 500 draws the prediction of one woman can be off by up to 0.4 day, with 20,000 draws by less than 0.1 day.
5. **Error measures.** RMSE, as the brief asks. Also the mean absolute error, the median absolute error, the bias (mean of prediction − target), and the share of predictions within 1, 2 and 3 days of the target.
6. **Uncertainty.** Bootstrap over women, 10,000 resamples. One resample draws women with replacement and recomputes the RMSE of every method on the same women. This gives a 95% interval for each RMSE and for each difference between two methods. In scenarios B and C a woman appears in 20 datasets; all her rows are drawn together.
7. **Decision rule, written before looking at the results.** A method beats another when the 95% interval of the difference of RMSE is entirely below 0. If the interval contains 0, the answer is "no detectable difference".

### 4.3 Result on the clean data

134 women. This is the evaluation the brief asks for.

| Method | RMSE (days) | 95% interval | Difference from the mean | 95% interval | Verdict | Median error (days) | Within 1 / 2 / 3 days |
| --- | ---: | --- | ---: | --- | --- | ---: | --- |
| Mean (baseline) | 3.17 | [2.47, 3.97] | | | reference | 1.72 | 34% / 59% / 72% |
| Median | 3.15 | [2.44, 3.98] | −0.02 | [−0.18, 0.12] | no detectable difference | 2.00 | 42% / 65% / 80% |
| Population mean | 3.96 | [2.93, 5.18] | +0.78 | [0.10, 1.41] | worse | 2.26 | 22% / 46% / 68% |
| Model (logged) | 3.18 | [2.38, 4.14] | +0.00 | [−0.29, 0.29] | no detectable difference | 1.50 | 39% / 61% / 75% |
| Model (missed possible) | 3.18 | [2.38, 4.14] | +0.00 | [−0.29, 0.29] | no detectable difference | 1.51 | 39% / 61% / 75% |

How to read it:

- **The model does not beat the baseline.** The two RMSEs differ by less than 0.01 day before rounding.
- **What this evaluation can and cannot see.** The interval of the difference is ±0.29 day. This comparison leaves room for a small advantage in either direction. In the paper the model improves on the mean by 0.12 day out of 7.50.
- **The typical error is a little smaller with the model.** Its median error is 1.50 days against 1.72, and its error is the smaller one for 76 of the 134 women. The RMSE is equal because the RMSE is driven by a few large errors: five women carry 43% of the squared error of the mean. For these women the target is much longer than usual (for example 54 days for a woman whose mean is 37), and no method predicts it.
- **A woman's own history is needed.** The population mean alone is worse (3.96 days).
- **The two versions of the model give the same prediction.** On clean data the fitted missed-log probability is 0.0004, so allowing a missed log changes nothing.

**What the model does on clean data.** When no log is missed, the model has an exact formula:

prediction = (κ + sum of her cycle lengths) / (γ + number of her cycles) = w × her mean + (1 − w) × population mean, with w = C / (C + γ).

- C is the number of her history cycles. With the fitted γ = 5.39: w = 0.27 for 2 cycles, 0.67 for 11 cycles, 0.89 for 44 cycles.
- So the model is the mean baseline, pulled towards the population mean (29.4 days). The pull is strong for a short history and weak for a long one. Panel 2 of Figure 4.1 shows it.
- The model's prediction differs from her mean by 0.89 day on average.
- The authors' `predict()` gives the same value as this formula, within 0.04 day for every woman.

**By number of history cycles**

| History cycles | Women | RMSE mean | RMSE model (logged) | Difference | 95% interval |
| --- | ---: | ---: | ---: | ---: | --- |
| 2 to 5 | 28 | 3.58 | 3.29 | −0.29 | [−0.81, 0.45] |
| 6 to 11 | 51 | 3.75 | 3.94 | +0.19 | [−0.34, 0.61] |
| 12 or more | 55 | 2.23 | 2.17 | −0.06 | [−0.27, 0.17] |

No group shows a detectable difference. The direction for short histories (model better) is tested again in 4.5 with more women.

### 4.4 Results with simulated missed logs

RMSE in days, on the 20 datasets of each row together. "Difference" is model − mean, with its 95% interval.

| Scenario | Variant | Mean | Median | Model (logged) | Difference | Model (missed possible) | Difference |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| B | history_only | 5.58 | 4.23 | **3.18** | −2.40 [−3.08, −1.65] | 3.89 | −1.69 [−2.09, −1.25] |
| C | history_only | 8.69 | 7.28 | **3.21** | −5.49 [−6.40, −4.50] | 5.20 | −3.49 [−3.95, −3.02] |
| B | anywhere | 9.85 | 9.84 | 9.66 | −0.19 [−0.47, 0.09] | **9.31** | −0.54 [−0.76, −0.33] |
| C | anywhere | 14.03 | 14.70 | 14.68 | +0.65 [0.19, 1.09] | **13.58** | −0.45 [−0.78, −0.13] |

**Variant `history_only`: missed logs in the history, target is a normal cycle.**

- The model (logged) keeps the error it has on clean data: 3.18 and 3.21 days, against 3.18 on scenario A.
- The mean gets much worse: 5.58 and 8.69 days. A merged cycle of about 58 days in the history pulls the mean up. Its bias is +2.56 days in B and +5.35 in C.
- The model beats the mean in 20 of 20 datasets in both scenarios.
- The median resists merged cycles better than the mean, but the model also beats the median: by 1.05 days in B [−1.65, −0.49] and by 4.08 days in C [−5.03, −3.15].
- The model (missed possible) is worse than the model (logged) here. It predicts the recorded length of the next cycle, including the chance of a missed log. These targets contain none, so it predicts too long: its bias is +2.16 days in B.

**Where the gain comes from.** Same variant, split by whether the woman's history contains a missed log.

| Scenario | History contains a missed log | Predictions | RMSE mean | RMSE median | RMSE model (logged) | Model − mean |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| B | no | 1,408 | 3.37 | 3.34 | 3.37 | −0.00 [−0.35, 0.33] |
| B | yes | 1,258 | 7.30 | 5.04 | 2.96 | −4.34 [−5.26, −3.32] |
| C | no | 847 | 3.37 | 3.34 | 3.26 | −0.11 [−0.49, 0.27] |
| C | yes | 1,779 | 10.30 | 8.55 | 3.18 | −7.12 [−8.24, −5.93] |

The whole gain comes from the women who have a missed log in their history. For the others it is a tie, as on the clean data.

**Variant `anywhere`: the target can contain a missed log too.** 8% of the targets do in B, 17% in C.

| Scenario | Target contains a missed log | Predictions | RMSE mean | RMSE model (logged) | RMSE model (missed possible) |
| --- | --- | ---: | ---: | ---: | ---: |
| B | no | 2,431 | 5.48 | 3.21 | 3.87 |
| B | yes | 218 | 29.07 | 31.93 | 29.78 |
| C | no | 2,154 | 8.19 | 3.19 | 5.11 |
| C | yes | 431 | 29.07 | 35.24 | 31.24 |

- A target with a missed log is about 58 days long. Every method misses it by about 30 days. These few targets decide the overall RMSE.
- The model (logged) predicts the biological cycle. It is the best method on normal targets and the worst on merged targets. Overall it does not beat the mean (B) or is worse (C).
- The model (missed possible) predicts a little longer for everyone. This lowers the largest errors, so it has the lowest overall RMSE and beats the mean in both scenarios. It is not the best on either kind of target taken alone.
- This is probably the situation of the paper. Its RMSE is about 7.4 days, while the median error of its most regular users is 1.5 days. The authors attribute the gap to unexpected skipped cycles.

### 4.5 Other designs on the clean data

**Unseen women (5 folds).** The four numbers are fitted on the other women only.

- RMSE: mean 3.17, model (logged) 3.19. Difference +0.01 [−0.29, 0.29]. The conclusion does not change.
- A woman's prediction changes by 0.07 day on average when she is left out of the fit (0.26 at most).

**The paper's design: 10 history cycles and 1 target.** 94 women have at least 11 cycles. I use their last 11.

| Fit | Fitted numbers | RMSE mean | RMSE model (logged) | Difference | RMSE model (missed possible) | Difference |
| --- | --- | ---: | ---: | --- | ---: | --- |
| The authors' `fit()` exactly as configured | Stopped after 15 epochs. Spread between women 5.28, missed-log probability 0.069 | 3.11 | 3.11 | −0.00 [−0.14, 0.11] | 3.53 | +0.42 [0.18, 0.69] |
| Our fit | 1,750 epochs. Spread between women 2.43, missed-log probability 0.0004 | 3.11 | 3.20 | +0.09 [−0.27, 0.40] | 3.20 | +0.09 [−0.26, 0.40] |

- With the authors' code and settings unchanged, training stops after 15 epochs (section 3.3). The model keeps a missed-log probability of 0.07 that the data does not support. Its version "missed possible" then predicts 1.7 days too long and is worse than the mean.
- With our fit, no detectable difference.

**Shortened histories.** Same 94 women, same targets, same fitted numbers. Each method receives only the last 1, 2, 3, 5 or 10 cycles of the history.

| History cycles given | RMSE mean | RMSE model (logged) | Model − mean | 95% interval |
| --- | ---: | ---: | ---: | --- |
| 1 | 4.58 | 3.93 | −0.66 | [−1.82, 0.30] |
| 2 | 4.03 | 3.73 | −0.30 | [−1.36, 0.61] |
| 3 | 3.66 | 3.60 | −0.06 | [−0.91, 0.61] |
| 5 | 3.41 | 3.45 | +0.04 | [−0.56, 0.53] |
| 10 | 3.11 | 3.21 | +0.10 | [−0.27, 0.43] |

- The direction is what a hierarchical model should give: the fewer cycles a woman has, the more the population helps. With one cycle the model's RMSE is 0.66 day lower.
- With 10 cycles the model is slightly worse. It still gives a weight of 0.35 to the population mean, and for these regular women that is too much. I discuss the Poisson assumption in [section 5 of the report](REPORT.md#51-limits-of-the-model).
- None of these differences is detectable with 94 women. The Utah data, with many short histories, will test this again.

### 4.6 Prediction intervals

The model gives a probability to every possible length. From it I take the interval that should contain the target 50%, 80% or 95% of the time.

| Interval | Targets inside (clean data) | Width (days) |
| --- | ---: | ---: |
| 50% | 88% | 7.5 |
| 80% | 98% | 14.3 |
| 95% | 99% | 21.8 |

The intervals are much too wide. An "80%" interval of 14 days contains 98% of the targets. This is the Poisson assumption again: the model assumes that one woman's cycles vary with a standard deviation of 5.4 days, and the data shows 2.2 days (Figure 2.1, panel C).

### 4.7 Day by day

On day t, there has been no new logged period start for t days. Only the women whose target is longer than t are still counted. The model updates its prediction each day. "Mean, static" keeps its day-0 prediction, as the baselines of the paper do. "Mean, updated" predicts max(mean, t + 1): it never predicts a day that has already passed.

**Scenario B, variant `anywhere`** (the 20 datasets together; RMSE in days)

| Day | Predictions still counted | Mean, static | Mean, updated | Model (logged) | Model (missed possible) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2,649 | 9.85 | 9.85 | 9.66 | 9.31 |
| 21 | 2,649 | 9.85 | 9.85 | 9.50 | 9.36 |
| 28 | 1,400 | 12.57 | 12.41 | 11.71 | 11.39 |
| 30 | 856 | 15.48 | 14.97 | 14.05 | 12.86 |
| 35 | 383 | 22.43 | 19.40 | 17.90 | 13.68 |
| 40 | 256 | 27.14 | 19.61 | 18.10 | 10.33 |

- This reproduces the main result of the paper (its Figure 4 and Table 2). The gap grows after day 28. On day 40 the model (missed possible) has an RMSE of 10.33 days against 27.14 for the static mean.
- After 40 days without a new entry, the model (missed possible) concludes that a log was probably missed and predicts about two cycles. The model (logged) cannot do this.
- Part of the gap in the paper comes from the baseline being static. A mean that is simply updated is at 19.61 on day 40, not 27.14. The model (missed possible) still beats it by a wide margin.

**Clean data** (RMSE in days)

| Day | Women still counted | Mean, static | Mean, updated | Model (logged) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 134 | 3.17 | 3.17 | 3.18 |
| 21 | 134 | 3.17 | 3.17 | 3.36 |
| 28 | 65 | 3.67 | 3.31 | 4.00 |
| 30 | 35 | 4.59 | 3.85 | 4.14 |
| 35 | 9 | 7.76 | 6.17 | 5.07 |

- Between day 21 and day 30 the model is worse than the mean. When a regular woman reaches day 28 without a period, the model pushes its prediction too far, because it believes her cycles vary more than they do.
- After day 35 the model is better, but only 9 women are left.

![Evaluation](assignment/results/figures/evaluation.png)

*Figure 4.1. Panel 1: RMSE of each method minus RMSE of the mean, with 95% intervals; left of the line is better than the mean. Panel 2: clean data, the model's prediction against the woman's own mean; the model pulls predictions towards the fitted mean cycle length, more strongly for short histories. Panel 3: clean data, RMSE when only the last 1 to 10 history cycles are given. Panel 4: scenario B with missed logs anywhere, RMSE on each day of the running cycle. Script: `assignment/report_evaluation.py`.*

### 4.8 Limits of this evaluation

1. **134 women.** The 95% interval for the clean-data RMSE difference runs from −0.29 to +0.29 day.
2. **One dataset, of very regular women.** The real data has no labels for missed logs, so I cannot check whether the model identifies them correctly.
3. **The missed logs are simulated, and they follow the assumption of the model.** The results of 4.4 show that the model works when its assumption is true. They do not show how well it works on the missed logs of real users.
4. **RMSE is driven by a few women.** Five women carry 43% of the squared error of the mean. This is why I also give the median error.
5. **Choices that are mine, not the authors'.** The stopping rule and the averaging (section 3.3), the per-day path of `predict()`, and 20,000 draws. With the authors' code and settings unchanged, the result is the first row of the table of 4.5.
6. **The four numbers are fitted on the same women who are predicted** (on their histories only). The unseen design of 4.5 shows that this does not change the result.
