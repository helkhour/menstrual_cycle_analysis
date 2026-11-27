# Predicting the next period start with the model of Li et al. (2022)

Paper: Li K, Urteaga I, Shea A, Vitzthum VJ, Wiggins CH, Elhadad N. *A predictive model for next cycle start date that accounts for adherence in menstrual self-tracking.* J Am Med Inform Assoc. 2022;29(1):3–11. https://pmc.ncbi.nlm.nih.gov/articles/PMC8714275/

Code: this repository is a fork of https://github.com/iurteaga/menstrual_cycle_analysis. My work is in `assignment/` and in this file.

**Contents**

1. [The paper: what the model predicts, and from what input](#1-the-paper-what-the-model-predicts-and-from-what-input)
2. [Which data I used](#2-which-data-i-used)
3. [Training the model](#3-training-the-model)
4. [Does my model beat the baseline?](#4-does-my-model-beat-the-baseline)
5. [Limits of the model and other variables](#5-limits-of-the-model-and-other-variables)
6. [Embedding the model in an iOS app](#6-embedding-the-model-in-an-ios-app)
7. [Suggestions](#7-suggestions)
8. [AI usage](#8-ai-usage)

More detail on sections 2 to 4 is in [`IMPLEMENTATION.md`](IMPLEMENTATION.md).

<details>
<summary><strong>Words used in this report</strong> (click to open)</summary>

| Word | Meaning |
| --- | --- |
| Period start | The first day of a period. |
| Logged period start | A period start that the person entered in the app. |
| Missed log | A period start that happened but was not entered in the app. |
| Biological cycle length | Number of days from one period start to the next period start. What the body did. |
| Recorded cycle length | Number of days from one logged period start to the next logged period start. What the app sees. |
| Tracking history | The list of recorded cycle lengths of one person, in order. |
| Adherence | How consistently a person enters data in the app. |

When every period start is logged, the recorded cycle length equals the biological cycle length.

</details>

---

## 1. The paper: what the model predicts, and from what input

The paper looks at how to predict the next period start from someone’s past cycle lengths in a tracking app. A long gap between two entries can mean either that the cycle really lasted longer or that the person had a period and forgot to log it. For example, two cycles of 27 and 35 days can show up as one 62-day gap. The model uses patterns learned across users and the person’s own recorded cycle lengths to estimate their usual cycle length and how likely they are to miss a log. It then predicts when the next recorded period will start and updates that prediction as more days pass without a new entry. It also estimates the chance that a period has already happened without being logged.

My notes on the paper: [`MY_NOTES.md`](MY_NOTES.md).

---

## 2. Which data I used

First, I wanted to use the Clue dataset, which is the one used in the paper. It is not public. The paper says that researchers have to contact Clue and set up a data use agreement. A later Clue study gives a usual response time of 4 to 6 weeks. [Data availability statement](https://doi.org/10.1038/s44294-026-00142-x)

Then I looked for datasets online. Several were synthetic, including the example in the authors' repository. I wanted to stay close to the paper and train on real data, so I chose the Fehring dataset from Marquette University. The women took part in a natural family planning study, and the file gives each woman's cycle lengths in order. This is exactly the input of the model. [Fehring dataset](https://epublications.marquette.edu/data_nfp/7/)

I started with 1,665 rows for 159 women. I removed 16 repeated entries, checked that the cycle numbers were consecutive and kept women with at least two cycles of history and one to predict. Like the paper, I would have removed cycles longer than 90 days, but the lengths run from 18 to 54 days. That left **134 women and 1,610 cycles**. Their cycles were quite regular, and the file does not tell me which period starts they missed. To test that part of the model, I hid some starts myself. Hiding the start between a 24-day cycle and another 24-day cycle gives one recorded gap of 48 days.

![Distribution of cycle lengths, number of cycles per woman and variation within each woman](assignment/results/figures/data_overview.png)

*Figure 2.1. A cycle lasted 29.3 days on average. Panel C shows how much the lengths varied for each woman. The median of those standard deviations was 2.2 days.*

Here is one woman's cleaned history. The last column marks the cycle to predict. For her, that means using 27, 27 and 25 days to predict the fourth cycle.

| `woman_id` | `cycle_index` | `cycle_length` | `is_target` |
| --- | ---: | ---: | ---: |
| nfp8069 | 1 | 27 | 0 |
| nfp8069 | 2 | 27 | 0 |
| nfp8069 | 3 | 25 | 0 |
| nfp8069 | 4 | 39 | 1 |

**Limits of this data**

- **It is small.** 134 women, against 186,106 users in the paper.
- **These women are not app users.** They took part in a natural family planning study and were trained to chart every cycle.
- **Their cycles are regular.** The cycle lengths have a standard deviation of 3.9 days, against 7.9 in the paper.
- **They are older.** The median age is 31, against 25 in the paper. I did not keep only the women aged 21 to 33 as the paper does, because that would have left 73 women.
- **No missed log is known.** This is why I hid some myself.
- **The last cycle is not a random one.** A record stops when the study ends or when the woman leaves it, for example because she is pregnant.

[Cleaning rules and simulation details](IMPLEMENTATION.md#2-preparing-the-data) · [Cleaning script](assignment/clean_data.py) · [Missed-log simulation](assignment/inject_skips.py)

## 3. Training the model

I trained the paper's hierarchical Poisson model with skipped cycles, using the authors' code, on each woman's earlier recorded cycles. I kept her last cycle aside for section 4. On the cleaned data, that is 1,476 history cycles from 134 women.

The model gives each woman a usual cycle length (λ) and a probability of missing a log (π). Training does not store them woman by woman. It learns four numbers that describe the population: κ and γ for the usual cycle lengths, α and β for the missed-log probabilities. To predict for one woman, the model combines these four numbers with her own history. I report them as three quantities that are easier to read: the mean cycle length, the spread between women and the mean missed-log probability.

### What I changed to run the authors' code

I did not change the model. I changed two things around it.

1. **Histories of different lengths.** The authors' functions expect the same number of cycles for everyone (10 in the paper). My women have between 2 and 44. I grouped the women by history length, ran the authors' calculation on each group and added the losses. The training loss is already a sum over women, so the objective is the same and I use every cycle.
2. **When to stop.** The authors' rule stops when two consecutive losses are almost equal. Each step uses new random draws, so this can happen by chance. On my data, five runs stopped after 5 to 29 steps, with the spread between women still at 5.2 to 5.3 days (start value 5.5) and a missed-log probability of 5% to 8% on data where I had hidden nothing. Instead, I checked the loss every 250 steps on the same 5,000 draws, and kept the average of the last 250 steps, which does not depend on the last random draw. Training then ran for 1,250 to 2,000 steps.

### What I trained on

- **A, the original data.** The cleaned data, with nothing hidden (named "clean data" in the figures and in the implementation details).
- **B.** I hid period starts. Each woman has her own probability of missing a log, 9% on average.
- **C.** The same, with 20% on average.

I simulated B and C 20 times each. As in the paper, I then removed the recorded cycles longer than 90 days and kept the women who still had at least three recorded cycles.

### What the model learned

| | A · original | B · 9% | C · 20% |
| --- | ---: | ---: | ---: |
| Mean cycle length | 29.38 days | 29.36 days | 29.32 days |
| Spread between women | 2.33 days | 2.33 days | 2.28 days |
| Mean missed-log probability | 0.04% | 7.4% | 13.9% |
| *To compare: history cycles that really contain a missed log* | *none hidden* | *7.6%* | *14.5%* |

*B and C: averages over the 20 simulated datasets, in the version where only earlier starts are hidden. The second version (section 4) gives the same values to within 0.02 day and 0.2 percentage point.*

- **The cycle length did not move.** Even in C, the model did not take the merged cycles for long biological cycles.
- **Only the missed-log probability changed, and it followed the truth.** The 9% and 20% are the probabilities I drew for the women. The fair comparison is what is left in their histories after filtering: the last row of the table.
- **On the original data it went to almost zero.** This fits women who were trained to chart every cycle.

Training does what it should on my data. But this only shows that the population numbers are right, not that the predictions for one woman are better. That is section 4.

![Training loss, mean cycle length, spread between women and missed-log probability across training steps](assignment/results/figures/training_convergence.png)

*Figure 3.1. Training on A (original data), B (9% of logs missed on average) and C (20%), one dataset each, so the values differ slightly from the averages in the table. In panel 3, the vertical line shows where the authors' rule had stopped. In panel 4, the thin lines are the true shares of history cycles with a missed log.*

[Training settings and repeat runs](IMPLEMENTATION.md#3-training-the-model) · [Training script](assignment/train.py) · [Code for histories of different lengths](assignment/ragged.py)

## 4. Does my model beat the baseline?

1. **On the original data, no.** The model and the woman's own mean are tied: 3.18 against 3.17 days of error.
2. **When logs are missing in her history, yes, clearly.** 3.18 against 5.58 days in B, 3.21 against 8.69 in C.
3. **When the cycle to predict can also contain a missed log, yes, but by a small margin.** 9.31 against 9.85 days in B, 13.58 against 14.03 in C.

Answers 2 and 3 rest on missed logs that I simulated.

### How I compared

For each woman, I predicted her last recorded cycle from her earlier ones. No method sees the cycle to predict.

- **Baseline.** The mean of her own history, as the assignment asks. I added her median, which resists one very long cycle better.
- **Model, in two modes.** *Model (logged)* assumes that the next period start will be logged, so it predicts one biological cycle. *Model (missed possible)* allows the next start to go unlogged, so it predicts the time until the next logged start.
- **Error.** Root mean square error (RMSE) in days, for a prediction made on day 0, the day the cycle starts. RMSE gives more weight to large mistakes.
- **Uncertainty.** I resampled the women 10,000 times to get a 95% interval for each difference. One method beats another only when this interval does not contain zero. I set this rule before looking at the results.

### Two versions of the simulated data

Hiding a period start can change the history that the model reads, or the answer that it has to find. I tested the two separately. Take four biological cycles of 26, 27, 28 and 29 days.

| Version | What I can hide | History the app sees | Cycle to predict |
| --- | --- | --- | --- |
| `history_only` | Earlier starts only. Here, the start of the second cycle | **53**, 28 | 29: one biological cycle |
| `anywhere` | Any start. Here, the start of the last cycle | 26, 27 | **57**: two biological cycles |

`anywhere` is closer to a real app, where the next start can go unlogged too.

### Results

RMSE in days, on day 0. Lower is better.

| Data | Woman's mean | Woman's median | Model (logged) | Model (missed possible) | Model − mean, 95% interval |
| --- | ---: | ---: | ---: | ---: | --- |
| A · original | 3.17 | 3.15 | 3.18 | 3.18 | +0.00 (−0.29 to +0.29) |
| B · `history_only` | 5.58 | 4.23 | **3.18** | 3.89 | −2.40 (−3.08 to −1.65) |
| C · `history_only` | 8.69 | 7.28 | **3.21** | 5.20 | −5.49 (−6.40 to −4.50) |
| B · `anywhere` | 9.85 | 9.84 | 9.66 | **9.31** | −0.54 (−0.76 to −0.33) |
| C · `anywhere` | 14.03 | 14.70 | 14.68 | **13.58** | −0.45 (−0.78 to −0.13) |

*Bold: the mode that matches what is predicted. The last column is that mode minus the woman's mean; a negative value means the model is better. The B and C rows put the 20 simulated datasets together.*

**Original data: a tie.** With no missed log to correct, both modes give the same prediction: the woman's own mean, pulled towards the population mean of 29.4 days. Her own mean gets a weight of 0.27 with 2 cycles of history and 0.67 with 11. These women are regular, so their own mean is hard to beat. The model's typical error is a little smaller (a median error of 1.50 days against 1.72), but RMSE is decided by a few large errors: five women account for 43% of the squared error. Her history is still needed: the population mean alone scores 3.96 days. Fitting the four numbers on other women only did not change the conclusion.

**`history_only`: the model reads through the missed logs.** Its error stays at 3.2 days in B and in C, as on the original data. The mean gets worse because one merged cycle of about 58 days pulls it up. The median resists better, but the model beats it too. The gain comes from the right place: in B, for the women whose history contains a missed log, RMSE goes from 7.30 days with the mean to 2.96 with the model. For the other women, both score 3.37. Model (missed possible) is worse here because it allows for a missed log where I hid none.

**`anywhere`: a small gain on day 0.** About 8% of the cycles to predict in B, and 17% in C, contain a missed log. Every method misses them by about 30 days, and these few errors decide the RMSE. On day 0, nothing tells the model which woman will miss her next log. Model (missed possible) can only predict a little longer for everyone, which lowers RMSE by 0.54 day in B and 0.45 in C. Model (logged) does not allow for a missed log, so it is no better than the mean here.

**After day 0, the gain grows.** The model updates its prediction on each day without a new log. In B `anywhere`, for the 256 cycles still running on day 40, Model (missed possible) has an RMSE of 10.33 days against 27.14 for the mean. This is the paper's main result, and I find it too. A mean that simply never predicts a day already passed scores 19.61, so part of the gap comes from a baseline that does not move.

![RMSE against the mean baseline, the model against the woman's own mean, shorter histories, and RMSE day by day](assignment/results/figures/evaluation.png)

*Figure 4.1. Panel 1: RMSE of each method minus RMSE of the woman's mean, with 95% intervals; left of the line is better. Panel 2: original data, the model pulls each woman's mean towards 29.4 days, more for short histories. Panel 3: original data, with shorter histories the model seems to help more, but the differences are inside the uncertainty. Panel 4: B `anywhere`, RMSE on each day of the running cycle.*

### Limits, and what I would do differently

- **A small and regular cohort.** With 134 women from one study, I cannot see a difference smaller than about 0.3 day, and the paper's gain on day 0 is 0.12 day. I would add a larger and more variable cohort, and report the median error next to the RMSE.
- **My missed logs follow the model's own assumption.** I hid each start independently, with one probability per woman, exactly as the model assumes. So B and C show its best case. The real test needs data where the missed logs are known, for example from users who confirm afterwards that they forgot to log a period.
- **I chose the cycle to predict after the 90-day filter.** When the last recorded cycle was longer than 90 days, it was removed and the cycle before it became the one to predict (11 of 2,649 predictions in B, 54 of 2,585 in C). An app cannot know this in advance. I would fix the cycle to predict first and filter only the history.

Section 7 gives my wider suggestions.

[Evaluation methods and additional results](IMPLEMENTATION.md#4-evaluating-the-predictions) · [Prediction script](assignment/evaluate.py) · [RMSE calculation](assignment/report_evaluation.py)

## 5. Limits of the model and other variables

### 5.1 Limits of the model

1. **The model depends on the population it learned from.** The four numbers describe the people in the training data. In the paper, these people are Clue users between 21 and 33 years old with natural cycles. In my work, they are 134 women from a natural family planning study. But cycles are not the same in every population. The Apple Women's Health Study (12,608 participants in the US) found that cycles get shorter with age until 50, and that they are on average 1.6 days longer for Asian participants and 0.7 day longer for Hispanic participants than for white non-Hispanic participants ([Li et al., 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10226714/)). The Clue data of the paper comes from users on several continents, but Clue does not collect ethnicity, and the model learns one single set of four numbers for everyone. So for a person who is not like the training population, the model starts from the wrong place. This matters most for a new user: with 2 cycles of history, the prediction is mostly the population mean (section 4).
2. **The model only uses cycle lengths.** Even though it is not the goal of the paper, the model does not include anything else that affects cycles, like stress or physical effort. The authors say it themselves: they do not use the symptoms tracked in Clue, and they have no information on events that disrupt cycles, like a pregnancy. Section 5.2 lists the variables that could be added.
3. **The Poisson assumption makes the model too unsure about each woman.** A Poisson distribution has a variance equal to its mean. For a cycle of 29.3 days, it assumes that one woman's cycles vary with a standard deviation of 5.4 days. In my data the median is 2.2 days, and 95% of the women vary less than 5.4 days (Figure 2.1, panel C). I saw two consequences in the evaluation:
   - The model trusts a woman's own history too little. It believes her cycles are noisier than they are, so it pulls her prediction towards the population mean too much. With 10 cycles of history, it still gives a weight of 0.35 to the population mean ([section 4.5](IMPLEMENTATION.md#45-other-designs-on-the-clean-data)).
   - Its prediction intervals are much too wide. The "80%" interval is 14 days wide and contains 98% of the targets ([section 4.6](IMPLEMENTATION.md#46-prediction-intervals)).
4. **A missed log, a long cycle and a pregnancy look the same.** The model only sees a long gap between two entries. There is no ground truth: nobody knows which logs were really missed, in the paper or here.
5. **Missed logs are modelled in a simple way.** Each woman has one probability of missing a log, the same for all her cycles, and each period start is missed independently of the others. A real user can track well for a year and then stop for months. Also, recorded cycles longer than 90 days are removed, so the model never sees the heaviest cases.
6. **The usual cycle length of a woman is fixed.** For the model, all the cycles of a woman vary around one value, and their order does not matter. But cycles change during life: with age (same study as in point 1), and after events like a pregnancy or a change of birth control.

### 5.2 Other variables

The model predicts from cycle lengths only. Here are the other variables I would look at, in four groups.

| Group | Variables | How they could help |
| --- | --- | --- |
| About the person | Age, BMI, ethnicity, contraception, life stage (after a pregnancy, breastfeeding), known conditions such as PCOS | They change the usual cycle length. The model could start from a different place for each person, instead of one starting point for everyone |
| About the current cycle | Stress, physical effort, illness, travel, sleep, weight change | They can explain why this cycle is longer or shorter than the person's usual one |
| Signals from the body during the cycle | Symptoms and flow tracked in the app, body temperature, ovulation tests | They help to find the day of ovulation. Once it is known, the rest of the cycle is easier to predict |
| About the use of the app | Days since the app was last opened, how often the person logs anything | They help to tell a missed log from a real delay. If the person opened the app every day and logged other things, a missing period is probably not a missed log |

Some resources:
- Age, ethnicity and BMI: the Apple Women's Health Study quoted in 5.1. Another study of 124,648 app users found that the mean cycle length goes down by 0.18 day per year of age between 25 and 45 ([Bull et al., 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6710244/)).
- Stress and lifestyle: the same study lists them among the factors that may affect cycles. Studies on Clue data found a small, temporary increase in cycle length after a COVID-19 infection or vaccination ([Clue research page](https://helloclue.com/landing/scientific-research)).
- Ovulation: the variation in cycle length comes mainly from the timing of ovulation (Bull et al., 2019). This is why a signal that locates ovulation helps so much.
- Use of the app: this is the paper's own idea, adherence, pushed one step further.

## 6. Embedding the model in an iOS app

**I would run the predictions locally on the phone**, mainly to avoid sending sensitive health data to a server.

### Training and prediction

The model would be trained beforehand on a server, on a separate dataset. No user data is needed for this. The result is just four population parameters (κ, γ, α and β), which can be included directly in the app.

For each user, the app would use these parameters and the user's recorded cycle history to estimate which values of λ (usual cycle length) and π (probability of missing a log) are the most likely. It tries many pairs of values, and the pairs that explain the history better get more weight in the prediction of the next recorded period start.

Because the calculations are relatively simple, I would implement them directly in Swift. The app would not need an internet connection to make predictions.

### Performance and daily updates

I tested the authors' code on my laptop (MacBook Pro, Apple M5 Pro chip with 15 cores, 24 GB of memory, macOS 26.4.1). For a woman with 12 recorded cycles, calculating predictions for days 0 to 89 took between 25 and 45 milliseconds using 20,000 sampled parameter pairs and allowing for missed logs. I have not tested it on an iPhone, but an estimate for an iPhone 16 (A18 chip, 8 GB of memory) is 50 to 100 milliseconds, so the computation should be manageable.

The prediction needs to change whenever a new period start is logged, but also as more days pass without a log. In the paper, the prediction is updated every day in this way. This daily update does not need a new calculation each day: the prediction for a given day depends only on the user's history and on the number of days since the last logged period start. Since iOS does not guarantee daily background execution, I would calculate and store the predictions for all the coming days in advance, each time a period start is logged. When the user opens the app, it displays the prediction stored for the current day, so the prediction still changes from one day to the next.

Reminders could also be scheduled in advance using local notifications, with neutral text to avoid exposing sensitive information on the lock screen.

### Data privacy

Another important consideration is **how the app handles sensitive information beyond the model itself**.

For example, in 2021 the US Federal Trade Commission (FTC) finalised a settlement with [Flo Health](https://www.ftc.gov/news-events/news/press-releases/2021/06/ftc-finalizes-order-flo-health-fertility-tracking-app-shared-sensitive-health-data-facebook-google), after alleging that the period-tracking app had shared sensitive user information with third-party marketing and analytics services, including Facebook and Google.

I would therefore be particularly careful about integrating third-party SDKs, which could transmit information even if the model runs locally. I would also protect the locally stored data using iOS encryption and avoid including sensitive information in analytics or logs.

The goal would be to keep both the prediction and the user's cycle history on the device, without requiring a server for the app's core functionality.

[How the model predicts](IMPLEMENTATION.md#42-method-step-by-step) · [Prediction code](assignment/ragged.py) · [The authors' model](src/prediction/poisson_with_skipped_cycles_models.py)

---

## 7. Suggestions

From my work and analysis, I feel that my setup and my data were not enough to evaluate the model properly, or even to get an accurate picture of how it behaves. With 134 regular women, the model had almost nothing to correct and it tied with the mean. Where it did better, I had simulated the missed logs with the model's own assumption. So I saw the case where the model has little to add and its best case, but not the real one: app users with real missed logs.

I would suggest the following. The first two points are about the evaluation, the next two about the model and the last one about the app.

1. **Test the model on real missed logs.** The first thing I would do is get data from a real tracking app, by asking Clue for a data use agreement. A smaller step is the Utah dataset (581 women, shorter histories, more variable cycles), which I plan to add as a second cohort. It has no known missed logs either, but its cycles are more variable and its histories are short, which is where the population should help the most.
2. **Compare with a baseline that also updates.** In the paper, the mean baseline keeps the same prediction during the whole cycle. A mean that simply never predicts a day that has already passed has an RMSE of 19.61 days on day 40, instead of 27.14 ([section 4.7](IMPLEMENTATION.md#47-day-by-day)). The model still wins, but the fair gap is smaller. I would also always give the median error next to the RMSE, because a few women decide the RMSE ([section 4.3](IMPLEMENTATION.md#43-result-on-the-clean-data)).
3. **Replace the Poisson distribution.** The same authors published a follow-up paper with a more flexible model, which fits the mean and the variance of the cycle lengths separately to give calibrated predictions ([Urteaga et al., 2021](https://proceedings.mlr.press/v149/urteaga21a.html)). Its code is already in the repository (`src/prediction/generalized_poisson_with_skipped_cycles_models.py`). I would train it on the same data and compare. It should help with the two problems of point 3 in section 5.1: the pull towards the population mean and the prediction intervals.
4. **Use more than cycle lengths.** A recent paper from the same group trains a much larger model on everything that more than 1.2 million Clue users tracked, not only cycle lengths ([Linzmayer et al., 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13251539/)). What it learns does better than baseline methods on forecasting tasks. It can also generate realistic synthetic data, which could help with the fact that real data is not public. A smaller first step is possible on my data: the Fehring file already has the age, the BMI, the estimated day of ovulation and the length of the period, in the columns I did not use.
5. **Ask the user.** When the model thinks that a log was probably missed, the app can ask "Did you have a period that you did not log?". The paper suggests this kind of alert. The answer corrects the person's history. It also gives what is missing today: real information about missed logs.

---

## 8. AI usage

- Ideation + initial research: Claude Fable 5.2 + GPT Astra 6.2
- Planning of the coding implementation: Claude Fable 5.2
- Codebase implemented by Claude Opus 5.5
- Grammar review of my report: Claude Opus 5.5

I checked the code

- **Against the authors' code.** On a table where both apply, my training loss equals the authors' loss exactly.
- **Against a known answer.** I trained on simulated people whose numbers I had chosen, and the model found them again (a mean cycle of 29.95 days for a true value of 30.00). On the original data, the model's prediction equals the exact formula for all 134 women, within 0.05 day.
- **Against a second calculation.** The loss matches an independent SciPy computation, and the mean baseline is recomputed without my code.
- **Against leaks.** A check confirms that the cycle to predict never reaches any method.

These checks are in `assignment/tests/`.
