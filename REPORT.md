# Predicting the next period start with the model of Li et al. (2022)

Take-home assignment, Proton Care internship.

Paper: Li K, Urteaga I, Shea A, Vitzthum VJ, Wiggins CH, Elhadad N. *A predictive model for next cycle start date that accounts for adherence in menstrual self-tracking.* J Am Med Inform Assoc. 2022;29(1):3–11. https://pmc.ncbi.nlm.nih.gov/articles/PMC8714275/

Code: this repository is a fork of https://github.com/iurteaga/menstrual_cycle_analysis. My work is in `assignment/` and in this file.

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

I started with 1,665 rows for 159 women. I removed 16 repeated entries, checked that the cycle numbers were consecutive and kept women with at least two cycles of history and one to predict. That left **134 women and 1,610 cycles**. Their cycles were quite regular, and the file does not tell me which period starts they missed. To test that part of the model, I hid some starts myself. Hiding the start between a 24-day cycle and another 24-day cycle gives one recorded gap of 48 days.

![Distribution of cycle lengths, number of cycles per woman and variation within each woman](assignment/results/figures/data_overview.png)

*Figure 2.1. A cycle lasted 29.3 days on average. Panel C shows how much the lengths varied for each woman. The median of those standard deviations was 2.2 days.*

Here is one woman's cleaned history. The last column marks the cycle to predict. For her, that means using 27, 27 and 25 days to predict the fourth cycle.

| `woman_id` | `cycle_index` | `cycle_length` | `is_target` |
| --- | ---: | ---: | ---: |
| nfp8069 | 1 | 27 | 0 |
| nfp8069 | 2 | 27 | 0 |
| nfp8069 | 3 | 25 | 0 |
| nfp8069 | 4 | 39 | 1 |

[Cleaning rules and simulation details](IMPLEMENTATION.md#2-preparing-the-data) · [Cleaning script](assignment/clean_data.py) · [Missed-log simulation](assignment/inject_skips.py)

## 3. Training the model

I trained the authors' model on each woman's earlier recorded cycles, keeping her last cycle aside to evaluate the prediction later. On the cleaned Fehring data, this meant 1,476 history cycles from 134 women.

The model assumes that each woman has a usual cycle length (λ) and a probability of missing a log (π). Training does not estimate a fixed λ and π for every woman. It learns four numbers that describe the population: κ and γ for usual cycle lengths, and α and β for missed-log probabilities. At prediction time, the model combines these population patterns with one woman's own history.

This matters for long recorded gaps. A 58-day gap could be one long biological cycle or two cycles of roughly 29 days with a missed log between them. The model considers both possibilities rather than automatically treating every recorded gap as one biological cycle.

I used the authors' code without changing the model itself. Their functions expect everyone to have the same number of history cycles, but my women had between 2 and 44. I therefore grouped women by history length, calculated the loss for each group and added the losses together. This keeps the same training objective while using all the available histories.

I also changed the stopping rule. With the original rule, five runs stopped after 5 to 29 steps, while the parameters were still moving. Because each step uses random draws, the loss can look unchanged by chance. Instead, I checked it every 250 steps using the same draws each time, and averaged the fitted values over the final 250 steps.

I trained on the unmodified data, which is the cleaned data with no period start hidden (scenario A), and on two simulated scenarios. A woman misses 9% of her period starts on average in scenario B, and 20% in scenario C. I repeated each scenario 20 times with different random draws. As in the paper, I removed recorded cycles longer than 90 days before training.

On the unmodified data, the model learned a mean usual cycle length of **29.4 days**, a spread of **2.3 days** between women and a missed-log probability of 0.0004, close to zero. With simulated missed logs, the fitted probability increased while the mean cycle length stayed near 29.4 days. In scenario B, the model estimated a missed-log probability of about 7.3–7.4% on average, close to the simulated share in the histories after filtering (7.5–7.6%). It did not mistake the longer recorded gaps for longer biological cycles.

![Training loss, mean cycle length, spread between women and missed-log probability across training steps](assignment/results/figures/training_convergence.png)

*Figure 3.1. Training on the unmodified data (A) and the two simulated scenarios (B and C), one run each. In panel 3, the vertical line shows where the original stopping rule stopped, while the estimate was still changing.*

[Training settings and repeat runs](IMPLEMENTATION.md#3-training-the-model) · [Training script](assignment/train.py) · [Code for histories of different lengths](assignment/ragged.py)

## 4. Does my model beat the baseline?

**On the unmodified data, no.** With simulated missed logs, it depends on where the missing starts occur and on what we predict.

For every woman, I used her earlier recorded cycles to predict her last recorded cycle. I compared the model with the mean and median of her history, and with the population mean, which gives everyone the same prediction. I used the root mean square error (RMSE) in days to measure error; it gives larger mistakes more weight.

The model has two prediction modes. **Model (logged)** assumes the next period start will be logged and predicts one biological cycle. **Model (missed possible)** also allows an unlogged period start and predicts the gap until the next recorded start. I tested both because they are not predicting exactly the same thing.

### Where I hid the logs

In addition to the unmodified data, I tested two versions of each simulated dataset:

- `history_only`: Period starts may be hidden in the earlier history, but not at the start of the final cycle. The target is therefore one biological cycle.
- `anywhere`: The start of the final cycle may also be hidden. The target can then contain two or more biological cycles.

For example, take four biological cycle lengths: 26, 27, 28, 29 days. With `history_only`, the history might become 53, 28, while the target remains 29. With `anywhere`, the history might remain 26, 27, while the target becomes 57 (28 + 29). So the two versions change not only the data used to predict, but potentially the correct answer too.

### Results

The table gives RMSE in days at day 0, the day the cycle starts. The simulated rows show scenario B, with an average simulated missed-log probability of about 9% before filtering. Each simulated row combines 20 runs.

| Data | Woman's mean | Woman's median | Population mean | Model (logged) | Model (missed possible) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unmodified | 3.17 | 3.15 | 3.96 | 3.18 | 3.18 |
| `history_only` | 5.58 | 4.23 | 4.56 | **3.18** | 3.89 |
| `anywhere` | 9.85 | 9.84 | 9.67 | 9.66 | **9.31** |

*Bold values show the prediction mode that matches the target in each simulated version.*

On the unmodified data, the model's RMSE was 3.18 days, against 3.17 for the woman's own mean. They were effectively tied. These women's cycles were quite regular, so their own means already worked well. The 95% interval for the difference in RMSE was −0.29 to +0.29 day.

With `history_only`, hiding earlier starts makes the woman's mean too high: two cycles of about 29 days can appear as one 58-day gap. The model can account for this. When predicting one biological cycle, it kept an RMSE of 3.18 days, against 5.58 for the woman's mean. The other model mode had an RMSE of 3.89 days because it also allowed a missed log in a target that was guaranteed to contain none.

With `anywhere`, the target itself can be much longer. About 8% of the targets in scenario B contained a missed log, and these large errors dominated RMSE. The model that allows missed logs improved RMSE from 9.85 to 9.31 days. The gain was smaller because no method could know in advance which particular target would contain a missed log. This is closer to what a tracking app faces in practice.

I also tested a higher missed-log rate (scenario C). The pattern was the same: a large gain when only history was affected, and a much smaller gain when the target could be affected too. The full results are in the [implementation details](IMPLEMENTATION.md#44-results-with-simulated-missed-logs).

### Limits of this evaluation

I had only 134 women from one study. Five women accounted for 43% of the baseline's squared error, so a few difficult cases strongly influenced RMSE. The population parameters were also fitted on these women's earlier cycles. As a check, I fitted them on other women only; the conclusion on the unmodified data did not change.

Finally, I know where logs were missed only in my simulations. I simulated missing starts according to the model's assumptions, so these results show how it performs when those assumptions hold. They do not show that real app users miss logs in the same way.

[Evaluation methods and additional results](IMPLEMENTATION.md#4-evaluating-the-predictions) · [Prediction script](assignment/evaluate.py) · [RMSE calculation](assignment/report_evaluation.py)

## 5. Limits of the model and other variables

### 5.1 Limits of the model

1. **The model depends on the population it learned from.** The four numbers describe the people in the training data. In the paper, these people are Clue users between 21 and 33 years old with natural cycles. In my work, they are 134 women from a natural family planning study. But cycles are not the same in every population. The Apple Women's Health Study (12,608 participants in the US) found that cycles get shorter with age until 50, and that they are on average 1.6 days longer for Asian participants and 0.7 day longer for Hispanic participants than for white non-Hispanic participants ([Li et al., 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10226714/)). The Clue data of the paper comes from users on several continents, but Clue does not collect ethnicity, and the model learns one single set of four numbers for everyone. So for a person who is not like the training population, the model starts from the wrong place. This matters most for a new user: with 2 cycles of history.
2. **The model only uses cycle lengths.** Even though it is not the goal of the paper, the model does not include anything else that affects cycles, like stress or physical effort. The authors say it themselves: they do not use the symptoms tracked in Clue, and they have no information on events that disrupt cycles, like a pregnancy. Section 5.2 lists the variables that could be added.
3. **The Poisson assumption makes the model too unsure about each woman.** A Poisson distribution has a variance equal to its mean. For a cycle of 29.3 days, it assumes that one woman's cycles vary with a standard deviation of 5.4 days. In our data the median is 2.2 days, and 95% of the women vary less than 5.4 days (Figure 2.1, panel C). I saw two consequences in the evaluation:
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

Not started.

---

## 7. Suggestions

1. **Test the model on real missed logs.** My real data has no labels for missed logs, so I simulated them. The first thing I would do is get data from a real tracking app, by asking Clue for a data use agreement. A smaller step is the Utah dataset (581 women, shorter histories, more variable cycles), which I plan to add as a second cohort. It has no known missed logs either, but its cycles are more variable and its histories are short, which is where the population should help the most.
2. **Replace the Poisson distribution.** The same authors published a follow-up paper with a more flexible model, which fits the mean and the variance of the cycle lengths separately to give calibrated predictions ([Urteaga et al., 2021](https://proceedings.mlr.press/v149/urteaga21a.html)). Its code is already in the repository (`src/prediction/generalized_poisson_with_skipped_cycles_models.py`). I would train it on the same data and compare. It should help with the two problems of point 3 in section 5.1: the pull towards the population mean and the prediction intervals.
3. **Use more than cycle lengths.** A recent paper from the same group trains a much larger model on everything that more than 1.2 million Clue users tracked, not only cycle lengths ([Linzmayer et al., 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13251539/)). What it learns does better than baseline methods on forecasting tasks. It can also generate realistic synthetic data, which could help with the fact that real data is not public. A smaller first step is possible on my data: the Fehring file already has the age, the BMI, the estimated day of ovulation and the length of the period, in the columns I did not use.
4. **Compare with a baseline that also updates.** In the paper, the mean baseline keeps the same prediction during the whole cycle. A mean that simply never predicts a day that has already passed has an RMSE of 19.61 days on day 40, instead of 27.14 ([section 4.7](IMPLEMENTATION.md#47-day-by-day)). The model still wins, but the fair gap is smaller. I would also always give the median error next to the RMSE, because a few women decide the RMSE ([section 4.3](IMPLEMENTATION.md#43-result-on-the-clean-data)).
5. **Ask the user.** When the model thinks that a log was probably missed, the app can ask "Did you have a period that you did not log?". The paper suggests this kind of alert. The answer corrects the person's history. It also gives what is missing today: real information about missed logs.

---

## 8. AI usage

Ideation + inital research : Claude Fable 5.2 + GPT Astra 6.2
Planning of the coding implementation : Claude Fable 5.2
Codebase implemented by Claude Opus 5.5
Grammatic review of my report : Claude Opus 5.5 
