# My notes on the paper

- [Li et al. (2022), *A predictive model for next cycle start date that accounts for adherence in menstrual self-tracking*](https://pmc.ncbi.nlm.nih.gov/articles/PMC8714275/)

## What is the model predicting?

- The input is one person’s past recorded cycle lengths, in days.
- The model predicts the length of the gap until her next logged period start. Adding that length to her last logged start gives the predicted date.
- Adherence means how consistently she logs her periods.
- Figure 1 helped me here. She has two cycles of 27 and 35 days. If she forgets to log the period in between, the app sees one gap of 62 days.
- So there are two things to learn about her. How long are her cycles usually? How likely is she to miss a log?

## Which data did the authors use?

- Clue, 2015 to 2018. About 117 million entries from 378,694 users.
- The authors find each period start from the bleeding entries. Bleeding heavier than spotting counts. They allow a one-day break within a period.
- A period longer than 10 days is treated as an outlier. The cycle length is the number of days from one period start to the next.
- The authors keep users aged 21 to 33 who use neither hormonal birth control nor an IUD. They exclude cycles flagged as atypical and gaps longer than 90 days.
- After selection, 186,106 users had more than 11 tracked cycles. The authors use the first 10 cycles from each person to train the model and keep the 11th to test it.

## How I understand the model

- λ is the person’s usual biological cycle length. π is her probability of missing a log. s counts the missed starts in one recorded gap.
- The length of one biological cycle follows a Poisson distribution. If her usual length is 30 days and she misses one start, the recorded gap is two cycles, about 60 days on average.
- Why hierarchical? The model learns four numbers that describe how cycle lengths and logging habits vary across users. That gives it a starting point for someone with little history.
- For one person, it tries different pairs of λ and π. The pairs that explain her past lengths better get more weight in the prediction.
- The authors compare two predictions. With s = 0, they assume the next start will be logged. With s ≥ 0, the model allows for a missed log.
- On day 40 with no new entry, a 30-day prediction is already in the past. The model averages over the lengths still possible and updates the chance of a missed log.

## Does it beat the mean in the paper?

- The baseline is the mean of each person’s first 10 cycles. The authors compare the prediction with the recorded length of her 11th cycle. They also try the median and three neural networks.
- Table 2 gives the root mean square error (RMSE) in days for the model that allows missed logs.
  - Day 0 — 7.38 for the model, 7.50 for the mean. Very close.
  - Day 40 — 11.77 for the model, 21.92 for the mean. Only cycles still without a new entry count here. The mean is still giving its day-0 prediction.
- Figure 5 groups people by how much their cycle lengths change from one cycle to the next. The authors take the absolute difference between consecutive lengths, then the median for each person. More variable histories were generally harder to predict.

## Limits I’d keep in mind

- Back to the 62 days. From the dates alone, I can’t tell what actually happened. This is why the authors also use simulated data, where they know which logs were missed.
- The results describe a particular group of Clue users. The 1.6-day RMSE mentioned in the paper comes from a separate study of athletes, on standard cycles only.
- Other things I’d want to look at are stress, changes in contraception and symptoms the person already tracks.

## AI use

- I used Claude Code to organise my reading notes and Codex to edit them and check the study details and numbers against the paper.
