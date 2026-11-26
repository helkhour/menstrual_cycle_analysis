# Training data

## Source

Fehring, Richard J. *Menstrual Cycle Data* (2012). Marquette University, e-Publications@Marquette.

- Page: https://epublications.marquette.edu/data_nfp/7/
- File used: `FedCycleData071012.csv` (the page also offers an SPSS `.sav` version, not used here).
- Origin, as stated on the page: a randomized comparison of two internet-supported natural family planning methods. The data is anonymized.

## How to get the file

The Marquette site blocks scripted downloads (a request from `curl` receives a browser check, HTTP 403). The download is done by hand:

1. Open https://epublications.marquette.edu/data_nfp/7/ in a browser.
2. Under **Additional Files**, download **FedCycleData071012 (2).csv**.
3. Save it as `assignment/data/raw/FedCycleData071012.csv`.

`clean_data.py` checks the file before using it (rule R0). It stops if the SHA-256 is not:

```
9fa76583129db58af44adb21a0612217b207120fb61d478fb343a61291732a89
```

File size: 297,656 bytes. 1,665 rows, 80 columns, 159 women.

## What is in this repository

| Item | In git? | Why |
| --- | --- | --- |
| Raw file `assignment/data/raw/` | No | The Marquette page states no licence, so the file is linked, not redistributed. |
| Cleaned and simulated files `assignment/data/processed/` | No | Derived from the raw file. The scripts recreate them. |
| Tables and figures `assignment/results/` | Yes | Aggregate numbers only. |

## Columns used

| Column in the raw file | Name in the cleaned file | Meaning |
| --- | --- | --- |
| `ClientID` | `woman_id` | Anonymous identifier of one woman |
| `CycleNumber` | `cycle_index` (renumbered 1..n) | Rank of the cycle in her record |
| `LengthofCycle` | `cycle_length` | Cycle length in days |
| `Age` | `age` (in `women.csv`) | Age in years, filled on the first row of each woman only |

The other 76 columns (fertility signs, bleeding scores, demographics) are not used.

## Other datasets considered

| Dataset | Size | Decision |
| --- | --- | --- |
| Clue (the paper's data) | 186,106 users | Not public. |
| `data/cycle_length_data/cycle_lengths.npz` in the authors' repository | 5,000 × 11 | Simulated by the authors' code, not real data. To be used only to check that the code runs. |
| Najmabadi and Stanford, *Menstrual Cycles Length of Women in the USA and Canada, 1990–2013*, University of Utah Hive, doi:10.7278/S50d-4gxs-s4hj (CC BY-NC 3.0) | 581 women, 3,144 cycles with a length; ages 18–40, median 27 | Possible second cohort. Cycle lengths are more variable than in the Fehring file (SD 6.7 days, 92 cycles longer than 45 days). Records are short: 141 women have a break in their cycle numbering, and 352 women have at least 3 consecutive cycles (median 3). Not used so far. |
| mcPHASES, PhysioNet (2025) | 42 participants, two 3-month windows | Too few cycles per person. |
