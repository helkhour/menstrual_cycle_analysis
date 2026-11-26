#!/usr/bin/env python3
"""Step 2 of the assignment: clean the Fehring / Marquette menstrual cycle data.

Input
    assignment/data/raw/FedCycleData071012.csv   downloaded by hand, see assignment/DATA.md

Output
    assignment/data/processed/cycles_clean.csv   one row per kept cycle
    assignment/data/processed/women.csv          one row per kept woman
    assignment/results/cleaning_report.json      every count quoted in REPORT.md
    assignment/results/cohort_flow.md            women and cycles left after each rule
    assignment/results/summary_table.md          summary in the format of the paper's Table 1

Run from the repository root:
    .venv/bin/python -I assignment/clean_data.py

The rules are applied in the order R0 to R6. Each rule is one function below.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_RAW = HERE / "data" / "raw" / "FedCycleData071012.csv"
PROCESSED_DIR = HERE / "data" / "processed"
RESULTS_DIR = HERE / "results"

# SHA-256 of the file published by Marquette University (see assignment/DATA.md).
EXPECTED_SHA256 = "9fa76583129db58af44adb21a0612217b207120fb61d478fb343a61291732a89"

# R4: a recorded cycle outside this range is removed. The upper bound is the paper's rule.
MIN_CYCLE_DAYS = 10
MAX_CYCLE_DAYS = 90

# R5: two cycles of history plus one cycle to predict.
MIN_CYCLES_PER_WOMAN = 3


def counts(df):
    """Number of women and number of cycles in a table with one row per cycle."""
    return int(df["woman_id"].nunique()), int(len(df))


def r0_check_file(path, allow_other_file):
    """R0. Confirm that the raw file is the published one, by its SHA-256."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256 and not allow_other_file:
        raise SystemExit(
            f"R0 failed: {path} has SHA-256 {digest}, expected {EXPECTED_SHA256}.\n"
            "Download the file again (assignment/DATA.md) or pass --allow-other-file."
        )
    return digest


def r1_select_and_type(path):
    """R1. Keep four columns and give them a type.

    woman_id      text     from ClientID
    cycle_number  integer  from CycleNumber, the cycle's rank in the woman's record
    cycle_length  integer  from LengthofCycle, in days
    age           number   from Age, filled on the first row of each woman only
    """
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df = pd.DataFrame(
        {
            "file_row": np.arange(len(raw)) + 2,  # line number in the CSV, header is line 1
            "woman_id": raw["ClientID"].str.strip(),
            "cycle_number": raw["CycleNumber"].str.strip(),
            "cycle_length": raw["LengthofCycle"].str.strip(),
            "age": pd.to_numeric(raw["Age"].str.strip(), errors="coerce"),
        }
    )
    for column in ("cycle_number", "cycle_length"):
        not_integer = ~df[column].str.fullmatch(r"\d+")
        if not_integer.any():
            rows = df.loc[not_integer, "file_row"].tolist()
            raise SystemExit(f"R1 failed: {column} is not a whole number on CSV lines {rows}")
        df[column] = df[column].astype(int)
    if (df["woman_id"] == "").any():
        raise SystemExit("R1 failed: empty ClientID")
    return df


def r2_drop_repeated_rows(df):
    """R2. Remove rows that repeat a (woman, cycle number) pair already seen.

    The first occurrence in the file is kept. The function also reports whether each
    removed row carried the same cycle length as the row that was kept.
    """
    key = ["woman_id", "cycle_number"]
    repeated = df.duplicated(key, keep="first")
    kept = df[~repeated]
    removed = df[repeated].merge(
        kept[key + ["cycle_length", "file_row"]], on=key, suffixes=("_removed", "_kept")
    )
    different = removed[removed["cycle_length_removed"] != removed["cycle_length_kept"]]
    info = {
        "rows_removed": int(repeated.sum()),
        "women_affected": sorted(df.loc[repeated, "woman_id"].unique().tolist()),
        "csv_lines_kept": sorted(int(n) for n in removed["file_row_kept"]),
        "csv_lines_removed": sorted(int(n) for n in removed["file_row_removed"]),
        "removed_rows_with_same_length": int(len(removed) - len(different)),
        "removed_rows_with_different_length": [
            {
                "woman_id": r.woman_id,
                "cycle_number": int(r.cycle_number),
                "length_kept": int(r.cycle_length_kept),
                "length_removed": int(r.cycle_length_removed),
                "csv_line_kept": int(r.file_row_kept),
                "csv_line_removed": int(r.file_row_removed),
            }
            for r in different.itertuples()
        ],
    }
    assert not kept.duplicated(key).any()
    return kept.copy(), info


def r3_keep_last_unbroken_run(df):
    """R3. Order each woman's cycles and keep her most recent unbroken run.

    A run is unbroken when cycle numbers increase by exactly 1. A break can hide a
    pregnancy or a pause in charting, so cycles before the last break are removed.
    """
    df = df.sort_values(["woman_id", "cycle_number"], kind="stable").copy()
    step = df.groupby("woman_id")["cycle_number"].diff()
    is_break = step.notna() & (step != 1)
    run_id = is_break.groupby(df["woman_id"]).cumsum()
    last_run = run_id.groupby(df["woman_id"]).transform("max")
    keep = run_id == last_run
    not_starting_at_1 = int((df.groupby("woman_id")["cycle_number"].min() != 1).sum())
    info = {
        "breaks_found": int(is_break.sum()),
        "women_with_a_break": int(df.loc[is_break, "woman_id"].nunique()),
        "women_whose_record_does_not_start_at_cycle_1": not_starting_at_1,
        "cycles_removed": int((~keep).sum()),
    }
    return df[keep].copy(), info


def r4_drop_implausible_lengths(df):
    """R4. Remove cycles shorter than MIN_CYCLE_DAYS or longer than MAX_CYCLE_DAYS."""
    too_short = df["cycle_length"] < MIN_CYCLE_DAYS
    too_long = df["cycle_length"] > MAX_CYCLE_DAYS
    info = {"too_short": int(too_short.sum()), "too_long": int(too_long.sum())}
    return df[~(too_short | too_long)].copy(), info


def r5_require_minimum_cycles(df):
    """R5. Keep women with at least MIN_CYCLES_PER_WOMAN cycles."""
    n = df.groupby("woman_id")["cycle_length"].transform("size")
    info = {
        "women_removed": int(df.loc[n < MIN_CYCLES_PER_WOMAN, "woman_id"].nunique()),
        "cycles_removed": int((n < MIN_CYCLES_PER_WOMAN).sum()),
    }
    return df[n >= MIN_CYCLES_PER_WOMAN].copy(), info


def r6_mark_history_and_target(df):
    """R6. Number each woman's cycles 1..n and mark the last one as the target.

    history : cycles 1 .. n-1, given to the model
    target  : cycle n, the one to predict
    """
    df = df.sort_values(["woman_id", "cycle_number"], kind="stable").copy()
    df["cycle_index"] = df.groupby("woman_id").cumcount() + 1
    n = df.groupby("woman_id")["cycle_index"].transform("max")
    df["is_target"] = (df["cycle_index"] == n).astype(int)
    return df


def mean_sd_median(values):
    values = np.asarray(values, dtype=float)
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)) if values.size > 1 else float("nan"),
        "median": float(np.median(values)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def build_women_table(df):
    """One row per woman: size of her record and how regular it is."""
    rows = []
    for woman_id, group in df.groupby("woman_id", sort=True):
        lengths = group.sort_values("cycle_index")["cycle_length"].to_numpy()
        history = lengths[:-1]
        ages = group["age"].dropna()
        rows.append(
            {
                "woman_id": woman_id,
                "n_cycles": int(lengths.size),
                "n_history": int(history.size),
                "age": float(ages.iloc[0]) if len(ages) else np.nan,
                "mean_length": float(lengths.mean()),
                "sd_length": float(lengths.std(ddof=1)),
                # CLD = cycle length difference, the paper's measure of regularity:
                # absolute difference between two consecutive cycle lengths.
                "median_cld": float(np.median(np.abs(np.diff(lengths)))),
                "history_mean": float(history.mean()),
                "target_length": int(lengths[-1]),
            }
        )
    return pd.DataFrame(rows)


def summarise(df, women):
    """Numbers for the summary table and for the limits discussion."""
    lengths = df["cycle_length"].to_numpy()
    ages = women["age"].dropna().to_numpy()
    grand_mean = float(lengths.mean())
    return {
        "women": int(len(women)),
        "cycles": int(len(df)),
        "cycles_per_woman": mean_sd_median(women["n_cycles"]),
        "cycle_length_days": mean_sd_median(lengths),
        "age_years": mean_sd_median(ages) if ages.size else None,
        "women_with_age": int(ages.size),
        "women_aged_21_to_33": int(((ages >= 21) & (ages <= 33)).sum()),
        "history_cycles_per_woman": mean_sd_median(women["n_history"]),
        "women_with_at_least_11_cycles": int((women["n_cycles"] >= 11).sum()),
        "women_with_at_least_28_cycles": int((women["n_cycles"] >= 28).sum()),
        "cycles_longer_than_35_days": int((lengths > 35).sum()),
        "cycles_longer_than_45_days": int((lengths > 45).sum()),
        "cycles_shorter_than_21_days": int((lengths < 21).sum()),
        "within_woman_sd_days": mean_sd_median(women["sd_length"]),
        "between_woman_sd_of_means_days": float(women["mean_length"].std(ddof=1)),
        # A Poisson distribution has variance equal to its mean, so the standard
        # deviation it implies for one woman's cycles is the square root of the mean.
        "poisson_implied_sd_days": float(np.sqrt(grand_mean)),
        "median_cld_days": mean_sd_median(women["median_cld"]),
        "target_length_days": mean_sd_median(women["target_length"]),
    }


def fmt(stat, digits=2):
    return f"{stat['mean']:.{digits}f} ± {stat['sd']:.{digits}f}, {stat['median']:.{digits}f}"


def line_ranges(numbers):
    """[47, 48, 49, 60] -> '47–49, 60'."""
    numbers = sorted(numbers)
    ranges, start, previous = [], numbers[0], numbers[0]
    for n in numbers[1:] + [None]:
        if n is not None and n == previous + 1:
            previous = n
            continue
        ranges.append(str(start) if start == previous else f"{start}–{previous}")
        start = previous = n
    return ", ".join(ranges)


def repeated_rows_identical_on_every_column(path):
    """Among the rows removed by R2, how many equal their first copy on every column of the raw file."""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    raw = raw.apply(lambda column: column.str.strip())
    key = ["ClientID", "CycleNumber"]
    repeated = raw.duplicated(key, keep="first")
    first = raw[~repeated].set_index(key)
    other_columns = [c for c in raw.columns if c not in key]
    identical = 0
    for _, row in raw[repeated].iterrows():
        kept = first.loc[(row["ClientID"], row["CycleNumber"])]
        identical += int((kept[other_columns] == row[other_columns]).all())
    return identical, len(raw.columns)


def what_each_rule_found(r2, r3, r4, r5, lengths_before_r4, identical, n_columns):
    """Sentences for the second part of cohort_flow.md."""
    found = []
    if r2["rows_removed"]:
        women = ", ".join(f"`{w}`" for w in r2["women_affected"])
        text = (
            f"**R2 removed {r2['rows_removed']} rows.** The women {women} appear twice in the file: the whole block of "
            f"their rows is repeated. First copies are at lines {line_ranges(r2['csv_lines_kept'])} of the raw file, "
            f"second copies at lines {line_ranges(r2['csv_lines_removed'])}. "
            f"{identical} of the {r2['rows_removed']} repeated rows are identical to the first copy on all {n_columns} columns. "
            f"{r2['removed_rows_with_same_length']} of the {r2['rows_removed']} have the same cycle length."
        )
        for item in r2["removed_rows_with_different_length"]:
            text += (
                f" One cycle length differs: `{item['woman_id']}`, cycle {item['cycle_number']}, {item['length_kept']} days in the "
                f"first copy and {item['length_removed']} in the second."
            )
        found.append(text + " The first copy is kept.")
        found.append(
            "**Why R2 matters.** Without it, the last cycle of these women is a copy of a cycle that is already in their "
            "history. The model would be tested on a value it has seen."
        )
    else:
        found.append("**R2 removed nothing.** No (woman, cycle number) pair is repeated.")
    if r3["cycles_removed"] == 0 and r3["women_whose_record_does_not_start_at_cycle_1"] == 0:
        found.append("**R3 removed nothing.** Every woman's cycle numbers run from 1 without a break.")
    else:
        found.append(
            f"**R3 removed {r3['cycles_removed']} cycles.** {r3['women_with_a_break']} women have a break in their cycle numbers; "
            f"{r3['women_whose_record_does_not_start_at_cycle_1']} records do not start at cycle 1."
        )
    removed_r4 = r4["too_short"] + r4["too_long"]
    if removed_r4 == 0:
        found.append(
            f"**R4 removed nothing.** Cycle lengths range from {int(lengths_before_r4.min())} to {int(lengths_before_r4.max())} days."
        )
    else:
        found.append(f"**R4 removed {removed_r4} cycles:** {r4['too_short']} too short, {r4['too_long']} too long.")
    found.append(
        f"**R5 removed {r5['women_removed']} women and {r5['cycles_removed']} cycles.** These women have fewer than "
        f"{MIN_CYCLES_PER_WOMAN} cycles."
    )
    return found


def write_cohort_flow(flow, found, path):
    lines = [
        "# Cohort flow",
        "",
        "Women and cycles left after each cleaning rule (`assignment/clean_data.py`).",
        "",
        "| Rule | What it does | Women | Cycles | Women removed | Cycles removed |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    previous = None
    for step in flow:
        removed_w = "" if previous is None else previous["women"] - step["women"]
        removed_c = "" if previous is None else previous["cycles"] - step["cycles"]
        lines.append(
            f"| {step['rule']} | {step['what']} | {step['women']} | {step['cycles']} | {removed_w} | {removed_c} |"
        )
        previous = step
    lines += ["", "## What each rule found", ""]
    lines += [f"- {sentence}" for sentence in found]
    path.write_text("\n".join(lines) + "\n")


def write_summary_table(summary, path):
    age = summary["age_years"]
    lines = [
        "# Summary of the cleaned data",
        "",
        "Same layout as Table 1 of the paper. Values are n, or mean ± standard deviation, median.",
        "",
        "| Summary statistic | Cleaned Fehring data | Paper, selected cohort (first 11 cycles) |",
        "| --- | --- | --- |",
        f"| Total number of women | {summary['women']} | 186 106 |",
        f"| Total number of cycles | {summary['cycles']} | 2 047 166 |",
        f"| Number of cycles per woman | {fmt(summary['cycles_per_woman'])} | 11.00 ± 0.00, 11.00 |",
        f"| Cycle length, days | {fmt(summary['cycle_length_days'])} | 30.71 ± 7.90, 29.00 |",
        f"| Age, years ({summary['women_with_age']} women with a recorded age) | {fmt(age)} | 25.59 ± 3.61, 25.00 |",
        "",
        "Standard deviations use the sample formula (n − 1).",
    ]
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW, help="path to the raw CSV")
    parser.add_argument(
        "--allow-other-file",
        action="store_true",
        help="do not stop when the raw file's SHA-256 differs from the published file",
    )
    args = parser.parse_args()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    flow = []

    def record(rule, what, df):
        women, cycles = counts(df)
        flow.append({"rule": rule, "what": what, "women": women, "cycles": cycles})

    sha256 = r0_check_file(args.raw, args.allow_other_file)

    df = r1_select_and_type(args.raw)
    record("R1", "Raw file: keep woman, cycle number, cycle length, age; check types", df)

    df, r2 = r2_drop_repeated_rows(df)
    record("R2", "Remove rows that repeat a (woman, cycle number) pair", df)

    df, r3 = r3_keep_last_unbroken_run(df)
    record("R3", "Keep each woman's most recent unbroken run of cycle numbers", df)

    lengths_before_r4 = df["cycle_length"]
    df, r4 = r4_drop_implausible_lengths(df)
    record("R4", f"Remove cycles shorter than {MIN_CYCLE_DAYS} or longer than {MAX_CYCLE_DAYS} days", df)

    df, r5 = r5_require_minimum_cycles(df)
    record("R5", f"Keep women with at least {MIN_CYCLES_PER_WOMAN} cycles", df)

    df = r6_mark_history_and_target(df)
    record("R6", "Mark the last cycle as the target, the earlier ones as history", df)

    women = build_women_table(df)
    summary = summarise(df, women)

    df[["woman_id", "cycle_index", "cycle_length", "is_target"]].to_csv(
        PROCESSED_DIR / "cycles_clean.csv", index=False
    )
    women.to_csv(PROCESSED_DIR / "women.csv", index=False)

    report = {
        "raw_file": args.raw.name,
        "raw_sha256": sha256,
        "sha256_matches_published_file": sha256 == EXPECTED_SHA256,
        "flow": flow,
        "R2_repeated_rows": r2,
        "R3_numbering": r3,
        "R4_implausible_lengths": r4,
        "R5_minimum_cycles": r5,
        "summary": summary,
    }
    (RESULTS_DIR / "cleaning_report.json").write_text(json.dumps(report, indent=2) + "\n")
    identical, n_columns = repeated_rows_identical_on_every_column(args.raw)
    found = what_each_rule_found(r2, r3, r4, r5, lengths_before_r4, identical, n_columns)
    write_cohort_flow(flow, found, RESULTS_DIR / "cohort_flow.md")
    write_summary_table(summary, RESULTS_DIR / "summary_table.md")

    print(f"Raw file SHA-256 matches the published file: {report['sha256_matches_published_file']}")
    for step in flow:
        print(f"{step['rule']}: {step['women']:>4} women, {step['cycles']:>5} cycles  | {step['what']}")
    print(f"R2 detail: {r2['rows_removed']} rows removed for women {r2['women_affected']}")
    for item in r2["removed_rows_with_different_length"]:
        print(f"R2 detail: differing copy {item}")
    print(f"R3 detail: {r3}")
    print(f"R4 detail: {r4}")
    print(f"R5 detail: {r5}")
    print(f"Wrote {PROCESSED_DIR / 'cycles_clean.csv'} and {PROCESSED_DIR / 'women.csv'}")
    print(f"Wrote {RESULTS_DIR / 'cohort_flow.md'}, summary_table.md, cleaning_report.json")


if __name__ == "__main__":
    main()
