#!/usr/bin/env python3
"""Checks for Step 2 (data cleaning and simulated missed logs).

Run from the repository root, after clean_data.py and inject_skips.py:
    .venv/bin/python -I assignment/tests/test_step2.py

Each check prints PASS and what it verified. The script stops at the first failure.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ASSIGNMENT = Path(__file__).resolve().parent.parent
PROCESSED = ASSIGNMENT / "data" / "processed"
RESULTS = ASSIGNMENT / "results"


def load(name):
    """Import assignment/<name>.py by path."""
    spec = importlib.util.spec_from_file_location(name, ASSIGNMENT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


clean_data = load("clean_data")
inject_skips = load("inject_skips")


def passed(message):
    print(f"PASS  {message}")


# ---------------------------------------------------------------- cleaning rules on small examples


def test_r2_keeps_first_copy_of_repeated_rows():
    df = pd.DataFrame(
        {
            "file_row": [2, 3, 4, 5, 6],
            "woman_id": ["a", "a", "b", "a", "a"],
            "cycle_number": [1, 2, 1, 1, 2],
            "cycle_length": [28, 30, 27, 28, 31],
            "age": [np.nan] * 5,
        }
    )
    kept, info = clean_data.r2_drop_repeated_rows(df)
    assert kept["file_row"].tolist() == [2, 3, 4]
    assert info["rows_removed"] == 2 and info["women_affected"] == ["a"]
    assert info["removed_rows_with_same_length"] == 1
    assert info["removed_rows_with_different_length"][0]["length_kept"] == 30
    assert info["removed_rows_with_different_length"][0]["length_removed"] == 31
    passed("R2 keeps the first copy of a repeated (woman, cycle number) pair and reports copies that differ")


def test_r3_keeps_last_unbroken_run():
    df = pd.DataFrame(
        {
            "file_row": range(2, 9),
            "woman_id": ["a"] * 5 + ["b"] * 2,
            "cycle_number": [1, 2, 5, 6, 7, 1, 2],
            "cycle_length": [28, 29, 30, 31, 32, 26, 27],
            "age": [np.nan] * 7,
        }
    )
    kept, info = clean_data.r3_keep_last_unbroken_run(df)
    assert kept[kept["woman_id"] == "a"]["cycle_number"].tolist() == [5, 6, 7]
    assert kept[kept["woman_id"] == "b"]["cycle_number"].tolist() == [1, 2]
    assert info["breaks_found"] == 1 and info["cycles_removed"] == 2
    passed("R3 keeps the most recent unbroken run of cycle numbers")


def test_r4_and_r5_and_r6():
    df = pd.DataFrame(
        {
            "file_row": range(2, 10),
            "woman_id": ["a"] * 4 + ["b"] * 4,
            "cycle_number": [1, 2, 3, 4, 1, 2, 3, 4],
            "cycle_length": [28, 95, 5, 29, 27, 28, 29, 30],
            "age": [np.nan] * 8,
        }
    )
    kept, info = clean_data.r4_drop_implausible_lengths(df)
    assert info == {"too_short": 1, "too_long": 1}
    kept, info = clean_data.r5_require_minimum_cycles(kept)
    assert kept["woman_id"].unique().tolist() == ["b"] and info["women_removed"] == 1
    marked = clean_data.r6_mark_history_and_target(kept)
    assert marked["cycle_index"].tolist() == [1, 2, 3, 4]
    assert marked["is_target"].tolist() == [0, 0, 0, 1]
    passed("R4 removes lengths outside 10..90 days, R5 removes short records, R6 marks the last cycle as target")


# ---------------------------------------------------------------- the cleaned file


def test_cleaned_file():
    clean = pd.read_csv(PROCESSED / "cycles_clean.csv")
    report = json.loads((RESULTS / "cleaning_report.json").read_text())

    assert report["sha256_matches_published_file"] is True
    assert not clean.duplicated(["woman_id", "cycle_index"]).any()
    for woman_id, group in clean.groupby("woman_id"):
        index = group["cycle_index"].to_numpy()
        assert index.tolist() == list(range(1, len(index) + 1)), woman_id
        assert len(index) >= clean_data.MIN_CYCLES_PER_WOMAN, woman_id
        assert group["is_target"].tolist() == [0] * (len(index) - 1) + [1], woman_id
    assert clean["cycle_length"].between(clean_data.MIN_CYCLE_DAYS, clean_data.MAX_CYCLE_DAYS).all()

    last = report["flow"][-1]
    assert clean["woman_id"].nunique() == last["women"] == report["summary"]["women"]
    assert len(clean) == last["cycles"] == report["summary"]["cycles"]
    passed(
        f"cleaned file: {last['women']} women, {last['cycles']} cycles, no repeated cycle, "
        "indices 1..n, one target per woman (the last), lengths within 10..90 days"
    )

    # The four women repeated in the raw file appear once in the cleaned file.
    raw_flow = report["flow"][0]
    assert raw_flow["cycles"] - report["flow"][1]["cycles"] == report["R2_repeated_rows"]["rows_removed"] == 16
    for woman_id, expected in {"nfp8107": 8, "nfp8109": 3, "nfp8106": 3}.items():
        assert (clean["woman_id"] == woman_id).sum() == expected, woman_id
    assert "nfp8114" not in set(clean["woman_id"])  # 2 cycles once the repeat is removed, so R5 removes her
    passed("the 16 repeated rows are gone: nfp8107 has 8 cycles, nfp8109 and nfp8106 have 3, nfp8114 is removed by R5")


# ---------------------------------------------------------------- merging cycles


def test_merge_cycles_examples():
    recorded, members = inject_skips.merge_cycles([27, 35], [True])
    assert recorded.tolist() == [62] and members.tolist() == [2]  # Figure 1 of the paper
    recorded, members = inject_skips.merge_cycles([30, 28, 31, 29], [False, True, False])
    assert recorded.tolist() == [30, 59, 29] and members.tolist() == [1, 2, 1]
    recorded, members = inject_skips.merge_cycles([30, 28, 31, 29], [True, True, True])
    assert recorded.tolist() == [118] and members.tolist() == [4]
    recorded, members = inject_skips.merge_cycles([30, 28, 31], [False, False])
    assert recorded.tolist() == [30, 28, 31] and members.tolist() == [1, 1, 1]
    passed("merge_cycles reproduces the paper's example (27 + 35 = 62) and three other hand-computed cases")


# ---------------------------------------------------------------- the simulated files


def test_simulated_files():
    clean = pd.read_csv(PROCESSED / "cycles_clean.csv").sort_values(["woman_id", "cycle_index"])
    cycles = pd.read_csv(PROCESSED / "cycles_with_skips.csv")
    women = pd.read_csv(PROCESSED / "skips_per_woman.csv")
    key = ["scenario", "variant", "seed", "woman_id"]

    true_total = clean.groupby("woman_id")["cycle_length"].sum()
    true_n = clean.groupby("woman_id")["cycle_length"].size()
    true_target = clean[clean["is_target"] == 1].set_index("woman_id")["cycle_length"]

    # 1. Days are conserved: merging moves days between cycles, it never adds or removes any.
    recorded_total = cycles.groupby(key)["recorded_length"].sum().reset_index()
    assert (recorded_total["recorded_length"].to_numpy() == true_total.loc[recorded_total["woman_id"]].to_numpy()).all()
    passed("for every woman and simulation, recorded lengths sum to her biological lengths")

    # 2. Biological cycles are conserved, and each missed start removes exactly one recorded cycle.
    members_total = cycles.groupby(key)["n_biological_cycles"].sum().reset_index()
    assert (members_total["n_biological_cycles"].to_numpy() == true_n.loc[members_total["woman_id"]].to_numpy()).all()
    assert (women["n_recorded_cycles"] == women["n_biological_cycles"] - women["n_missed_starts"]).all()
    passed("recorded cycles = biological cycles − missed starts, for every woman and simulation")

    # 3. Exactly one target per woman and simulation, and it is the last recorded cycle.
    targets = cycles[cycles["is_target"] == 1]
    assert len(targets) == len(women)
    last_index = cycles.groupby(key)["recorded_index"].max().reset_index()
    merged = targets.merge(last_index, on=key, suffixes=("", "_last"))
    assert (merged["recorded_index"] == merged["recorded_index_last"]).all()
    passed("one target per woman and simulation, always the last recorded cycle")

    # 4. history_only: the target is one biological cycle, equal to the cleaned target.
    ho = targets[targets["variant"] == "history_only"]
    assert (ho["n_biological_cycles"] == 1).all()
    assert (ho["recorded_length"].to_numpy() == true_target.loc[ho["woman_id"]].to_numpy()).all()
    passed("history_only: every target is a single biological cycle and equals the cleaned target")

    # 5. Scenario A is the cleaned data.
    for variant in inject_skips.VARIANTS:
        a = cycles[(cycles["scenario"] == "A") & (cycles["variant"] == variant)].sort_values(
            ["woman_id", "recorded_index"]
        )
        assert a["recorded_length"].tolist() == clean["cycle_length"].tolist()
    passed("scenario A reproduces the cleaned data exactly")

    # 6. The two variants share their draws: identical except at the start of the last cycle.
    w = women.set_index(key)
    for scenario in ("B", "C"):
        ho_w = w.xs((scenario, "history_only"), level=("scenario", "variant"))
        an_w = w.xs((scenario, "anywhere"), level=("scenario", "variant"))
        assert np.allclose(ho_w["pi"], an_w.loc[ho_w.index, "pi"])
        extra = an_w.loc[ho_w.index, "n_missed_starts"] - ho_w["n_missed_starts"]
        assert extra.isin([0, 1]).all()
        assert (extra == (an_w.loc[ho_w.index, "target_n_biological_cycles"] > 1).astype(int)).all()
    passed("history_only and anywhere use the same draws and differ only at the start of the last cycle")

    # 7. The share of missed starts matches the mean of the Beta distribution.
    for scenario, (a_param, b_param) in (("B", (2.0, 20.0)), ("C", (2.0, 8.0))):
        an = women[(women["scenario"] == scenario) & (women["variant"] == "anywhere")]
        share = an["n_missed_starts"].sum() / (an["n_biological_cycles"] - 1).sum()
        expected = a_param / (a_param + b_param)
        assert abs(share - expected) < 0.015, (scenario, share, expected)
        assert abs(an["pi"].mean() - expected) < 0.01, (scenario, an["pi"].mean(), expected)
        passed(f"scenario {scenario}: {share:.3f} of starts missed, Beta mean {expected:.3f}")


def test_simulation_is_reproducible():
    clean = pd.read_csv(PROCESSED / "cycles_clean.csv").sort_values(["woman_id", "cycle_index"])
    by_woman = {w: g["cycle_length"].to_numpy() for w, g in clean.groupby("woman_id", sort=True)}
    first, _ = inject_skips.simulate_one(by_woman, "B", "anywhere", seed=3)
    again, _ = inject_skips.simulate_one(by_woman, "B", "anywhere", seed=3)
    other, _ = inject_skips.simulate_one(by_woman, "B", "anywhere", seed=4)
    assert first == again and first != other
    saved = pd.read_csv(PROCESSED / "cycles_with_skips.csv")
    saved = saved[(saved["scenario"] == "B") & (saved["variant"] == "anywhere") & (saved["seed"] == 3)]
    assert saved["recorded_length"].tolist() == [row[5] for row in first]
    passed("the same seed gives the same simulation, a different seed gives a different one")


if __name__ == "__main__":
    test_r2_keeps_first_copy_of_repeated_rows()
    test_r3_keeps_last_unbroken_run()
    test_r4_and_r5_and_r6()
    test_cleaned_file()
    test_merge_cycles_examples()
    test_simulated_files()
    test_simulation_is_reproducible()
    print("All Step 2 checks passed.")
