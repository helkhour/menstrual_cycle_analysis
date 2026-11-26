#!/usr/bin/env python3
"""Step 2 of the assignment: add simulated missed logs to the cleaned data.

The cleaned data has no missed logs, so the behaviour the paper models is absent.
This script creates it. A missed log is a period start that happened but was not
recorded. When a start is missing, the two cycles around it are recorded as one
cycle whose length is their sum (Figure 1 of the paper: 27 + 35 = 62 days).

Procedure, for each woman with biological cycle lengths x_1 .. x_n:
    1. Draw her probability of missing a log:   pi ~ Beta(a, b).
    2. Her record contains n - 1 period starts between two cycles (start of cycle 2 .. n).
       Each of these starts is missed with probability pi, independently.
    3. Merge the cycles on both sides of every missed start. The result is her
       recorded cycle lengths.

Scenarios (a, b):
    A  no missed log               the cleaned data, unchanged
    B  Beta(2, 20), mean 0.09      the values the authors use to simulate data
    C  Beta(2, 8),  mean 0.20      a heavier case

Variants:
    history_only   the start of the last cycle is always logged, so the target
                   (the last recorded cycle) is one biological cycle
    anywhere       the start of the last cycle can be missed too, so the target
                   can itself be a merged cycle

Both variants of a given scenario and seed use the same random draws. They differ
only at the start of the last cycle.

Input
    assignment/data/processed/cycles_clean.csv          from clean_data.py

Output
    assignment/data/processed/cycles_with_skips.csv     one row per recorded cycle
    assignment/data/processed/skips_per_woman.csv       one row per woman and simulation, with the truth
    assignment/results/skip_simulation_summary.md       what each scenario looks like
    assignment/results/skip_simulation_summary.json     same numbers, for the report and the tests

Run from the repository root, after clean_data.py:
    .venv/bin/python -I assignment/inject_skips.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROCESSED_DIR = HERE / "data" / "processed"
RESULTS_DIR = HERE / "results"

# scenario -> (a, b) of the Beta distribution, or None for "no missed log"
SCENARIOS = {"A": None, "B": (2.0, 20.0), "C": (2.0, 8.0)}
VARIANTS = ("history_only", "anywhere")
N_SEEDS = 20


def merge_cycles(lengths, missed):
    """Merge the cycles on both sides of every missed period start.

    lengths : biological cycle lengths x_1 .. x_n
    missed  : n - 1 booleans; missed[k] is True when the start of cycle k + 2 was not logged
    Returns : recorded cycle lengths, and for each one the number of biological cycles it contains
    """
    lengths = np.asarray(lengths, dtype=int)
    missed = np.asarray(missed, dtype=bool)
    assert missed.size == lengths.size - 1
    recorded, members = [], []
    total, count = int(lengths[0]), 1
    for k in range(1, lengths.size):
        if missed[k - 1]:
            total += int(lengths[k])
            count += 1
        else:
            recorded.append(total)
            members.append(count)
            total, count = int(lengths[k]), 1
    recorded.append(total)
    members.append(count)
    return np.array(recorded, dtype=int), np.array(members, dtype=int)


def simulate_one(cycles_by_woman, scenario, variant, seed):
    """One simulated dataset. Returns (rows per recorded cycle, rows per woman)."""
    beta_params = SCENARIOS[scenario]
    # One random stream per (seed, scenario). It does not depend on the variant.
    rng = np.random.default_rng(np.random.SeedSequence([seed, ord(scenario)]))
    cycle_rows, woman_rows = [], []
    for woman_id, lengths in cycles_by_woman.items():
        n = len(lengths)
        if beta_params is None:
            pi = 0.0
            missed = np.zeros(n - 1, dtype=bool)
        else:
            pi = float(rng.beta(*beta_params))
            missed = rng.random(n - 1) < pi
        if variant == "history_only":
            missed = missed.copy()
            missed[-1] = False  # the start of the last cycle is always logged
        recorded, members = merge_cycles(lengths, missed)
        for index, (length, count) in enumerate(zip(recorded, members), start=1):
            cycle_rows.append(
                (scenario, variant, seed, woman_id, index, int(length), int(count), int(index == len(recorded)))
            )
        woman_rows.append(
            (
                scenario,
                variant,
                seed,
                woman_id,
                pi,
                n,
                int(missed.sum()),
                len(recorded),
                len(recorded) - 1,
                int(lengths[-1]),
                int(recorded[-1]),
                int(members[-1]),
            )
        )
    return cycle_rows, woman_rows


def describe(cycles, women):
    """Numbers that show what one (scenario, variant) looks like, averaged over seeds."""
    history = cycles[cycles["is_target"] == 0]
    target = cycles[cycles["is_target"] == 1]
    starts_available = int((women["n_biological_cycles"] - 1).sum())
    return {
        "seeds": int(women["seed"].nunique()),
        "share_of_starts_missed": float(women["n_missed_starts"].sum() / starts_available),
        "share_of_recorded_history_cycles_with_a_missed_start": float((history["n_biological_cycles"] > 1).mean()),
        "share_of_women_with_a_missed_start_in_history": float(
            history.groupby(["seed", "woman_id"])["n_biological_cycles"].max().gt(1).mean()
        ),
        "share_of_targets_with_a_missed_start": float((target["n_biological_cycles"] > 1).mean()),
        "recorded_cycle_length_mean": float(cycles["recorded_length"].mean()),
        "recorded_cycle_length_sd": float(cycles["recorded_length"].std(ddof=1)),
        "recorded_cycle_length_max": int(cycles["recorded_length"].max()),
        # The paper removes cycles longer than 90 days. The simulation keeps them; this
        # share shows how many recorded cycles that rule would remove.
        "share_of_recorded_cycles_longer_than_90_days": float((cycles["recorded_length"] > 90).mean()),
        "recorded_history_cycles_per_woman_mean": float(women["n_recorded_history_cycles"].mean()),
        "women_left_with_no_recorded_history_per_seed": float(
            (women["n_recorded_history_cycles"] == 0).groupby(women["seed"]).sum().mean()
        ),
        "women_left_with_one_recorded_history_cycle_per_seed": float(
            (women["n_recorded_history_cycles"] == 1).groupby(women["seed"]).sum().mean()
        ),
    }


def write_summary_md(summary, path):
    lines = [
        "# Simulated missed logs",
        "",
        "What each scenario looks like (`assignment/inject_skips.py`). Shares are averaged over the seeds.",
        "",
        "| Scenario | Variant | Seeds | Starts missed | Recorded history cycles with a missed start | Women with a missed start in history | Targets with a missed start | Recorded length, mean ± SD (max) | Recorded cycles longer than 90 days |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for key, s in summary.items():
        scenario, variant = key.split("/")
        lines.append(
            f"| {scenario} | {variant} | {s['seeds']} | {s['share_of_starts_missed']:.1%} | "
            f"{s['share_of_recorded_history_cycles_with_a_missed_start']:.1%} | "
            f"{s['share_of_women_with_a_missed_start_in_history']:.1%} | "
            f"{s['share_of_targets_with_a_missed_start']:.1%} | "
            f"{s['recorded_cycle_length_mean']:.1f} ± {s['recorded_cycle_length_sd']:.1f} ({s['recorded_cycle_length_max']}) | "
            f"{s['share_of_recorded_cycles_longer_than_90_days']:.2%} |"
        )
    path.write_text("\n".join(lines) + "\n")


def main():
    clean = pd.read_csv(PROCESSED_DIR / "cycles_clean.csv").sort_values(["woman_id", "cycle_index"])
    cycles_by_woman = {
        woman_id: group["cycle_length"].to_numpy() for woman_id, group in clean.groupby("woman_id", sort=True)
    }

    all_cycles, all_women = [], []
    for scenario in SCENARIOS:
        seeds = range(1) if SCENARIOS[scenario] is None else range(N_SEEDS)
        for variant in VARIANTS:
            for seed in seeds:
                cycle_rows, woman_rows = simulate_one(cycles_by_woman, scenario, variant, seed)
                all_cycles.extend(cycle_rows)
                all_women.extend(woman_rows)

    cycles = pd.DataFrame(
        all_cycles,
        columns=[
            "scenario",
            "variant",
            "seed",
            "woman_id",
            "recorded_index",
            "recorded_length",
            "n_biological_cycles",
            "is_target",
        ],
    )
    women = pd.DataFrame(
        all_women,
        columns=[
            "scenario",
            "variant",
            "seed",
            "woman_id",
            "pi",
            "n_biological_cycles",
            "n_missed_starts",
            "n_recorded_cycles",
            "n_recorded_history_cycles",
            "biological_target_length",
            "recorded_target_length",
            "target_n_biological_cycles",
        ],
    )

    cycles.to_csv(PROCESSED_DIR / "cycles_with_skips.csv", index=False)
    women.to_csv(PROCESSED_DIR / "skips_per_woman.csv", index=False)

    summary = {}
    for (scenario, variant), cycle_group in cycles.groupby(["scenario", "variant"], sort=True):
        woman_group = women[(women["scenario"] == scenario) & (women["variant"] == variant)]
        summary[f"{scenario}/{variant}"] = describe(cycle_group, woman_group)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "skip_simulation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_summary_md(summary, RESULTS_DIR / "skip_simulation_summary.md")

    print(f"Wrote {len(cycles):,} recorded cycles and {len(women):,} woman rows to {PROCESSED_DIR}")
    for key, s in summary.items():
        print(
            f"{key:<15} starts missed {s['share_of_starts_missed']:.1%} | "
            f"women with a missed start in history {s['share_of_women_with_a_missed_start_in_history']:.1%} | "
            f"targets with a missed start {s['share_of_targets_with_a_missed_start']:.1%} | "
            f"recorded length {s['recorded_cycle_length_mean']:.1f} ± {s['recorded_cycle_length_sd']:.1f} "
            f"(max {s['recorded_cycle_length_max']}) | "
            f"women with 0 / 1 recorded history cycle per seed: "
            f"{s['women_left_with_no_recorded_history_per_seed']:.2f} / "
            f"{s['women_left_with_one_recorded_history_cycle_per_seed']:.2f}"
        )


if __name__ == "__main__":
    main()
