#!/usr/bin/env python3
"""Step 3 of the assignment: train the authors' model on every dataset.

Training fits four population numbers (kappa, gamma, alpha, beta) on the histories of
the women of one dataset. The target cycles are never used for training.

Three kinds of runs:
    main         one fit per dataset: the clean data (A) and scenarios B and C,
                 2 variants x 20 seeds each. 81 fits. These are the models used in Step 4.
    restart      the same fit repeated with 4 other random seeds, on 5 datasets.
                 Shows how much a fit changes when only the random draws change.
    sensitivity  one setting changed at a time, on 3 datasets.

Input
    assignment/data/processed/cycles_with_skips.csv   from inject_skips.py
    assignment/data/processed/skips_per_woman.csv     from inject_skips.py

Output, in assignment/results/training/
    fits.csv                  one row per fit
    population_numbers.json   the four numbers of each main fit, read by Step 4
    trajectories.csv          the path of the four numbers during 3 main fits

Run from the repository root, after inject_skips.py (about 15 minutes):
    .venv/bin/python -I assignment/train.py
"""
import argparse
import json
import multiprocessing
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # so that `import ragged` works in isolated mode

import numpy as np
import pandas as pd

RESULTS_DIR = HERE / "results" / "training"

SCENARIOS_WITH_MISSED_LOGS = ("B", "C")
VARIANTS = ("history_only", "anywhere")
N_SEEDS = 20

# Datasets used for the restart and sensitivity runs.
REFERENCE_DATASETS = [("A", "history_only", 0), ("B", "history_only", 0), ("C", "history_only", 0)]
RESTART_DATASETS = REFERENCE_DATASETS + [("B", "anywhere", 0), ("C", "anywhere", 0)]
DATASETS_WITH_TRAJECTORY = set(REFERENCE_DATASETS)


def task(kind, label, dataset, run=0, **changes):
    scenario, variant, seed = dataset
    return {"kind": kind, "label": label, "scenario": scenario, "variant": variant, "seed": seed, "run": run, **changes}


def build_tasks():
    tasks = [task("main", "main", ("A", "history_only", 0))]
    for scenario in SCENARIOS_WITH_MISSED_LOGS:
        for variant in VARIANTS:
            for seed in range(N_SEEDS):
                tasks.append(task("main", "main", (scenario, variant, seed)))

    for dataset in RESTART_DATASETS:
        for run in range(1, 5):
            tasks.append(task("restart", "main", dataset, run=run))

    for dataset in REFERENCE_DATASETS:
        # The authors' stopping rule, five times: it stops by chance.
        for run in range(5):
            tasks.append(task("sensitivity", "authors_stopping_rule", dataset, run=run, stopping="authors"))
        # No stopping rule, the authors' maximum of 1000 epochs.
        tasks.append(task("sensitivity", "1000_epochs_no_rule", dataset, stopping="none"))
        # Other starting values: the paper's, and its two flatter alternatives.
        tasks.append(task("sensitivity", "start_paper_180_6_2_20", dataset, kappa=180.0, gamma=6.0, alpha=2.0, beta=20.0))
        tasks.append(task("sensitivity", "start_60_2_0.01_0.1", dataset, kappa=60.0, gamma=2.0, alpha=0.01, beta=0.1))
        tasks.append(task("sensitivity", "start_60_2_1_1", dataset, kappa=60.0, gamma=2.0, alpha=1.0, beta=1.0))
        # More Monte Carlo draws per step.
        tasks.append(task("sensitivity", "draws_2000", dataset, M=2000))
        # More missed starts allowed inside one recorded cycle.
        tasks.append(task("sensitivity", "max_skips_100", dataset, s_max=100, check_draws=1000))

    # Keep recorded cycles longer than 90 days (the paper removes them).
    for dataset in REFERENCE_DATASETS[1:]:
        tasks.append(task("sensitivity", "keep_cycles_over_90_days", dataset, max_cycle_days=None))

    # The paper's settings: its starting values, 100 skips, 1000 draws.
    for dataset in REFERENCE_DATASETS[:2]:
        tasks.append(
            task(
                "sensitivity",
                "paper_settings",
                dataset,
                kappa=180.0,
                gamma=6.0,
                alpha=2.0,
                beta=20.0,
                s_max=100,
                M=1000,
                check_draws=1000,
            )
        )
    return tasks


def run_task(t):
    """One fit. Runs in a worker process."""
    warnings.filterwarnings("ignore")
    import torch

    import ragged

    settings = dict(ragged.REPO_SETTINGS)
    for name in ("kappa", "gamma", "alpha", "beta", "s_max", "M"):
        if name in t:
            settings[name] = t[name]
    # The few fits with 100 missed starts are about 20 times heavier; give them more threads.
    torch.set_num_threads(3 if settings["s_max"] * settings["M"] >= 50000 else 1)
    max_cycle_days = t.get("max_cycle_days", ragged.MAX_CYCLE_DAYS)
    check_draws = t.get("check_draws", 5000)

    women, info = ragged.load_dataset(t["scenario"], t["variant"], t["seed"], max_cycle_days=max_cycle_days)
    groups = ragged.group_by_history_length(women)

    torch.manual_seed(t["run"])
    model = ragged.new_model(settings)
    record = ragged.fit_grouped(
        model, groups, stopping=t.get("stopping", "fixed_draws"), n_draws=settings["M"], check_draws=check_draws
    )
    numbers = record["numbers"]
    last = record["last_numbers"]
    fitted_model = ragged.model_with_numbers(numbers, settings["s_max"])

    history_members = np.concatenate([w.history_n_biological for w in women])
    row = {
        "kind": t["kind"],
        "label": t["label"],
        "scenario": t["scenario"],
        "variant": t["variant"],
        "seed": t["seed"],
        "run": t["run"],
        "stopping": record["stopping"],
        "start_kappa": settings["kappa"],
        "start_gamma": settings["gamma"],
        "start_alpha": settings["alpha"],
        "start_beta": settings["beta"],
        "s_max": settings["s_max"],
        "draws": settings["M"],
        "max_cycle_days": max_cycle_days if max_cycle_days is not None else "none",
        "women": info["women_after"],
        "history_cycles": info["history_cycles_after"],
        "cycles_removed_over_max_days": info["cycles_removed_too_long"],
        "women_removed_fewer_than_3_cycles": info["women_removed_fewer_than_3_cycles"],
        # Truth, known because the missed logs are simulated.
        "true_share_history_cycles_with_missed_log": float((history_members > 1).mean()),
        "true_mean_pi": float(np.mean([w.true_pi for w in women])),
        "epochs": record["epochs"],
        "stopped_by_rule": record["stopped_by_rule"],
        "seconds": round(record["seconds"], 1),
        "final_loss_fixed_draws": ragged.fixed_draws_nll(fitted_model, groups, n_draws=check_draws),
        "fixed_draws": check_draws,
        "numbers_are": record["numbers_are"],
        **numbers,
        # The same three quantities at the last epoch, to see what the averaging changes.
        "last_mean_cycle_days": last["mean_cycle_days"],
        "last_sd_between_women_days": last["sd_between_women_days"],
        "last_mean_missed_log_probability": last["mean_missed_log_probability"],
    }
    trajectory = None
    if t["kind"] == "main" and (t["scenario"], t["variant"], t["seed"]) in DATASETS_WITH_TRAJECTORY:
        every = 10
        epochs = np.arange(every, record["epochs"] + 1, every)
        path = record["trajectory"][epochs - 1]
        smooth_loss = np.array([record["losses"][max(0, e - 50) : e].mean() for e in epochs])
        trajectory = pd.DataFrame(
            {
                "scenario": t["scenario"],
                "variant": t["variant"],
                "seed": t["seed"],
                "epoch": epochs,
                "training_loss_mean_last_50": smooth_loss,
                "kappa": path[:, 0],
                "gamma": path[:, 1],
                "alpha": path[:, 2],
                "beta": path[:, 3],
            }
        )
        checks = pd.DataFrame(record["checks"], columns=["epoch", "loss_fixed_draws"])
        trajectory = trajectory.merge(checks, on="epoch", how="left")
    return row, trajectory


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=10, help="number of parallel processes")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks()
    # Start the slow fits first so they do not finish last.
    tasks.sort(key=lambda t: -(t.get("s_max", 10) * t.get("M", 500)))
    print(f"{len(tasks)} fits on {args.workers} processes", flush=True)

    start = time.perf_counter()
    rows, trajectories = [], []
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for done, (row, trajectory) in enumerate(pool.imap_unordered(run_task, tasks), start=1):
            rows.append(row)
            if trajectory is not None:
                trajectories.append(trajectory)
            if done % 10 == 0 or done == len(tasks):
                print(f"  {done}/{len(tasks)} fits done, {time.perf_counter() - start:.0f} s", flush=True)

    fits = pd.DataFrame(rows).sort_values(["kind", "label", "scenario", "variant", "seed", "run"]).reset_index(drop=True)
    fits.to_csv(RESULTS_DIR / "fits.csv", index=False)

    main_fits = fits[fits["kind"] == "main"]
    numbers = {
        f"{r.scenario}/{r.variant}/{r.seed}": {
            "kappa": r.kappa,
            "gamma": r.gamma,
            "alpha": r.alpha,
            "beta": r.beta,
            "s_max": int(r.s_max),
            "women": int(r.women),
            "epochs": int(r.epochs),
        }
        for r in main_fits.itertuples()
    }
    (RESULTS_DIR / "population_numbers.json").write_text(json.dumps(numbers, indent=2) + "\n")
    pd.concat(trajectories).sort_values(["scenario", "epoch"]).to_csv(RESULTS_DIR / "trajectories.csv", index=False)

    print(f"Wrote {len(fits)} fits to {RESULTS_DIR / 'fits.csv'} in {time.perf_counter() - start:.0f} s")
    not_converged = main_fits[~main_fits["stopped_by_rule"]]
    print(f"Main fits that reached the maximum number of epochs without meeting the rule: {len(not_converged)}")


if __name__ == "__main__":
    main()
