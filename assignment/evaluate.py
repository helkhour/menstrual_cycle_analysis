#!/usr/bin/env python3
"""Step 4 of the assignment: predict each woman's last recorded cycle and keep the predictions.

For every dataset, each woman's target (her last recorded cycle) is predicted from her
history (her earlier recorded cycles). The target is never given to any method.

Methods
    mean                    mean of her history. The baseline of the brief.
    median                  median of her history.
    population_mean         one number for everyone: the mean of all history cycles of the dataset.
    model_logged            the model, next period start assumed logged (s = 0).
    model_missed_possible   the model, a missed log is possible in the next cycle (s >= 0).
    closed_form             (kappa + sum of her lengths) / (gamma + number of her cycles): the exact
                            answer of the model when no log is ever missed. A cross-check on clean data.

The model's predictions use the fitted numbers of train.py, the authors' predict() on its
per-day path, and N_DRAWS draws.

Four designs
    main        every dataset: numbers fitted on all the histories, each woman predicted from her history.
    unseen      clean data, 5 folds: the numbers are fitted on the other women only.
    window      clean data, the paper's design: the last 11 cycles of the women who have them,
                10 as history and 1 as target. Fitted twice: with the authors' fit() exactly as
                configured, and with our fit.
    shortened   clean data: the history is cut to its last 1, 2, 3, 5 or 10 cycles before predicting.

Input
    assignment/data/processed/cycles_with_skips.csv, skips_per_woman.csv   from inject_skips.py
    assignment/results/training/population_numbers.json                    from train.py

Output
    assignment/data/processed/predictions.csv            one row per woman and dataset (not in git)
    assignment/data/processed/predictions_designs.csv    one row per woman and extra design (not in git)
    assignment/results/evaluation/day_by_day.csv         squared errors summed per dataset and day

Run from the repository root, after train.py (about 8 minutes):
    .venv/bin/python -I assignment/evaluate.py
"""
import argparse
import contextlib
import io
import json
import multiprocessing
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd

PROCESSED_DIR = HERE / "data" / "processed"
TRAINING_DIR = HERE / "results" / "training"
EVALUATION_DIR = HERE / "results" / "evaluation"

N_DRAWS = 20000  # draws used for every prediction (the repository's config uses 500 for training)
DAYS = np.arange(0, 46)  # days of the running cycle at which the prediction is updated
QUANTILES = (0.025, 0.10, 0.25, 0.75, 0.90, 0.975)  # bounds of the 95%, 80% and 50% prediction intervals
N_FOLDS = 5
WINDOW_HISTORY = 10
SHORTENED_LENGTHS = (1, 2, 3, 5, 10)
CLEAN = ("A", "history_only", 0)


# ---------------------------------------------------------------- one woman -> her descriptive columns


def describe_woman(woman):
    history = woman.history
    differences = np.abs(np.diff(history))
    return {
        "woman_id": woman.woman_id,
        "n_history": int(history.size),
        "history_mean": float(history.mean()),
        "history_median": float(np.median(history)),
        "history_sd": float(history.std(ddof=1)) if history.size > 1 else np.nan,
        # median cycle length difference (CLD), computed on the history only
        "history_median_cld": float(np.median(differences)) if differences.size else np.nan,
        "target": int(woman.target),
        "target_n_biological": int(woman.target_n_biological),
        "history_has_missed_log": int((woman.history_n_biological > 1).any()),
        "true_pi": float(woman.true_pi),
    }


def quantiles_from_distribution(distribution):
    """Smallest length whose cumulative probability reaches each level of QUANTILES."""
    cumulative = np.cumsum(distribution, axis=1)
    return {q: (cumulative >= q - 1e-12).argmax(axis=1) for q in QUANTILES}


def predict_women(model, women, numbers, with_days=False):
    """All predictions for a list of women. Only woman.history is read, never woman.target."""
    import ragged

    groups = ragged.group_by_history_length(women)
    days = DAYS if with_days else np.array([0])
    logged, distribution_logged = ragged.predict_by_day(
        model, women, groups, s_predict=0, days=days, n_draws=N_DRAWS, with_distribution=True
    )
    missed, distribution_missed = ragged.predict_by_day(
        model, women, groups, s_predict=ragged.REPO_SETTINGS["s_predict"], days=days, n_draws=N_DRAWS, with_distribution=True
    )
    all_history = np.concatenate([w.history for w in women])
    columns = {
        "pred_mean": np.array([w.history.mean() for w in women]),
        "pred_median": np.array([np.median(w.history) for w in women]),
        "pred_population_mean": np.full(len(women), all_history.mean()),
        "pred_model_logged": logged[:, 0],
        "pred_model_missed_possible": missed[:, 0],
        "pred_closed_form": np.array(
            [(numbers["kappa"] + w.history.sum()) / (numbers["gamma"] + w.history.size) for w in women]
        ),
    }
    for name, distribution in (("logged", distribution_logged), ("missed_possible", distribution_missed)):
        for q, values in quantiles_from_distribution(distribution).items():
            columns[f"q{q * 1000:04.0f}_{name}"] = values
    return columns, (logged, missed)


def day_by_day_sums(women, logged, missed):
    """For each day t, over the women whose target is longer than t: number of women and sums of squared errors."""
    target = np.array([w.target for w in women], dtype=float)
    mean = np.array([w.history.mean() for w in women])
    median = np.array([np.median(w.history) for w in women])
    rows = []
    for column, day in enumerate(DAYS):
        running = target > day
        t = target[running]
        rows.append(
            {
                "day": int(day),
                "n_women": int(running.sum()),
                "sse_model_logged": float(((logged[running, column] - t) ** 2).sum()),
                "sse_model_missed_possible": float(((missed[running, column] - t) ** 2).sum()),
                # static: the baseline keeps its day-0 prediction, as in the paper
                "sse_mean_static": float(((mean[running] - t) ** 2).sum()),
                "sse_median_static": float(((median[running] - t) ** 2).sum()),
                # updated: the baseline never predicts a day that has already passed
                "sse_mean_updated": float(((np.maximum(mean[running], day + 1) - t) ** 2).sum()),
                "sse_median_updated": float(((np.maximum(median[running], day + 1) - t) ** 2).sum()),
            }
        )
    return rows


# ---------------------------------------------------------------- tasks, each runs in a worker process


def setup():
    warnings.filterwarnings("ignore")
    import torch

    import ragged

    torch.set_num_threads(1)
    return torch, ragged


def task_main(args):
    """Design "main" for one dataset."""
    scenario, variant, seed, numbers = args
    torch, ragged = setup()
    women, _ = ragged.load_dataset(scenario, variant, seed)
    model = ragged.model_with_numbers(numbers, numbers["s_max"])
    columns, (logged, missed) = predict_women(model, women, numbers, with_days=True)
    table = pd.DataFrame([describe_woman(w) for w in women]).assign(**columns)
    table.insert(0, "seed", seed)
    table.insert(0, "variant", variant)
    table.insert(0, "scenario", scenario)
    days = pd.DataFrame(day_by_day_sums(women, logged, missed))
    days.insert(0, "seed", seed)
    days.insert(0, "variant", variant)
    days.insert(0, "scenario", scenario)
    return "main", table, days


def fold_of_each_woman(n_women):
    """Fold number of each woman of the clean data, fixed by a seed."""
    order = np.random.default_rng(2024).permutation(n_women)
    folds = np.empty(n_women, dtype=int)
    folds[order] = np.arange(n_women) % N_FOLDS
    return folds


def task_unseen(fold):
    """Design "unseen": fit on the women of the other folds, predict the women of this fold."""
    torch, ragged = setup()
    women, _ = ragged.load_dataset(*CLEAN)
    folds = fold_of_each_woman(len(women))
    train = [w for w, f in zip(women, folds) if f != fold]
    test = [w for w, f in zip(women, folds) if f == fold]
    torch.manual_seed(fold)
    model = ragged.new_model()
    record = ragged.fit_grouped(model, ragged.group_by_history_length(train))
    numbers = record["numbers"]
    fitted = ragged.model_with_numbers(numbers)
    columns, _ = predict_women(fitted, test, numbers)
    table = pd.DataFrame([describe_woman(w) for w in test]).assign(**columns)
    table.insert(0, "detail", f"fold {fold}: fitted on {len(train)} other women, {record['epochs']} epochs")
    table.insert(0, "design", "unseen")
    return "design", table, None


def window_women(ragged):
    """The clean-data women with at least 11 cycles, cut to their last 10 history cycles."""
    women, _ = ragged.load_dataset(*CLEAN)
    kept = []
    for w in women:
        if w.history.size >= WINDOW_HISTORY:
            kept.append(
                ragged.Woman(
                    woman_id=w.woman_id,
                    history=w.history[-WINDOW_HISTORY:],
                    target=w.target,
                    history_n_biological=w.history_n_biological[-WINDOW_HISTORY:],
                    target_n_biological=w.target_n_biological,
                    true_pi=w.true_pi,
                )
            )
    return kept


def task_window(who):
    """Design "window": the paper's 10 + 1 cycles, fitted by the authors' fit() or by ours."""
    torch, ragged = setup()
    women = window_women(ragged)
    groups = ragged.group_by_history_length(women)
    table_10 = groups[WINDOW_HISTORY][0]
    settings = ragged.REPO_SETTINGS
    torch.manual_seed(0)
    model = ragged.new_model()
    if who == "authors":
        # The authors' fit() with the values of their config file, nothing changed.
        optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
        with contextlib.redirect_stdout(io.StringIO()):
            model.fit(
                table_10,
                optimizer=optimizer,
                criterion="nll_mc_per_individual",
                M=(1, settings["M"]),
                n_epochs=settings["n_epochs"],
                batch_size=100,
                loss_epsilon=settings["loss_epsilon"],
            )
        numbers = ragged.population_numbers(model)
        detail = f"authors' fit(), stopped after {model.n_epochs_conv} epochs"
    else:
        record = ragged.fit_grouped(model, groups)
        numbers = record["numbers"]
        detail = f"our fit, {record['epochs']} epochs"
    fitted = ragged.model_with_numbers(numbers)
    columns, _ = predict_women(fitted, women, numbers)
    table = pd.DataFrame([describe_woman(w) for w in women]).assign(**columns)
    detail += (
        f"; mean cycle {numbers['mean_cycle_days']:.2f}, spread between women {numbers['sd_between_women_days']:.2f}, "
        f"missed-log probability {numbers['mean_missed_log_probability']:.4f}"
    )
    table.insert(0, "detail", detail)
    table.insert(0, "design", f"window_{who}_fit")
    return "design", table, None


def task_shortened(args):
    """Design "shortened": keep only the last n cycles of the history, with the numbers of the main fit."""
    n_cycles, numbers = args
    torch, ragged = setup()
    women, _ = ragged.load_dataset(*CLEAN)
    long_enough = [w for w in women if w.history.size >= max(SHORTENED_LENGTHS)]
    cut = [
        ragged.Woman(
            woman_id=w.woman_id,
            history=w.history[-n_cycles:],
            target=w.target,
            history_n_biological=w.history_n_biological[-n_cycles:],
            target_n_biological=w.target_n_biological,
            true_pi=w.true_pi,
        )
        for w in long_enough
    ]
    model = ragged.model_with_numbers(numbers, numbers["s_max"])
    columns, _ = predict_women(model, cut, numbers)
    table = pd.DataFrame([describe_woman(w) for w in cut]).assign(**columns)
    table.insert(0, "detail", f"last {n_cycles} history cycles of the {len(cut)} women with at least {max(SHORTENED_LENGTHS)}")
    table.insert(0, "design", f"shortened_{n_cycles:02d}")
    return "design", table, None


def run(job):
    function, args = job
    return function(args)


def set_draws(n_draws):
    """Runs once in each worker process."""
    global N_DRAWS
    N_DRAWS = n_draws


def main():
    global N_DRAWS
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=8, help="number of parallel processes")
    parser.add_argument("--draws", type=int, default=N_DRAWS, help="draws per prediction; lower it only for a quick test")
    args = parser.parse_args()
    N_DRAWS = args.draws

    numbers = json.loads((TRAINING_DIR / "population_numbers.json").read_text())
    jobs = []
    for key, values in numbers.items():
        scenario, variant, seed = key.split("/")
        jobs.append((task_main, (scenario, variant, int(seed), values)))
    clean_numbers = numbers["/".join(str(part) for part in CLEAN)]
    jobs += [(task_unseen, fold) for fold in range(N_FOLDS)]
    jobs += [(task_window, who) for who in ("authors", "our")]
    jobs += [(task_shortened, (n, clean_numbers)) for n in SHORTENED_LENGTHS]
    # The jobs that fit a model take longest: start them first.
    jobs.sort(key=lambda job: job[0] not in (task_unseen, task_window))

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} jobs on {args.workers} processes, {N_DRAWS} draws per prediction", flush=True)
    start = time.perf_counter()
    main_tables, day_tables, design_tables = [], [], []
    with multiprocessing.get_context("spawn").Pool(args.workers, initializer=set_draws, initargs=(N_DRAWS,)) as pool:
        for done, (kind, table, days) in enumerate(pool.imap_unordered(run, jobs), start=1):
            if kind == "main":
                main_tables.append(table)
                day_tables.append(days)
            else:
                design_tables.append(table)
            if done % 10 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} jobs done, {time.perf_counter() - start:.0f} s", flush=True)

    predictions = pd.concat(main_tables).sort_values(["scenario", "variant", "seed", "woman_id"])
    predictions.to_csv(PROCESSED_DIR / "predictions.csv", index=False)
    designs = pd.concat(design_tables).sort_values(["design", "woman_id"])
    designs.to_csv(PROCESSED_DIR / "predictions_designs.csv", index=False)
    pd.concat(day_tables).sort_values(["scenario", "variant", "seed", "day"]).to_csv(
        EVALUATION_DIR / "day_by_day.csv", index=False
    )
    print(f"Wrote {len(predictions):,} predictions for {predictions.groupby(['scenario', 'variant', 'seed']).ngroups} datasets")
    print(f"Wrote {len(designs):,} predictions for the designs {sorted(designs['design'].unique())}")
    print(f"Done in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
