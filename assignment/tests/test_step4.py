#!/usr/bin/env python3
"""Checks for Step 4 (evaluation).

Run from the repository root, after evaluate.py:
    .venv/bin/python -I assignment/tests/test_step4.py     about 1 minute

Each check prints PASS and what it verified. The script stops at the first failure.
"""
import copy
import csv
import json
import math
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ASSIGNMENT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ASSIGNMENT))

import numpy as np
import pandas as pd

import evaluate
import ragged
import report_evaluation

PROCESSED = ASSIGNMENT / "data" / "processed"
TRAINING = ASSIGNMENT / "results" / "training"
EVALUATION = ASSIGNMENT / "results" / "evaluation"
PREDICTION_COLUMNS = [f"pred_{m}" for m in report_evaluation.METHODS] + ["pred_closed_form"]


def passed(message):
    print(f"PASS  {message}", flush=True)


# ---------------------------------------------------------------- the measures


def test_measures_on_a_hand_example():
    # errors: +2, 0, -4
    m = report_evaluation.measures([30, 28, 31], [28, 28, 35])
    assert m["n"] == 3
    assert math.isclose(m["rmse"], math.sqrt((4 + 0 + 16) / 3))
    assert math.isclose(m["mae"], 2.0) and math.isclose(m["median_error"], 2.0)
    assert math.isclose(m["bias"], -2 / 3)
    assert math.isclose(m["within_1"], 1 / 3) and math.isclose(m["within_2"], 2 / 3) and math.isclose(m["within_3"], 2 / 3)
    passed("RMSE, MAE, median error, bias and the within-k-days shares match a hand-computed example")


def test_mean_baseline_recomputed_without_our_code():
    """Recompute the mean baseline from the cleaned file with plain Python, no pandas, no project code."""
    histories, targets = {}, {}
    with open(PROCESSED / "cycles_clean.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["is_target"] == "1":
                targets[row["woman_id"]] = int(row["cycle_length"])
            else:
                histories.setdefault(row["woman_id"], []).append(int(row["cycle_length"]))
    squared = []
    for woman_id, target in targets.items():
        mean = sum(histories[woman_id]) / len(histories[woman_id])
        squared.append((mean - target) ** 2)
    rmse = math.sqrt(sum(squared) / len(squared))

    predictions = pd.read_csv(PROCESSED / "predictions.csv")
    clean = predictions[predictions["scenario"] == "A"].set_index("woman_id")
    saved = report_evaluation.measures(clean["pred_mean"], clean["target"])["rmse"]
    assert len(squared) == len(clean) == 134
    assert math.isclose(rmse, saved, rel_tol=1e-12), (rmse, saved)

    shown = []
    for woman_id in list(targets)[:3]:
        mean = sum(histories[woman_id]) / len(histories[woman_id])
        assert math.isclose(mean, clean.loc[woman_id, "pred_mean"]) and targets[woman_id] == clean.loc[woman_id, "target"]
        shown.append(f"{woman_id}: mean of {len(histories[woman_id])} cycles {mean:.2f}, target {targets[woman_id]}")
    passed(f"mean baseline recomputed with plain Python: RMSE {rmse:.4f} on 134 women, equal to the saved value. " + "; ".join(shown))


# ---------------------------------------------------------------- no information from the target


def test_targets_never_reach_the_methods():
    numbers = json.loads((TRAINING / "population_numbers.json").read_text())["A/history_only/0"]
    women, _ = ragged.load_dataset("A", "history_only", 0)
    women = women[:25]
    changed = copy.deepcopy(women)
    for woman in changed:
        woman.target = 999
        woman.target_n_biological = 7
    model = ragged.model_with_numbers(numbers, numbers["s_max"])
    draws = evaluate.N_DRAWS
    evaluate.N_DRAWS = 2000
    try:
        first, _ = evaluate.predict_women(model, women, numbers)
        second, _ = evaluate.predict_women(model, changed, numbers)
    finally:
        evaluate.N_DRAWS = draws
    for name in first:
        assert np.array_equal(first[name], second[name]), name
    passed(f"changing every target changes none of the {len(first)} prediction columns: the methods only read the history")


def test_folds():
    folds = evaluate.fold_of_each_woman(134)
    assert sorted(np.bincount(folds).tolist()) == [26, 27, 27, 27, 27]
    assert np.array_equal(folds, evaluate.fold_of_each_woman(134))
    designs = pd.read_csv(PROCESSED / "predictions_designs.csv")
    unseen = designs[designs["design"] == "unseen"]
    assert len(unseen) == 134 and unseen["woman_id"].is_unique
    sizes = unseen.groupby("detail").size().tolist()
    assert sorted(sizes) == [26, 27, 27, 27, 27]
    for detail, group in unseen.groupby("detail"):
        assert f"fitted on {134 - len(group)} other women" in detail, detail
    passed("unseen design: 5 folds of 26 or 27 women, every woman predicted once, by a model fitted on the other women")


# ---------------------------------------------------------------- the saved predictions


def test_saved_predictions():
    predictions = pd.read_csv(PROCESSED / "predictions.csv")
    fits = pd.read_csv(TRAINING / "fits.csv")
    main = fits[fits["kind"] == "main"].set_index(["scenario", "variant", "seed"])
    sizes = predictions.groupby(["scenario", "variant", "seed"]).size()
    assert len(sizes) == 81
    assert (sizes == main.loc[sizes.index, "women"]).all()
    assert not predictions.duplicated(["scenario", "variant", "seed", "woman_id"]).any()
    assert np.isfinite(predictions[PREDICTION_COLUMNS].to_numpy()).all()
    assert predictions["target"].between(10, 90).all() and (predictions["n_history"] >= 2).all()
    passed(f"{len(predictions):,} saved predictions for 81 datasets, the same women as in training, no missing value")

    ho = predictions[predictions["variant"] == "history_only"]
    assert (ho["target_n_biological"] == 1).all()
    clean = predictions[predictions["scenario"] == "A"]
    assert (clean["history_has_missed_log"] == 0).all() and (clean["true_pi"] == 0).all()
    passed("history_only: every target is one biological cycle; scenario A has no missed log")

    for name in ("logged", "missed_possible"):
        bounds = predictions[[f"q{q:04d}_{name}" for q in (25, 100, 250, 750, 900, 975)]].to_numpy()
        assert (np.diff(bounds, axis=1) >= 0).all()
    passed("the bounds of the 50%, 80% and 95% prediction intervals are in increasing order for every woman")


def test_model_equals_exact_formula_on_clean_data():
    predictions = pd.read_csv(PROCESSED / "predictions.csv")
    clean = predictions[predictions["scenario"] == "A"]
    difference = np.abs(clean["pred_model_logged"] - clean["pred_closed_form"])
    assert difference.max() < 0.25 and difference.mean() < 0.05, (difference.max(), difference.mean())
    passed(
        "clean data: the model (next start assumed logged) equals the exact formula (kappa + sum) / (gamma + number of cycles) "
        f"within {difference.max():.3f} day for every woman ({difference.mean():.3f} on average)"
    )


def test_designs():
    designs = pd.read_csv(PROCESSED / "predictions_designs.csv")
    predictions = pd.read_csv(PROCESSED / "predictions.csv")
    clean = predictions[predictions["scenario"] == "A"].set_index("woman_id")
    long_enough = clean[clean["n_history"] >= 10]

    for design in ("window_authors_fit", "window_our_fit"):
        part = designs[designs["design"] == design].set_index("woman_id")
        assert len(part) == len(long_enough) == 94 and (part["n_history"] == 10).all()
        assert (part["target"] == clean.loc[part.index, "target"]).all()
    passed("paper's design: 94 women, exactly 10 history cycles each, the same targets as in the main design")

    for n in evaluate.SHORTENED_LENGTHS:
        part = designs[designs["design"] == f"shortened_{n:02d}"].set_index("woman_id")
        assert len(part) == 94 and (part["n_history"] == n).all()
        assert (part["target"] == clean.loc[part.index, "target"]).all()
    one = designs[designs["design"] == "shortened_01"]
    assert np.allclose(one["pred_mean"], one["history_mean"]) and np.allclose(one["pred_mean"], one["pred_median"])
    passed("shortened histories: 94 women for each length 1, 2, 3, 5, 10, same targets; with 1 cycle the mean is that cycle")


# ---------------------------------------------------------------- day by day


def test_day_by_day():
    days = pd.read_csv(EVALUATION / "day_by_day.csv")
    predictions = pd.read_csv(PROCESSED / "predictions.csv")
    for key, group in list(predictions.groupby(["scenario", "variant", "seed"]))[::20]:
        d = days[(days["scenario"] == key[0]) & (days["variant"] == key[1]) & (days["seed"] == key[2])].set_index("day")
        assert d.loc[0, "n_women"] == len(group)
        assert (np.diff(d["n_women"]) <= 0).all()
        for day in (0, 20, 30):
            assert d.loc[day, "n_women"] == (group["target"] > day).sum()
        for method in ("model_logged", "model_missed_possible"):
            sse = ((group[f"pred_{method}"] - group["target"]) ** 2).sum()
            assert math.isclose(d.loc[0, f"sse_{method}"], sse, rel_tol=1e-9)
        assert math.isclose(d.loc[0, "sse_mean_static"], ((group["pred_mean"] - group["target"]) ** 2).sum(), rel_tol=1e-9)
        assert (d["sse_mean_updated"] <= d["sse_mean_static"] + 1e-9).all()
    passed("day by day: day 0 equals the day-0 predictions, the number of women still counted goes down, the updated mean is never worse than the static mean")

    numbers = json.loads((TRAINING / "population_numbers.json").read_text())["A/history_only/0"]
    women, _ = ragged.load_dataset("A", "history_only", 0)
    women = women[:20]
    groups = ragged.group_by_history_length(women)
    model = ragged.model_with_numbers(numbers, numbers["s_max"])
    for s_predict in (0, 10):
        means, _ = ragged.predict_by_day(model, women, groups, s_predict=s_predict, days=np.arange(46), n_draws=2000)
        assert (means > np.arange(46)[None, :]).all()
        assert (np.diff(means, axis=1) >= -1e-9).all()
    passed("on day t the model always predicts a length longer than t, and the prediction never goes down as days pass")


# ---------------------------------------------------------------- bootstrap


def test_bootstrap():
    rng = np.random.default_rng(1)
    n = 60
    target = rng.normal(29, 3, n)
    table = pd.DataFrame(
        {
            "woman_id": [f"w{i}" for i in range(n)],
            "target": target,
            "pred_mean": target + rng.normal(0, 3, n),
            "pred_model_logged": target + rng.normal(0, 1, n),
        }
    )
    methods = ("mean", "model_logged")
    first = report_evaluation.bootstrap(table, methods, n_boot=2000)
    again = report_evaluation.bootstrap(table, methods, n_boot=2000)
    assert first == again
    for m in methods:
        assert first[m]["rmse_low"] <= first[m]["rmse"] <= first[m]["rmse_high"]
        assert math.isclose(first[m]["rmse"], report_evaluation.measures(table[f"pred_{m}"], table["target"])["rmse"])
    assert first["mean"]["difference"] == 0 and first["mean"]["verdict"] == "reference"
    assert first["model_logged"]["verdict"] == "beats the reference"

    # Women are the unit: repeating every woman's row three times must change nothing.
    tripled = report_evaluation.bootstrap(pd.concat([table, table, table]), methods, n_boot=2000)
    for m in methods:
        for name, value in first[m].items():
            if isinstance(value, float):
                assert math.isclose(tripled[m][name], value, rel_tol=1e-12, abs_tol=1e-12), (m, name)
            else:
                assert tripled[m][name] == value
    passed("bootstrap: reproducible, intervals contain the RMSE, and repeating every woman's rows changes nothing (women are the unit)")


if __name__ == "__main__":
    test_measures_on_a_hand_example()
    test_mean_baseline_recomputed_without_our_code()
    test_targets_never_reach_the_methods()
    test_folds()
    test_saved_predictions()
    test_model_equals_exact_formula_on_clean_data()
    test_designs()
    test_day_by_day()
    test_bootstrap()
    print("All Step 4 checks passed.")
