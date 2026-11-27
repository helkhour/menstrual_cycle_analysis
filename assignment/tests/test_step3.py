#!/usr/bin/env python3
"""Checks for Step 3 (training with histories of different lengths).

Run from the repository root:
    .venv/bin/python -I assignment/tests/test_step3.py            all checks, about 2 minutes
    .venv/bin/python -I assignment/tests/test_step3.py --quick    skip the two slow checks

The check of the saved fits needs assignment/train.py to have been run.
Each check prints PASS and what it verified. The script stops at the first failure.
"""
import contextlib
import io
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ASSIGNMENT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ASSIGNMENT))

import numpy as np
import pandas as pd
import torch
from scipy import stats
from scipy.special import logsumexp

import ragged

TRAINING = ASSIGNMENT / "results" / "training"


def passed(message):
    print(f"PASS  {message}", flush=True)


def groups_from_histories(histories):
    """Same structure as ragged.group_by_history_length, from a plain list of arrays."""
    by_length = {}
    for position, history in enumerate(histories):
        by_length.setdefault(len(history), []).append(position)
    return {
        n: (torch.from_numpy(np.stack([histories[p] for p in positions])).double(), positions)
        for n, positions in sorted(by_length.items())
    }


# ---------------------------------------------------------------- data rules


def test_load_dataset():
    clean = pd.read_csv(ASSIGNMENT / "data" / "processed" / "cycles_clean.csv").sort_values(["woman_id", "cycle_index"])
    women, info = ragged.load_dataset("A", "history_only", 0)
    assert info["women_after"] == 134 and info["history_cycles_after"] == 1476
    for woman in women:
        expected = clean.loc[clean["woman_id"] == woman.woman_id, "cycle_length"].to_numpy()
        assert woman.history.tolist() == expected[:-1].tolist() and woman.target == expected[-1]
        assert woman.true_pi == 0.0
    passed("scenario A loads as the cleaned data: 134 women, 1,476 history cycles, last cycle as target")

    women, info = ragged.load_dataset("C", "anywhere", 0)
    assert info["cycles_removed_too_long"] > 0
    assert info["women_after"] + info["women_removed_fewer_than_3_cycles"] == info["women_before"]
    for woman in women:
        assert woman.history.size >= 2
        assert woman.history.max() <= 90 and woman.history.min() >= 10 and 10 <= woman.target <= 90
    kept_all, info_all = ragged.load_dataset("C", "anywhere", 0, max_cycle_days=None)
    assert info_all["cycles_removed_too_long"] == 0
    assert max(max(w.history.max(), w.target) for w in kept_all) > 90
    passed(
        f"scenario C: the 90-day rule removes {info['cycles_removed_too_long']} recorded cycles, every woman kept has "
        "at least 2 history cycles, no cycle over 90 days is left; switching the rule off keeps them"
    )


def test_grouping():
    women, _ = ragged.load_dataset("B", "history_only", 0)
    groups = ragged.group_by_history_length(women)
    seen = sorted(p for _, positions in groups.values() for p in positions)
    assert seen == list(range(len(women)))
    for n_cycles, (table, positions) in groups.items():
        assert table.shape == (len(positions), n_cycles)
        for row, position in zip(table.numpy(), positions):
            assert row.tolist() == women[position].history.tolist()
    passed(f"grouping: every woman is in exactly one of the {len(groups)} groups, with her own history")


# ---------------------------------------------------------------- loss


def test_grouped_loss_equals_authors_loss():
    rng = np.random.default_rng(0)
    table = torch.from_numpy(rng.poisson(29, size=(40, 9)).astype(float))
    model = ragged.new_model()

    torch.manual_seed(7)
    authors = model.nll_mc_per_individual(table, (1, 500)).item()
    torch.manual_seed(7)
    one_group = ragged.grouped_nll(model, {9: (table, list(range(40)))}, 500).item()
    assert authors == one_group, (authors, one_group)

    torch.manual_seed(7)
    split = ragged.grouped_nll(model, {"first": (table[:13], None), "rest": (table[13:], None)}, 500).item()
    assert abs(split - authors) < 1e-9 * abs(authors), (split, authors)
    passed(
        f"on a rectangular table the grouped loss equals the authors' nll_mc_per_individual exactly ({authors:.6f}), "
        "also when the rows are split into two groups"
    )


def test_grouped_loss_matches_independent_formula():
    """Recompute the loss with SciPy, from the formula of the paper's appendix (equation 9)."""
    women, _ = ragged.load_dataset("C", "history_only", 0)
    women = women[:15]
    groups = ragged.group_by_history_length(women)
    model = ragged.new_model()
    s_max = int(model.s_max)

    torch.manual_seed(3)
    value = ragged.grouped_nll(model, groups, 200).item()
    lam = model.lambdas.detach().numpy()[0]  # the draws used by that call
    pi = model.pis.detach().numpy()[0]

    def loss(skips, divide_by_draws):
        total = 0.0
        for woman in women:
            loglik = np.zeros(lam.size)
            for d in woman.history:
                # sum over the number of missed starts s
                terms = [
                    s * np.log(pi) + np.log1p(-pi) - np.log1p(-pi ** (s_max + 1)) + stats.poisson.logpmf(d, lam * (s + 1))
                    for s in skips
                ]
                loglik += logsumexp(np.stack(terms), axis=0)
            total -= logsumexp(loglik) - (np.log(lam.size) if divide_by_draws else 0.0)
        return total

    as_coded = loss(range(s_max), divide_by_draws=False)  # s = 0 .. S-1, no division by the number of draws
    assert abs(as_coded - value) < 1e-8 * abs(value), (as_coded, value)

    as_written = loss(range(s_max + 1), divide_by_draws=True)  # s = 0 .. S, average over the draws
    constant = len(women) * np.log(lam.size)
    assert abs((as_written - value) - constant) < 1e-3, (as_written - value, constant)
    passed(
        f"the grouped loss on 15 women with histories of {min(groups)} to {max(groups)} cycles matches an independent "
        f"SciPy computation (relative difference {abs(as_coded - value) / abs(value):.1e})"
    )
    passed(
        "the code differs from the paper's formula by a constant only (it does not divide by the number of draws); "
        f"leaving out s = S changes the loss by {abs((as_written - value) - constant):.1e}"
    )


# ---------------------------------------------------------------- prediction


def test_prediction_matches_closed_form():
    """Without missed logs in the history, the model has an exact answer.

    Exact expected cycle length of a woman: (kappa + sum of her lengths) / (gamma + number of her cycles).

    The model below has s_max = 1, which leaves only s = 0 in the authors' sum over missed
    starts. Each history cycle then contributes Poisson(length; lambda) / (1 + pi) to the
    likelihood. So lambda and pi stay independent given the history, and:
        average of lambda        = the exact formula above
        average of (1 - pi)      = an integral over the Beta distribution, computed below
    """
    from scipy import integrate

    women, _ = ragged.load_dataset("A", "history_only", 0)
    groups = ragged.group_by_history_length(women)
    kappa, gamma, alpha, beta = 120.0, 4.0, 2.0, 20.0
    model = ragged.authors_model_class()(kappa=kappa, gamma=gamma, alpha=alpha, beta=beta, s_max=1)
    exact = np.array([(kappa + w.history.sum()) / (gamma + w.history.size) for w in women])

    def average_one_minus_pi(n_cycles):
        weight = lambda p: stats.beta.pdf(p, alpha, beta) * (1 + p) ** (-n_cycles)
        return integrate.quad(lambda p: (1 - p) * weight(p), 0, 1)[0] / integrate.quad(weight, 0, 1)[0]

    factor = np.array([average_one_minus_pi(w.history.size) for w in women])

    per_day = ragged.predict_grouped(model, women, groups, s_predict=0, n_draws=20000, seed=1, path="per_day")
    worst = float(np.abs(per_day - exact).max())
    assert np.isfinite(per_day).all() and worst < 0.15, worst
    passed(
        f"per-day path at day 0, next period start assumed logged: the authors' predict() agrees with the exact "
        f"formula for all {len(women)} women (largest difference {worst:.3f} day, mean {np.abs(per_day - exact).mean():.3f})"
    )

    direct = ragged.predict_grouped(model, women, groups, s_predict=0, n_draws=20000, seed=1, path="direct_mean")
    worst_direct = float(np.abs(direct - exact * factor).max())
    assert worst_direct < 0.15, worst_direct
    shortfall = exact - direct
    assert np.all(shortfall > 0.5), "the direct path is expected to be below the exact value for every woman"
    passed(
        f"direct path with s_predict = 0: the authors' predict() returns the exact value multiplied by the average of "
        f"(1 - pi), here {factor.min():.3f} to {factor.max():.3f}; it is too low by {shortfall.min():.2f} to "
        f"{shortfall.max():.2f} days, {shortfall.mean():.2f} on average "
        f"(largest difference from exact x factor: {worst_direct:.3f} day)"
    )


# ---------------------------------------------------------------- slow: recover known numbers


def simulate(n_people, n_cycles, truth, seed):
    torch.manual_seed(seed)
    generator = ragged.authors_model_class()(**truth, s_max=10)
    lengths, _ = generator.forward(n_people, n_cycles)
    return lengths.numpy().astype(float)


TRUTH = {"kappa": 180.0, "gamma": 6.0, "alpha": 2.0, "beta": 20.0}  # the paper's values
TRUE_MEAN, TRUE_SD, TRUE_MISSED = 30.0, np.sqrt(180.0) / 6.0, 2.0 / 22.0


def test_training_recovers_known_numbers():
    """Simulate people with the model itself, cut their histories to different lengths, fit, compare."""
    table = simulate(300, 10, TRUTH, seed=11)
    rng = np.random.default_rng(11)
    histories = [row[: rng.integers(2, 11)] for row in table]
    groups = groups_from_histories(histories)

    torch.manual_seed(0)
    model = ragged.new_model()  # starts at the repository values (30, 1, 2, 20), not at the truth
    record = ragged.fit_grouped(model, groups)
    numbers = record["numbers"]  # average of the last 250 epochs
    assert record["stopped_by_rule"], "the fit reached the maximum number of epochs"
    assert abs(numbers["mean_cycle_days"] - TRUE_MEAN) < 0.5, numbers
    assert abs(numbers["sd_between_women_days"] - TRUE_SD) < 0.6, numbers
    assert abs(numbers["mean_missed_log_probability"] - TRUE_MISSED) < 0.03, numbers
    passed(
        "training on 300 simulated people with 2 to 10 cycles recovers the known numbers: "
        f"mean cycle {numbers['mean_cycle_days']:.2f} (true {TRUE_MEAN:.2f}), "
        f"spread between people {numbers['sd_between_women_days']:.2f} (true {TRUE_SD:.2f}), "
        f"missed-log probability {numbers['mean_missed_log_probability']:.3f} (true {TRUE_MISSED:.3f}), "
        f"after {record['epochs']} epochs"
    )
    return table


def test_my_fit_agrees_with_authors_fit(table):
    """On a rectangular table both fits can run. They should land in the same place."""
    torch.manual_seed(0)
    authors_model = ragged.new_model()
    optimizer = torch.optim.Adam(authors_model.parameters(), lr=0.01)
    with contextlib.redirect_stdout(io.StringIO()):
        # A tiny loss_epsilon switches the authors' stopping rule off. (Exactly 0 does not: their
        # loop then compares with 0 * infinity after the first epoch and stops.)
        # 600 epochs x 3 batches of 100 people = 1800 optimisation steps.
        authors_model.fit(
            table, optimizer=optimizer, criterion="nll_mc_per_individual", M=(1, 500), n_epochs=600, batch_size=100, loss_epsilon=1e-12
        )
    assert authors_model.n_epochs_conv == 600, authors_model.n_epochs_conv
    theirs = ragged.population_numbers(authors_model)

    torch.manual_seed(0)
    my_model = ragged.new_model()
    groups = groups_from_histories(list(table))
    record = ragged.fit_grouped(my_model, groups)
    mine = record["numbers"]  # average of the last 250 epochs

    assert abs(mine["mean_cycle_days"] - theirs["mean_cycle_days"]) < 0.4, (mine, theirs)
    assert abs(mine["sd_between_women_days"] - theirs["sd_between_women_days"]) < 0.4, (mine, theirs)
    assert abs(mine["mean_missed_log_probability"] - theirs["mean_missed_log_probability"]) < 0.02, (mine, theirs)
    passed(
        "on the same rectangular table, my fit and the authors' fit() agree: "
        f"mean cycle {mine['mean_cycle_days']:.2f} / {theirs['mean_cycle_days']:.2f}, "
        f"spread {mine['sd_between_women_days']:.2f} / {theirs['sd_between_women_days']:.2f}, "
        f"missed-log probability {mine['mean_missed_log_probability']:.3f} / {theirs['mean_missed_log_probability']:.3f} "
        f"(mine after {record['epochs']} epochs, theirs after 1,800 steps)"
    )


# ---------------------------------------------------------------- the saved fits


def test_saved_fits():
    fits = pd.read_csv(TRAINING / "fits.csv")
    numbers = json.loads((TRAINING / "population_numbers.json").read_text())
    main = fits[fits["kind"] == "main"]

    assert len(main) == 81 and len(numbers) == 81
    assert not main.duplicated(["scenario", "variant", "seed"]).any()
    columns = ["kappa", "gamma", "alpha", "beta", "final_loss_fixed_draws"]
    assert np.isfinite(fits[columns].to_numpy()).all(), "a fit produced a value that is not finite"
    assert (fits[["kappa", "gamma", "alpha", "beta"]] > 0).all().all()
    assert main["stopped_by_rule"].all(), "a main fit reached the maximum number of epochs"
    passed("81 main fits saved, one per dataset, all finite, all stopped by the convergence rule")

    assert main["mean_cycle_days"].between(28.5, 30.5).all(), main["mean_cycle_days"].describe()
    clean = main[main["scenario"] == "A"].iloc[0]
    assert clean["mean_missed_log_probability"] < 0.005
    passed(
        f"every main fit gives a mean cycle between 28.5 and 30.5 days; on the clean data the missed-log "
        f"probability is {clean['mean_missed_log_probability']:.4f}"
    )

    for scenario in ("B", "C"):
        part = main[main["scenario"] == scenario]
        fitted, truth = part["mean_missed_log_probability"].mean(), part["true_share_history_cycles_with_missed_log"].mean()
        correlation = np.corrcoef(part["mean_missed_log_probability"], part["true_share_history_cycles_with_missed_log"])[0, 1]
        assert abs(fitted - truth) < 0.03, (scenario, fitted, truth)
        assert correlation > 0.5, (scenario, correlation)
        passed(
            f"scenario {scenario}: fitted missed-log probability {fitted:.3f} on average, true share of history cycles "
            f"with a missed log {truth:.3f}, correlation across the 40 datasets {correlation:.2f}"
        )


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    saved = (TRAINING / "fits.csv").exists()
    test_load_dataset()
    test_grouping()
    test_grouped_loss_equals_authors_loss()
    test_grouped_loss_matches_independent_formula()
    test_prediction_matches_closed_form()
    if not quick:
        simulated = test_training_recovers_known_numbers()
        test_my_fit_agrees_with_authors_fit(simulated)
    if saved:
        test_saved_fits()
    else:
        print("SKIP  saved fits: run assignment/train.py first")
    print("All Step 3 checks passed." if saved and not quick else "Step 3 checks that were run passed.")
