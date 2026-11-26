#!/usr/bin/env python3
"""Step 3 of the assignment: use the authors' model with histories of different lengths.

The authors' functions take a table with one row per person and the same number of
cycles for everyone. Our women have between 2 and 44 history cycles.

This module does not change the authors' code. It:
    1. loads one dataset (scenario, variant, seed) of recorded cycles,
    2. applies the two cleaning rules that depend on recorded lengths (R4 and R5),
    3. splits each woman's recorded cycles into history and target,
    4. groups the women by history length, so each group is a rectangular table,
    5. computes the authors' loss as a sum over the groups,
    6. fits the four population numbers with the authors' optimiser and stopping rule,
    7. predicts group by group with the authors' predict().

The authors' model is imported from src/prediction/poisson_with_skipped_cycles_models.py.
"""
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # the authors' module imports pyplot; never open a window
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PROCESSED_DIR = HERE / "data" / "processed"

# Same limits as clean_data.py (rules R4 and R5), applied here to recorded cycles.
MIN_CYCLE_DAYS = 10
MAX_CYCLE_DAYS = 90
MIN_CYCLES_PER_WOMAN = 3

# The authors' settings, from scripts/generative_model_config/generative_poisson_with_skipped_cycles
REPO_SETTINGS = {
    "kappa": 30.0,
    "gamma": 1.0,
    "alpha": 2.0,
    "beta": 20.0,
    "s_max": 10,
    "M": 500,
    "learning_rate": 0.01,
    "n_epochs": 1000,
    "loss_epsilon": 0.0001,
    "s_predict": 10,
}


def authors_model_class():
    """Import the authors' model class, unchanged."""
    path = str(REPO / "src" / "prediction")
    if path not in sys.path:
        sys.path.insert(0, path)
    import poisson_with_skipped_cycles_models as authors

    return authors.hierarchical_poisson_with_skipped_cycles_model


# ---------------------------------------------------------------- data


@dataclass
class Woman:
    woman_id: str
    history: np.ndarray  # recorded cycle lengths given to the model
    target: int  # recorded length of the cycle to predict
    history_n_biological: np.ndarray  # truth: biological cycles inside each history cycle
    target_n_biological: int  # truth: biological cycles inside the target
    true_pi: float  # truth: her simulated probability of missing a log (0 in scenario A)


_cycles_cache = None
_pi_cache = None


def _all_recorded_cycles():
    global _cycles_cache
    if _cycles_cache is None:
        _cycles_cache = pd.read_csv(PROCESSED_DIR / "cycles_with_skips.csv")
    return _cycles_cache


def _all_true_pi():
    global _pi_cache
    if _pi_cache is None:
        table = pd.read_csv(PROCESSED_DIR / "skips_per_woman.csv")
        _pi_cache = table.set_index(["scenario", "variant", "seed", "woman_id"])["pi"]
    return _pi_cache


def load_dataset(scenario="A", variant="history_only", seed=0, max_cycle_days=MAX_CYCLE_DAYS):
    """Recorded cycles of one simulated dataset, as a list of Woman.

    Steps, for each woman:
        1. take her recorded cycles in order;
        2. R4: remove recorded cycles shorter than MIN_CYCLE_DAYS or longer than max_cycle_days
           (max_cycle_days=None keeps the long ones);
        3. R5: keep her only if at least MIN_CYCLES_PER_WOMAN recorded cycles remain;
        4. the last remaining cycle is the target, the earlier ones are her history.

    Returns (women, info). info counts what rules R4 and R5 removed.
    """
    cycles = _all_recorded_cycles()
    part = cycles[(cycles["scenario"] == scenario) & (cycles["variant"] == variant) & (cycles["seed"] == seed)]
    if part.empty:
        raise ValueError(f"no data for scenario={scenario} variant={variant} seed={seed}")
    part = part.sort_values(["woman_id", "recorded_index"])
    true_pi = _all_true_pi().xs((scenario, variant, seed), level=("scenario", "variant", "seed"))

    women = []
    info = {
        "women_before": int(part["woman_id"].nunique()),
        "recorded_cycles_before": int(len(part)),
        "cycles_removed_too_short": 0,
        "cycles_removed_too_long": 0,
        "women_removed_fewer_than_3_cycles": 0,
    }
    for woman_id, group in part.groupby("woman_id", sort=True):
        lengths = group["recorded_length"].to_numpy()
        members = group["n_biological_cycles"].to_numpy()
        too_short = lengths < MIN_CYCLE_DAYS
        too_long = np.zeros_like(too_short) if max_cycle_days is None else lengths > max_cycle_days
        info["cycles_removed_too_short"] += int(too_short.sum())
        info["cycles_removed_too_long"] += int(too_long.sum())
        keep = ~(too_short | too_long)
        lengths, members = lengths[keep], members[keep]
        if lengths.size < MIN_CYCLES_PER_WOMAN:
            info["women_removed_fewer_than_3_cycles"] += 1
            continue
        women.append(
            Woman(
                woman_id=woman_id,
                history=lengths[:-1].astype(float),
                target=int(lengths[-1]),
                history_n_biological=members[:-1],
                target_n_biological=int(members[-1]),
                true_pi=float(true_pi.loc[woman_id]),
            )
        )
    info["women_after"] = len(women)
    info["history_cycles_after"] = int(sum(w.history.size for w in women))
    return women, info


def group_by_history_length(women):
    """Group women by number of history cycles.

    Returns {C: (table, positions)}: table is a tensor with one row per woman and C columns,
    positions are the indices of these women in the input list.
    """
    by_length = {}
    for position, woman in enumerate(women):
        by_length.setdefault(woman.history.size, []).append(position)
    groups = {}
    for n_cycles in sorted(by_length):
        positions = by_length[n_cycles]
        table = torch.from_numpy(np.stack([women[p].history for p in positions])).double()
        groups[n_cycles] = (table, positions)
    return groups


# ---------------------------------------------------------------- loss


def grouped_nll(model, groups, n_draws):
    """The authors' training loss, summed over groups of equal history length.

    For one rectangular table this is exactly the authors' nll_mc_per_individual:
        1. draw n_draws pairs (lambda, pi) from the population level;
        2. for each woman and each pair, compute the log-likelihood of her history
           (the authors' data_loglik_per_individual, equation 9 of the paper's appendix);
        3. combine the pairs with log-sum-exp, sum over women, change the sign.
    The same draws are used for every group, as the authors do within one batch.
    """
    model.exponentiate_prior_log_params()
    model.draw_params((1, n_draws))
    total = 0.0
    for table, _ in groups.values():
        loglik = model.data_loglik_per_individual(table)  # women x draws
        total = total - torch.sum(torch.logsumexp(loglik, dim=1))
    return total


def fixed_draws_nll(model, groups, n_draws=5000, seed=12345):
    """The loss computed with one fixed set of draws.

    The training loss changes at every call because the draws change. This version uses
    the same random seed each time, so two fitted models can be compared on equal terms.
    The global random state is restored afterwards.
    """
    state = torch.get_rng_state()
    torch.manual_seed(seed)
    with torch.no_grad():
        value = float(grouped_nll(model, groups, n_draws))
    torch.set_rng_state(state)
    return value


# ---------------------------------------------------------------- fit


def new_model(settings=REPO_SETTINGS, **overrides):
    """A model at the starting values of the population numbers."""
    values = {**settings, **overrides}
    return authors_model_class()(
        kappa=values["kappa"],
        gamma=values["gamma"],
        alpha=values["alpha"],
        beta=values["beta"],
        s_max=values["s_max"],
    )


def model_with_numbers(numbers, s_max=REPO_SETTINGS["s_max"]):
    """A model whose four population numbers are set to given values. No training."""
    return authors_model_class()(
        kappa=numbers["kappa"], gamma=numbers["gamma"], alpha=numbers["alpha"], beta=numbers["beta"], s_max=s_max
    )


def population_numbers(model):
    """The four population numbers currently held by a model, with the readable quantities."""
    return describe_numbers(*(float(v) for v in model.get_hyperparameters()))


def describe_numbers(kappa, gamma, alpha, beta):
    """The four population numbers, and four quantities that are easier to read."""
    kappa, gamma, alpha, beta = float(kappa), float(gamma), float(alpha), float(beta)
    return {
        "kappa": kappa,
        "gamma": gamma,
        "alpha": alpha,
        "beta": beta,
        # lambda ~ Gamma(kappa, rate gamma): mean kappa/gamma, variance kappa/gamma^2
        "mean_cycle_days": kappa / gamma,
        "sd_between_women_days": float(np.sqrt(kappa) / gamma),
        # pi ~ Beta(alpha, beta): mean alpha/(alpha+beta)
        "mean_missed_log_probability": alpha / (alpha + beta),
        "sd_missed_log_probability": float(np.sqrt(alpha * beta / ((alpha + beta) ** 2 * (alpha + beta + 1)))),
    }


# Stopping rule used for our fits (see fit_grouped).
CHECK_EVERY_EPOCHS = 250
MAX_EPOCHS = 5000


def fit_grouped(
    model,
    groups,
    stopping="fixed_draws",
    n_draws=REPO_SETTINGS["M"],
    learning_rate=REPO_SETTINGS["learning_rate"],
    loss_epsilon=REPO_SETTINGS["loss_epsilon"],
    max_epochs=None,
    check_every=CHECK_EVERY_EPOCHS,
    check_draws=5000,
):
    """Fit the four population numbers with Adam, the authors' optimiser.

    One epoch is one optimisation step on all women. (The authors use batches of
    100 people, so one of their epochs is many steps.)

    stopping chooses when training ends:
        "authors"      the rule of the authors' fit(): stop when two consecutive training
                       losses differ by less than loss_epsilon * loss. Maximum 1000 epochs.
        "none"         always run max_epochs (default 1000).
        "fixed_draws"  every check_every epochs, compute the loss with one fixed set of draws
                       (fixed_draws_nll). Stop when it improved by less than loss_epsilon * loss
                       since the previous check. Maximum MAX_EPOCHS epochs.

    "fixed_draws" keeps the authors' tolerance but applies it to a loss without Monte Carlo
    noise. The training loss is noisy, so the authors' rule can stop by chance.

    The fitted numbers ("numbers" in the returned record):
        with "fixed_draws"  the average over the last check_every epochs. The numbers keep
                            moving a little at every step because each step uses new draws;
                            the average removes that movement. It is taken on the logarithms,
                            the quantities the optimiser works on.
        otherwise           the values at the last epoch, as in the authors' fit().
    "last_numbers" always holds the values at the last epoch.

    Returns the training record: loss and population numbers after each epoch, and the checks.
    """
    if stopping not in ("authors", "none", "fixed_draws"):
        raise ValueError(f"unknown stopping rule {stopping!r}")
    if max_epochs is None:
        max_epochs = MAX_EPOCHS if stopping == "fixed_draws" else REPO_SETTINGS["n_epochs"]

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    losses, trajectory, checks = [], [], []
    epoch, previous_loss, this_loss = 0, 0.0, float("inf")
    stopped_by_rule = False
    start = time.perf_counter()
    while epoch < max_epochs:
        if stopping == "authors" and abs(this_loss - previous_loss) < loss_epsilon * abs(previous_loss):
            stopped_by_rule = True
            break
        loss = grouped_nll(model, groups, n_draws)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch += 1
        previous_loss, this_loss = this_loss, loss.item()
        losses.append(this_loss)
        trajectory.append(model.get_hyperparameters().astype(float))
        if stopping == "fixed_draws" and epoch % check_every == 0:
            check = fixed_draws_nll(model, groups, n_draws=check_draws)
            if checks and (checks[-1][1] - check) < loss_epsilon * abs(check):
                checks.append((epoch, check))
                stopped_by_rule = True
                break
            checks.append((epoch, check))
    trajectory = np.array(trajectory)  # epochs x (kappa, gamma, alpha, beta)
    if stopping == "fixed_draws":
        window = trajectory[-check_every:]
        used = np.exp(np.log(window).mean(axis=0))
        numbers_are = f"average of the last {len(window)} epochs"
    else:
        used = trajectory[-1]
        numbers_are = "last epoch"
    return {
        "stopping": stopping,
        "epochs": epoch,
        "stopped_by_rule": stopped_by_rule,
        "seconds": time.perf_counter() - start,
        "losses": np.array(losses),
        "trajectory": trajectory,
        "checks": checks,  # (epoch, loss with fixed draws)
        "numbers": describe_numbers(*used),
        "numbers_are": numbers_are,
        "last_numbers": describe_numbers(*trajectory[-1]),
    }


# ---------------------------------------------------------------- predict


def predict_grouped(
    model, women, groups, s_predict, n_draws=REPO_SETTINGS["M"], x_predict_max=MAX_CYCLE_DAYS, seed=0, path="per_day"
):
    """Day-0 prediction of the next recorded cycle length for every woman.

    Calls the authors' predict() once per group. The random seed is set before each call,
    so every group uses the same draws.

    s_predict=0  : the next period start is assumed logged.
    s_predict>0  : a missed log is possible (the authors' config uses 10).

    path chooses which of the authors' two computations is used:
        "per_day"      predict(day_range=[0]): builds the probability of each length from 0 to
                       x_predict_max days, removes length 0, and averages. This is the path
                       the authors' evaluation script uses.
        "direct_mean"  predict(day_range=None): a direct formula. With s_predict=0 it returns
                       the average of lambda * (1 - pi) instead of the average of lambda, so it
                       is too low by the factor (1 - pi). Kept only to document that difference.

    Returns an array aligned with `women`.
    """
    if path not in ("per_day", "direct_mean"):
        raise ValueError(f"unknown path {path!r}")
    if path == "per_day":
        means, _ = predict_by_day(model, women, groups, s_predict, days=(0,), n_draws=n_draws, x_predict_max=x_predict_max, seed=seed)
        return means[:, 0]
    predictions = np.full(len(women), np.nan)
    state = torch.get_rng_state()
    for table, positions in groups.values():
        torch.manual_seed(seed)
        out = model.predict(
            table.numpy(),
            s_predict=s_predict,
            M=(1, n_draws),
            x_predict_max=x_predict_max,
            posterior_type=["mean"],
            day_range=None,
        )
        predictions[positions] = out["mean"][:, 0]
    torch.set_rng_state(state)
    return predictions


def predict_by_day(
    model,
    women,
    groups,
    s_predict,
    days=(0,),
    n_draws=REPO_SETTINGS["M"],
    x_predict_max=MAX_CYCLE_DAYS,
    seed=0,
    with_distribution=False,
    max_bytes=2e8,
):
    """Prediction of the next recorded cycle length on each day of the running cycle.

    Day t means: t days have passed since the last logged period start and no new start
    is logged. The authors' predict(day_range=...) then:
        1. computes the probability of each length from 0 to x_predict_max days;
        2. removes the lengths that are no longer possible (length <= t);
        3. rescales the remaining probabilities so they sum to 1;
        4. returns their average.
    Day 0 is the prediction made before the cycle starts.

    The women of a group are sent to predict() a few at a time so that memory stays below
    max_bytes. The random seed is set before each call, so every call uses the same draws.

    Returns (means, distribution):
        means         array, one row per woman, one column per day
        distribution  None, or with with_distribution=True an array with one row per woman and
                      x_predict_max + 1 columns: the probability of each length at the first day asked
    """
    days = np.asarray(days, dtype=np.int64)
    means = np.full((len(women), days.size), np.nan)
    distribution = np.full((len(women), x_predict_max + 1), np.nan) if with_distribution else None
    s_terms = max(int(model.s_max), 1)
    state = torch.get_rng_state()
    for n_cycles, (table, positions) in groups.items():
        positions = np.asarray(positions)
        # The two largest arrays inside predict(): rows x cycles x draws x s, and rows x lengths x draws.
        rows = int(min(max_bytes // (n_cycles * n_draws * s_terms * 8), max_bytes // ((x_predict_max + 1) * n_draws * 8)))
        rows = max(rows, 1)
        for start in range(0, len(positions), rows):
            part = slice(start, start + rows)
            torch.manual_seed(seed)
            out = model.predict(
                table[part].numpy(),
                s_predict=s_predict,
                M=(1, n_draws),
                x_predict_max=x_predict_max,
                posterior_type=["mean", "pmf"] if with_distribution else ["mean"],
                day_range=days,
            )
            means[positions[part]] = out["mean"]
            if with_distribution:
                distribution[positions[part]] = out["pmf"][:, 0, :]
    torch.set_rng_state(state)
    return means, distribution
