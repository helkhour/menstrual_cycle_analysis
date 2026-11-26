#!/usr/bin/env python3
"""Step 4 of the assignment: errors of every method, with their uncertainty, as tables and a figure.

Error measures, for a set of predictions:
    RMSE              square root of the mean squared error, in days (the measure of the brief)
    MAE               mean absolute error
    median error      median absolute error
    bias              mean of (prediction - target)
    within k days     share of predictions at most k days from the target

Uncertainty: bootstrap over women, N_BOOTSTRAP resamples.
    A resample draws women with replacement and recomputes the RMSE of every method on the
    same women. This gives a 95% interval for each RMSE and for each difference of RMSE.
    In scenarios B and C a woman appears once per seed; all her rows are drawn together.

Decision rule, fixed before looking at the results:
    a method "beats" another when the 95% interval of the difference of RMSE is entirely below 0.

Input
    assignment/data/processed/predictions.csv            from evaluate.py
    assignment/data/processed/predictions_designs.csv    from evaluate.py
    assignment/results/evaluation/day_by_day.csv         from evaluate.py

Output
    assignment/results/evaluation/summary.md             all tables
    assignment/results/evaluation/metrics.csv            the same numbers, one row per value
    assignment/results/figures/evaluation.png

Run from the repository root, after evaluate.py:
    .venv/bin/python -I assignment/report_evaluation.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROCESSED_DIR = HERE / "data" / "processed"
EVALUATION_DIR = HERE / "results" / "evaluation"
FIGURES_DIR = HERE / "results" / "figures"

N_BOOTSTRAP = 10000
BOOTSTRAP_SEED = 7

METHODS = {
    "mean": "Mean of her history (baseline)",
    "median": "Median of her history",
    "population_mean": "Population mean (same for everyone)",
    "model_logged": "Model, next start assumed logged",
    "model_missed_possible": "Model, missed log possible",
}
BASELINE = "mean"
SHORT = {
    "mean": "Mean",
    "median": "Median",
    "population_mean": "Population mean",
    "model_logged": "Model (logged)",
    "model_missed_possible": "Model (missed possible)",
}

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
TEXT_MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE_RULE = "#c3c2b7"
# The two versions of the model carry colour. The baselines are grey.
COLOUR = {"model_logged": "#2a78d6", "model_missed_possible": "#eb6834", "mean": "#52514e", "median": "#898781"}
MARKER = {"model_logged": "o", "model_missed_possible": "s", "mean": "o", "median": "D"}

plt.rcParams.update(
    {
        "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
    }
)


# ---------------------------------------------------------------- measures


def measures(prediction, target):
    error = np.asarray(prediction, dtype=float) - np.asarray(target, dtype=float)
    absolute = np.abs(error)
    return {
        "n": int(error.size),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(absolute.mean()),
        "median_error": float(np.median(absolute)),
        "bias": float(error.mean()),
        "within_1": float((absolute <= 1).mean()),
        "within_2": float((absolute <= 2).mean()),
        "within_3": float((absolute <= 3).mean()),
    }


def per_woman_sums(table, methods):
    """For each woman: number of her rows and her sum of squared errors, per method."""
    squared = {m: (table[f"pred_{m}"] - table["target"]) ** 2 for m in methods}
    frame = pd.DataFrame(squared).assign(woman_id=table["woman_id"].to_numpy(), rows=1)
    sums = frame.groupby("woman_id").sum()
    return sums["rows"].to_numpy(dtype=float), {m: sums[m].to_numpy() for m in methods}


def bootstrap(table, methods, reference=BASELINE, n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """RMSE of each method and its difference from `reference`, with 95% intervals.

    Women are the unit that is resampled. Every method is recomputed on the same resampled women.
    """
    rows, sums = per_woman_sums(table, methods)
    rng = np.random.default_rng(seed)
    drawn = rng.integers(0, rows.size, size=(n_boot, rows.size))
    n_drawn = rows[drawn].sum(axis=1)
    resampled = {m: np.sqrt(sums[m][drawn].sum(axis=1) / n_drawn) for m in methods}
    result = {}
    for m in methods:
        point = float(np.sqrt(sums[m].sum() / rows.sum()))
        low, high = np.percentile(resampled[m], [2.5, 97.5])
        difference = resampled[m] - resampled[reference]
        d_low, d_high = np.percentile(difference, [2.5, 97.5])
        d_point = point - float(np.sqrt(sums[reference].sum() / rows.sum()))
        if m == reference:
            verdict = "reference"
        elif d_high < 0:
            verdict = "beats the reference"
        elif d_low > 0:
            verdict = "worse than the reference"
        else:
            verdict = "no detectable difference"
        result[m] = {
            "rmse": point,
            "rmse_low": float(low),
            "rmse_high": float(high),
            "difference": d_point,
            "difference_low": float(d_low),
            "difference_high": float(d_high),
            "verdict": verdict,
        }
    return result


def interval(low, high, digits=2):
    return f"[{low:.{digits}f}, {high:.{digits}f}]"


def signed(value, digits=2):
    return f"{value:+.{digits}f}"


# ---------------------------------------------------------------- tables


class Report:
    """Collects markdown lines and a flat list of numbers."""

    def __init__(self):
        self.lines = []
        self.numbers = []

    def add(self, *lines):
        self.lines.extend(lines)

    def record(self, section, group, method, **values):
        for name, value in values.items():
            self.numbers.append({"section": section, "group": group, "method": method, "measure": name, "value": value})


def table_methods(report, section, group, table, methods=tuple(METHODS), reference=BASELINE):
    """One row per method: all measures, RMSE interval, difference from the reference."""
    boot = bootstrap(table, methods, reference)
    report.add(
        f"| Method | RMSE (days) | 95% interval | Difference from the {SHORT[reference].lower()} | 95% interval | Verdict | MAE | Median error | Bias | Within 1 / 2 / 3 days |",
        "| --- | ---: | --- | ---: | --- | --- | ---: | ---: | ---: | --- |",
    )
    for m in methods:
        v = measures(table[f"pred_{m}"], table["target"])
        b = boot[m]
        difference = "" if m == reference else signed(b["difference"])
        d_interval = "" if m == reference else interval(b["difference_low"], b["difference_high"])
        report.add(
            f"| {METHODS[m]} | {b['rmse']:.2f} | {interval(b['rmse_low'], b['rmse_high'])} | {difference} | {d_interval} | {b['verdict']} | "
            f"{v['mae']:.2f} | {v['median_error']:.2f} | {signed(v['bias'])} | {v['within_1']:.0%} / {v['within_2']:.0%} / {v['within_3']:.0%} |"
        )
        report.record(section, group, m, **{**v, **b})
    report.add("")
    return boot


def section_clean(report, predictions):
    clean = predictions[predictions["scenario"] == "A"]
    report.add(
        "## 1. Clean data (scenario A)",
        "",
        f"{len(clean)} women. Each woman's last cycle is predicted from all her earlier cycles.",
        "",
    )
    boot = table_methods(report, "clean", "all women", clean)

    agreement = np.abs(clean["pred_model_logged"] - clean["pred_closed_form"])
    report.add(
        f"Cross-check: the model with the next start assumed logged differs from the exact formula "
        f"(κ + sum of lengths) / (γ + number of cycles) by {agreement.mean():.3f} day on average, {agreement.max():.3f} at most.",
        "",
    )
    report.record("clean", "all women", "model_logged", closed_form_mean_abs_difference=float(agreement.mean()), closed_form_max_abs_difference=float(agreement.max()))

    report.add("### By number of history cycles", "", "| History cycles | Women | RMSE mean | RMSE model (logged) | Difference | 95% interval | Verdict |", "| --- | ---: | ---: | ---: | ---: | --- | --- |")
    for label, low, high in (("2 to 5", 2, 5), ("6 to 11", 6, 11), ("12 or more", 12, 999)):
        part = clean[clean["n_history"].between(low, high)]
        b = bootstrap(part, ("mean", "model_logged"))
        report.add(
            f"| {label} | {len(part)} | {b['mean']['rmse']:.2f} | {b['model_logged']['rmse']:.2f} | {signed(b['model_logged']['difference'])} | "
            f"{interval(b['model_logged']['difference_low'], b['model_logged']['difference_high'])} | {b['model_logged']['verdict']} |"
        )
        report.record("clean by history length", label, "model_logged", n=len(part), rmse_mean=b["mean"]["rmse"], **{k: v for k, v in b["model_logged"].items()})
    report.add("")

    report.add(
        "### By regularity of the history",
        "",
        "Median CLD: median absolute difference between consecutive cycles of the history.",
        "",
        "| Median CLD (days) | Women | RMSE mean | RMSE model (logged) | Median error, mean | Median error, model |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    )
    for label, low, high in (("0 to 1", -1, 1), ("1.5 to 2", 1, 2), ("2.5 to 3", 2, 3), ("more than 3", 3, 999)):
        part = clean[(clean["history_median_cld"] > low) & (clean["history_median_cld"] <= high)]
        a, m = measures(part["pred_mean"], part["target"]), measures(part["pred_model_logged"], part["target"])
        report.add(f"| {label} | {len(part)} | {a['rmse']:.2f} | {m['rmse']:.2f} | {a['median_error']:.2f} | {m['median_error']:.2f} |")
        report.record("clean by regularity", label, "model_logged", n=len(part), rmse_mean=a["rmse"], rmse=m["rmse"])
    report.add("")
    return boot


def section_missed_logs(report, predictions):
    report.add(
        "## 2. Data with simulated missed logs (scenarios B and C)",
        "",
        "20 simulated datasets per row. RMSE is computed on all women of the 20 datasets together.",
        "The interval comes from resampling women, each with her 20 rows.",
        "",
    )
    results = {}
    for scenario in ("B", "C"):
        for variant in ("history_only", "anywhere"):
            part = predictions[(predictions["scenario"] == scenario) & (predictions["variant"] == variant)]
            share_target = (part["target_n_biological"] > 1).mean()
            report.add(
                f"### Scenario {scenario}, variant `{variant}`",
                "",
                f"{len(part):,} predictions ({part.groupby('seed').size().mean():.1f} women per dataset). "
                f"{part['history_has_missed_log'].mean():.0%} of histories contain a missed log; "
                f"{share_target:.0%} of targets do.",
                "",
            )
            boot = table_methods(report, "missed logs", f"{scenario}/{variant}", part)
            results[(scenario, variant)] = boot

            # How often the model wins, dataset by dataset.
            per_seed = part.groupby("seed").apply(
                lambda g: pd.Series({m: measures(g[f"pred_{m}"], g["target"])["rmse"] for m in METHODS}), include_groups=False
            )
            wins_logged = int((per_seed["model_logged"] < per_seed["mean"]).sum())
            wins_missed = int((per_seed["model_missed_possible"] < per_seed["mean"]).sum())
            report.add(
                f"Dataset by dataset: RMSE of the mean {per_seed['mean'].mean():.2f} ± {per_seed['mean'].std(ddof=1):.2f}, "
                f"model (logged) {per_seed['model_logged'].mean():.2f} ± {per_seed['model_logged'].std(ddof=1):.2f}, "
                f"model (missed possible) {per_seed['model_missed_possible'].mean():.2f} ± {per_seed['model_missed_possible'].std(ddof=1):.2f}. "
                f"The model (logged) has the lower RMSE in {wins_logged} of 20 datasets, the model (missed possible) in {wins_missed} of 20.",
                "",
            )
            report.record("missed logs", f"{scenario}/{variant}", "model_logged", datasets_won=wins_logged)
            report.record("missed logs", f"{scenario}/{variant}", "model_missed_possible", datasets_won=wins_missed)

            against_median = bootstrap(part, ("median", "model_logged", "model_missed_possible"), reference="median")
            for m in ("model_logged", "model_missed_possible"):
                b = against_median[m]
                report.add(
                    f"Against the median: {SHORT[m]} {signed(b['difference'])} days {interval(b['difference_low'], b['difference_high'])}, {b['verdict'].replace('reference', 'median')}."
                )
                report.record("missed logs against median", f"{scenario}/{variant}", m, **{k: v for k, v in b.items()})
            report.add("")
    return results


def section_where(report, predictions):
    report.add(
        "## 3. Where the differences come from",
        "",
        "### Does her history contain a missed log? (variant `history_only`, targets are single biological cycles)",
        "",
        "| Scenario | History contains a missed log | Predictions | RMSE mean | RMSE median | RMSE model (logged) | Model − mean | 95% interval | Verdict |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    )
    for scenario in ("B", "C"):
        part = predictions[(predictions["scenario"] == scenario) & (predictions["variant"] == "history_only")]
        for flag, label in ((0, "no"), (1, "yes")):
            sub = part[part["history_has_missed_log"] == flag]
            b = bootstrap(sub, ("mean", "median", "model_logged"))
            report.add(
                f"| {scenario} | {label} | {len(sub):,} | {b['mean']['rmse']:.2f} | {b['median']['rmse']:.2f} | {b['model_logged']['rmse']:.2f} | "
                f"{signed(b['model_logged']['difference'])} | {interval(b['model_logged']['difference_low'], b['model_logged']['difference_high'])} | {b['model_logged']['verdict']} |"
            )
            report.record("history has missed log", f"{scenario}/{label}", "model_logged", n=len(sub), rmse_mean=b["mean"]["rmse"], rmse_median=b["median"]["rmse"], **b["model_logged"])
    report.add(
        "",
        "### Does the target contain a missed log? (variant `anywhere`)",
        "",
        "| Scenario | Target contains a missed log | Predictions | RMSE mean | RMSE model (logged) | RMSE model (missed possible) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    )
    for scenario in ("B", "C"):
        part = predictions[(predictions["scenario"] == scenario) & (predictions["variant"] == "anywhere")]
        for flag, label in ((False, "no"), (True, "yes")):
            sub = part[(part["target_n_biological"] > 1) == flag]
            values = {m: measures(sub[f"pred_{m}"], sub["target"])["rmse"] for m in ("mean", "model_logged", "model_missed_possible")}
            report.add(f"| {scenario} | {label} | {len(sub):,} | {values['mean']:.2f} | {values['model_logged']:.2f} | {values['model_missed_possible']:.2f} |")
            report.record("target has missed log", f"{scenario}/{label}", "all", n=len(sub), **{f"rmse_{k}": v for k, v in values.items()})
    report.add("")


def section_designs(report, designs, predictions):
    report.add("## 4. Other designs on the clean data", "")

    unseen = designs[designs["design"] == "unseen"]
    report.add(
        "### Unseen women (5 folds)",
        "",
        f"The four numbers are fitted on the women of the other folds. {len(unseen)} women predicted.",
        "",
    )
    table_methods(report, "design unseen", "5 folds", unseen, methods=("mean", "median", "model_logged", "model_missed_possible"))
    clean = predictions[predictions["scenario"] == "A"].set_index("woman_id")
    change = np.abs(unseen.set_index("woman_id")["pred_model_logged"] - clean["pred_model_logged"].reindex(unseen["woman_id"]).to_numpy())
    report.add(
        f"A woman's prediction changes by {change.mean():.2f} day on average ({change.max():.2f} at most) when she is left out of the fit.",
        "",
    )
    report.record("design unseen", "5 folds", "model_logged", mean_abs_change_from_main=float(change.mean()), max_abs_change_from_main=float(change.max()))
    for detail in sorted(unseen["detail"].unique()):
        report.add(f"- {detail}")
    report.add("")

    report.add("### The paper's design: 10 history cycles and 1 target", "")
    for design, title in (("window_authors_fit", "Fitted with the authors' `fit()` exactly as configured"), ("window_our_fit", "Fitted with our fit")):
        part = designs[designs["design"] == design]
        report.add(f"**{title}.** {len(part)} women. {part['detail'].iloc[0]}.", "")
        table_methods(report, f"design {design}", "10 + 1", part, methods=("mean", "median", "model_logged", "model_missed_possible"))

    report.add(
        "### Shortened histories",
        "",
        "Same women, same targets, same fitted numbers. Only the number of history cycles given to each method changes.",
        "",
        "| History cycles given | Women | RMSE mean | RMSE median | RMSE model (logged) | Model − mean | 95% interval | Verdict |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    )
    for design in sorted(d for d in designs["design"].unique() if d.startswith("shortened_")):
        part = designs[designs["design"] == design]
        b = bootstrap(part, ("mean", "median", "model_logged"))
        n_cycles = int(design.split("_")[1])
        report.add(
            f"| {n_cycles} | {len(part)} | {b['mean']['rmse']:.2f} | {b['median']['rmse']:.2f} | {b['model_logged']['rmse']:.2f} | {signed(b['model_logged']['difference'])} | "
            f"{interval(b['model_logged']['difference_low'], b['model_logged']['difference_high'])} | {b['model_logged']['verdict']} |"
        )
        report.record("design shortened", str(n_cycles), "model_logged", n=len(part), rmse_mean=b["mean"]["rmse"], rmse_median=b["median"]["rmse"], **b["model_logged"])
    report.add("")


def section_intervals(report, predictions):
    report.add(
        "## 5. Prediction intervals of the model",
        "",
        "The model gives a probability to every length. An 80% interval should contain the target 80% of the time.",
        "",
        "| Data | Version of the model | 50% interval: targets inside | width (days) | 80% interval: targets inside | width (days) | 95% interval: targets inside | width (days) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    )
    groups = [("A", "history_only"), ("B", "history_only"), ("B", "anywhere"), ("C", "history_only"), ("C", "anywhere")]
    for scenario, variant in groups:
        part = predictions[(predictions["scenario"] == scenario) & (predictions["variant"] == variant)]
        for name, label in (("logged", "next start assumed logged"), ("missed_possible", "missed log possible")):
            cells = []
            for low, high, level in ((250, 750, 50), (100, 900, 80), (25, 975, 95)):
                lower, upper = part[f"q{low:04d}_{name}"], part[f"q{high:04d}_{name}"]
                inside = float(((lower <= part["target"]) & (part["target"] <= upper)).mean())
                width = float((upper - lower).mean())
                cells += [f"{inside:.0%}", f"{width:.1f}"]
                report.record("intervals", f"{scenario}/{variant}", f"model_{name}", **{f"inside_{level}": inside, f"width_{level}": width})
            data = "A" if scenario == "A" else f"{scenario}, {variant}"
            report.add(f"| {data} | {label} | " + " | ".join(cells) + " |")
    report.add("")


def day_table(days, scenario, variant):
    part = days[(days["scenario"] == scenario) & (days["variant"] == variant)]
    sums = part.groupby("day").sum(numeric_only=True)
    out = pd.DataFrame({"n_women": sums["n_women"]})
    for column in [c for c in sums.columns if c.startswith("sse_")]:
        out[column.replace("sse_", "rmse_")] = np.sqrt(sums[column] / sums["n_women"])
    return out


def section_days(report, days):
    report.add(
        "## 6. Day by day",
        "",
        "On day t the period has not started for t days. Only the women whose target is longer than t are still counted.",
        "The model updates its prediction. \"Mean, static\" keeps the day-0 prediction, as the baselines of the paper do.",
        "\"Mean, updated\" never predicts a day that has already passed: it predicts max(mean, t + 1).",
        "",
    )
    for scenario, variant, title in (
        ("A", "history_only", "Clean data (scenario A)"),
        ("B", "anywhere", "Scenario B, variant `anywhere` (20 datasets together)"),
        ("C", "anywhere", "Scenario C, variant `anywhere` (20 datasets together)"),
    ):
        table = day_table(days, scenario, variant)
        report.add(
            f"### {title}",
            "",
            "| Day | Predictions still counted | Mean, static | Mean, updated | Model (logged) | Model (missed possible) |",
            "| ---: | ---: | ---: | ---: | ---: | ---: |",
        )
        for day in (0, 14, 21, 28, 30, 35, 40):
            r = table.loc[day]
            report.add(
                f"| {day} | {int(r.n_women):,} | {r.rmse_mean_static:.2f} | {r.rmse_mean_updated:.2f} | {r.rmse_model_logged:.2f} | {r.rmse_model_missed_possible:.2f} |"
            )
            report.record("day by day", f"{scenario}/{variant}", f"day {day}", **{k: float(v) for k, v in r.items()})
        report.add("")


# ---------------------------------------------------------------- figure


def style_axes(ax, title, xlabel, ylabel, grid="y"):
    ax.set_title(title, loc="left", color=TEXT_PRIMARY, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color=TEXT_SECONDARY)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE_RULE)
    ax.tick_params(colors=TEXT_MUTED, length=0)
    if grid == "y":
        ax.yaxis.grid(True, color=GRID, linewidth=1)
    else:
        ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def draw_figure(predictions, designs, days, clean_boot, missed_boot):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))
    (ax_diff, ax_shrink), (ax_short, ax_days) = axes

    # 1. Difference of RMSE from the mean baseline, with 95% intervals.
    rows = [("A", "A: no missed log", clean_boot)]
    for scenario, variant in (("B", "history_only"), ("C", "history_only"), ("B", "anywhere"), ("C", "anywhere")):
        where = "history only" if variant == "history_only" else "anywhere"
        rows.append((f"{scenario}{variant}", f"{scenario}: missed logs, {where}", missed_boot[(scenario, variant)]))
    offsets = {"median": 0.24, "model_logged": 0.0, "model_missed_possible": -0.24}
    for position, (_, _, boot) in enumerate(rows):
        y = len(rows) - 1 - position
        for m, offset in offsets.items():
            b = boot[m]
            ax_diff.plot([b["difference_low"], b["difference_high"]], [y + offset] * 2, color=COLOUR[m], linewidth=2, solid_capstyle="round")
            ax_diff.plot(
                b["difference"], y + offset, marker=MARKER[m], color=COLOUR[m], markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5, linestyle="none",
                label=SHORT[m] if position == 0 else None,
            )
    ax_diff.axvline(0, color=TEXT_SECONDARY, linewidth=1)
    ax_diff.set_yticks(range(len(rows)))
    ax_diff.set_yticklabels([label for _, label, _ in reversed(rows)])
    style_axes(ax_diff, "1. RMSE compared with the mean baseline", "RMSE of the method − RMSE of the mean (days)", "", grid="x")
    ax_diff.tick_params(axis="y", colors=TEXT_SECONDARY)
    ax_diff.annotate("better than\nthe mean", xy=(0, 1.0), xycoords=("data", "axes fraction"), xytext=(-6, -2), textcoords="offset points",
                     ha="right", va="top", color=TEXT_MUTED, fontsize=9)
    ax_diff.annotate("worse than\nthe mean", xy=(0, 1.0), xycoords=("data", "axes fraction"), xytext=(6, -2), textcoords="offset points",
                     ha="left", va="top", color=TEXT_MUTED, fontsize=9)
    ax_diff.set_ylim(-0.6, len(rows) - 0.1)
    ax_diff.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=TEXT_SECONDARY, handletextpad=0.3)

    # 2. What the model changes: its prediction against the woman's own mean, clean data.
    clean = predictions[predictions["scenario"] == "A"]
    short = clean["n_history"] <= 5
    low, high = clean["pred_mean"].min() - 1, clean["pred_mean"].max() + 1
    ax_shrink.plot([low, high], [low, high], color=TEXT_SECONDARY, linewidth=1)
    # The fitted mean cycle length kappa/gamma: the value the model pulls every prediction towards.
    fitted = json.loads((HERE / "results" / "training" / "population_numbers.json").read_text())["A/history_only/0"]
    population = fitted["kappa"] / fitted["gamma"]
    ax_shrink.axhline(population, color=BASELINE_RULE, linewidth=1)
    ax_shrink.scatter(clean.loc[~short, "pred_mean"], clean.loc[~short, "pred_model_logged"], s=34, color=COLOUR["model_logged"],
                      edgecolor=SURFACE, linewidth=1, label="6 history cycles or more", zorder=3)
    ax_shrink.scatter(clean.loc[short, "pred_mean"], clean.loc[short, "pred_model_logged"], s=34, color=COLOUR["model_missed_possible"],
                      marker="s", edgecolor=SURFACE, linewidth=1, label="2 to 5 history cycles", zorder=3)
    style_axes(ax_shrink, "2. Clean data: the model against the woman's own mean", "Mean of her history (days)", "Model prediction (days)")
    ax_shrink.annotate("model = her mean", xy=(high - 0.4, high - 0.4), xytext=(-8, 6), textcoords="offset points", ha="right", va="bottom",
                       color=TEXT_SECONDARY, fontsize=9)
    ax_shrink.annotate(f"fitted mean cycle length, {population:.1f} days", xy=(high, population), xytext=(0, -4), textcoords="offset points",
                       ha="right", va="top", color=TEXT_SECONDARY, fontsize=9)
    ax_shrink.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=TEXT_SECONDARY, handletextpad=0.2)

    # 3. Shortened histories.
    lengths, mean_rmse, model_rmse = [], [], []
    for design in sorted(d for d in designs["design"].unique() if d.startswith("shortened_")):
        part = designs[designs["design"] == design]
        lengths.append(int(design.split("_")[1]))
        mean_rmse.append(measures(part["pred_mean"], part["target"])["rmse"])
        model_rmse.append(measures(part["pred_model_logged"], part["target"])["rmse"])
    positions = range(len(lengths))
    ax_short.plot(positions, mean_rmse, color=COLOUR["mean"], linewidth=2, marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5,
                  label="Mean")
    ax_short.plot(positions, model_rmse, color=COLOUR["model_logged"], linewidth=2, marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5,
                  label="Model (logged)")
    ax_short.set_xticks(list(positions))
    ax_short.set_xticklabels([str(n) for n in lengths])
    style_axes(ax_short, "3. Clean data: fewer history cycles given", "Number of history cycles given", "RMSE (days)")
    ax_short.set_ylim(min(model_rmse + mean_rmse) - 0.4, max(mean_rmse + model_rmse) + 0.3)
    ax_short.legend(loc="upper right", frameon=False, fontsize=9, labelcolor=TEXT_SECONDARY)

    # 4. Day by day, scenario B with missed logs anywhere.
    table = day_table(days, "B", "anywhere")
    series = (
        ("rmse_mean_static", "Mean, static", COLOUR["mean"]),
        ("rmse_mean_updated", "Mean, updated", COLOUR["median"]),
        ("rmse_model_logged", "Model (logged)", COLOUR["model_logged"]),
        ("rmse_model_missed_possible", "Model (missed possible)", COLOUR["model_missed_possible"]),
    )
    for column, label, colour in series:
        ax_days.plot(table.index, table[column], color=colour, linewidth=2, label=label)
        ax_days.annotate(label, xy=(table.index[-1], table[column].iloc[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                         color=TEXT_SECONDARY, fontsize=9)
    style_axes(ax_days, "4. Scenario B, missed logs anywhere: day by day", "Day of the running cycle", "RMSE (days), women still waiting")
    ax_days.set_xlim(0, table.index[-1] * 1.42)
    ax_days.set_xticks([0, 10, 20, 30, 40])
    ax_days.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=TEXT_SECONDARY)

    fig.tight_layout(h_pad=2.4, w_pad=2.0)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / "evaluation.png"
    fig.savefig(out, dpi=200)
    return out


def main():
    predictions = pd.read_csv(PROCESSED_DIR / "predictions.csv")
    designs = pd.read_csv(PROCESSED_DIR / "predictions_designs.csv")
    days = pd.read_csv(EVALUATION_DIR / "day_by_day.csv")

    report = Report()
    report.add(
        "# Evaluation",
        "",
        "Written by `assignment/report_evaluation.py`.",
        "",
        "RMSE: root mean square error, in days. MAE: mean absolute error. Median error: median absolute error. "
        "Bias: mean of prediction − target. Intervals are 95% bootstrap intervals over women "
        f"({N_BOOTSTRAP:,} resamples). A method beats the reference when the interval of the difference is entirely below 0.",
        "",
    )
    clean_boot = section_clean(report, predictions)
    missed_boot = section_missed_logs(report, predictions)
    section_where(report, predictions)
    section_designs(report, designs, predictions)
    section_intervals(report, predictions)
    section_days(report, days)

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    (EVALUATION_DIR / "summary.md").write_text("\n".join(report.lines) + "\n")
    pd.DataFrame(report.numbers).to_csv(EVALUATION_DIR / "metrics.csv", index=False)
    out = draw_figure(predictions, designs, days, clean_boot, missed_boot)
    print(f"Wrote {EVALUATION_DIR / 'summary.md'} and metrics.csv")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
