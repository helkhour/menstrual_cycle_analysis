#!/usr/bin/env python3
"""Step 3 of the assignment: tables and figure that describe the training runs.

Input, from train.py
    assignment/results/training/fits.csv
    assignment/results/training/trajectories.csv

Output
    assignment/results/training/summary.md
    assignment/results/figures/training_convergence.png

Run from the repository root, after train.py:
    .venv/bin/python -I assignment/report_training.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TRAINING_DIR = HERE / "results" / "training"
FIGURES_DIR = HERE / "results" / "figures"

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
TEXT_MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
# One colour per scenario, always the same.
COLOURS = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a"}
NAMES = {"A": "A: no missed log", "B": "B: missed logs, mean 0.09", "C": "C: missed logs, mean 0.20"}

plt.rcParams.update(
    {
        "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
    }
)

DERIVED = ["mean_cycle_days", "sd_between_women_days", "mean_missed_log_probability"]


def mean_sd(values, digits=2):
    values = np.asarray(values, dtype=float)
    return f"{values.mean():.{digits}f} ± {values.std(ddof=1):.{digits}f}"


def low_high(values, digits=2):
    values = np.asarray(values, dtype=float)
    return f"{values.min():.{digits}f} to {values.max():.{digits}f}"


# ---------------------------------------------------------------- tables


def write_summary(fits):
    main = fits[fits["kind"] == "main"]
    lines = ["# Training runs", "", "Written by `assignment/report_training.py` from `fits.csv`.", ""]

    clean = main[main["scenario"] == "A"].iloc[0]
    lines += [
        "## 1. Clean data (scenario A)",
        "",
        f"{int(clean.women)} women, {int(clean.history_cycles)} history cycles, {int(clean.epochs)} epochs. "
        f"Fitted values are the {clean.numbers_are}.",
        "",
        "| Number | Start value | Fitted value |",
        "| --- | ---: | ---: |",
        f"| κ | {clean.start_kappa:g} | {clean.kappa:.1f} |",
        f"| γ | {clean.start_gamma:g} | {clean.gamma:.2f} |",
        f"| α | {clean.start_alpha:g} | {clean.alpha:.3f} |",
        f"| β | {clean.start_beta:g} | {clean.beta:.0f} |",
        f"| Mean cycle length κ/γ (days) | {clean.start_kappa / clean.start_gamma:.2f} | {clean.mean_cycle_days:.2f} |",
        f"| Spread between women √κ/γ (days) | {np.sqrt(clean.start_kappa) / clean.start_gamma:.2f} | {clean.sd_between_women_days:.2f} |",
        f"| Mean missed-log probability α/(α+β) | {clean.start_alpha / (clean.start_alpha + clean.start_beta):.4f} | {clean.mean_missed_log_probability:.4f} |",
        "",
    ]

    lines += [
        "## 2. Data with simulated missed logs (scenarios B and C)",
        "",
        "One fit per dataset. Values are mean ± standard deviation over the 20 seeds.",
        "",
        "| Scenario | Variant | Women kept | Cycles over 90 days removed | Mean cycle (days) | Spread between women (days) | Fitted missed-log probability | True share of history cycles with a missed log | Epochs (median) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (scenario, variant), part in main[main["scenario"] != "A"].groupby(["scenario", "variant"], sort=True):
        lines.append(
            f"| {scenario} | {variant} | {part.women.mean():.1f} | {part.cycles_removed_over_max_days.mean():.1f} | "
            f"{mean_sd(part.mean_cycle_days)} | {mean_sd(part.sd_between_women_days)} | "
            f"{mean_sd(part.mean_missed_log_probability, 3)} | {mean_sd(part.true_share_history_cycles_with_missed_log, 3)} | "
            f"{int(part.epochs.median())} |"
        )
    lines.append("")

    lines += [
        "## 3. Same fit repeated with other random draws",
        "",
        "Five runs per dataset (the main fit and four repeats). Values are lowest to highest.",
        "\"Averaged\" is the average over the last 250 epochs, which is what the fits keep. \"Last epoch\" is shown for comparison.",
        "",
        "| Dataset | Mean cycle, averaged (days) | Mean cycle, last epoch (days) | Spread between women, averaged (days) | Spread between women, last epoch (days) | Missed-log probability, averaged | Epochs |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    repeated = fits[(fits["label"] == "main") & fits["kind"].isin(["main", "restart"])]
    ranges = {"averaged": [], "last": []}
    for (scenario, variant, seed), part in repeated.groupby(["scenario", "variant", "seed"], sort=True):
        if len(part) < 5:
            continue
        ranges["averaged"].append(part.mean_cycle_days.max() - part.mean_cycle_days.min())
        ranges["last"].append(part.last_mean_cycle_days.max() - part.last_mean_cycle_days.min())
        lines.append(
            f"| {scenario} / {variant} / seed {seed} | {low_high(part.mean_cycle_days)} | {low_high(part.last_mean_cycle_days)} | "
            f"{low_high(part.sd_between_women_days)} | {low_high(part.last_sd_between_women_days)} | "
            f"{low_high(part.mean_missed_log_probability, 4)} | {int(part.epochs.min())} to {int(part.epochs.max())} |"
        )
    lines += [
        "",
        f"Largest difference of mean cycle length between two runs on the same dataset: "
        f"{max(ranges['averaged']):.2f} day with the average, {max(ranges['last']):.2f} day with the last epoch.",
        "",
    ]

    lines += [
        "## 4. One setting changed at a time",
        "",
        "Three datasets: A, B and C (variant `history_only`, seed 0). The first row of each block is the main fit.",
        "",
        "| Dataset | Setting | Epochs | Mean cycle (days) | Spread between women (days) | Missed-log probability |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    explain = {
        "main": "main fit (repository settings, convergence rule on fixed draws)",
        "authors_stopping_rule": "the authors' stopping rule, 5 runs (lowest to highest)",
        "1000_epochs_no_rule": "no stopping rule, 1000 epochs",
        "start_paper_180_6_2_20": "start values of the paper (180, 6, 2, 20)",
        "start_60_2_0.01_0.1": "start values (60, 2, 0.01, 0.1)",
        "start_60_2_1_1": "start values (60, 2, 1, 1)",
        "draws_2000": "2000 draws per step instead of 500",
        "max_skips_100": "up to 100 missed starts per cycle instead of 10",
        "keep_cycles_over_90_days": "recorded cycles over 90 days kept",
        "paper_settings": "the paper's settings (its start values, 100 missed starts, 1000 draws)",
    }
    sens = fits[(fits["variant"] == "history_only") & (fits["seed"] == 0) & ((fits["kind"] == "sensitivity") | ((fits["kind"] == "main")))]
    for scenario in ("A", "B", "C"):
        block = sens[sens["scenario"] == scenario]
        for label in explain:
            part = block[block["label"] == label]
            if part.empty:
                continue
            if len(part) > 1:
                lines.append(
                    f"| {scenario} | {explain[label]} | {int(part.epochs.min())} to {int(part.epochs.max())} | {low_high(part.mean_cycle_days)} | "
                    f"{low_high(part.sd_between_women_days)} | {low_high(part.mean_missed_log_probability, 4)} |"
                )
            else:
                r = part.iloc[0]
                lines.append(
                    f"| {scenario} | {explain[label]} | {int(r.epochs)} | {r.mean_cycle_days:.2f} | {r.sd_between_women_days:.2f} | "
                    f"{r.mean_missed_log_probability:.4f} |"
                )
    lines.append("")
    (TRAINING_DIR / "summary.md").write_text("\n".join(lines))


# ---------------------------------------------------------------- figure


def style_axes(ax, title, ylabel):
    ax.set_title(title, loc="left", color=TEXT_PRIMARY, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("Epoch (one optimisation step)", color=TEXT_SECONDARY)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(colors=TEXT_MUTED, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def draw_figure(fits, trajectories):
    trajectories = trajectories.copy()
    trajectories["mean_cycle_days"] = trajectories["kappa"] / trajectories["gamma"]
    trajectories["sd_between_women_days"] = np.sqrt(trajectories["kappa"]) / trajectories["gamma"]
    trajectories["mean_missed_log_probability"] = trajectories["alpha"] / (trajectories["alpha"] + trajectories["beta"])

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    (ax_loss, ax_mean), (ax_sd, ax_pi) = axes
    main = fits[(fits["kind"] == "main") & (fits["variant"] == "history_only") & (fits["seed"] == 0)].set_index("scenario")

    for scenario, path in trajectories.groupby("scenario", sort=True):
        colour = COLOURS[scenario]
        checks = path.dropna(subset=["loss_fixed_draws"])
        ax_loss.plot(
            checks["epoch"],
            checks["loss_fixed_draws"] - checks["loss_fixed_draws"].min(),
            color=colour,
            linewidth=2,
            marker="o",
            markersize=6,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
            label=NAMES[scenario],
        )
        ax_mean.plot(path["epoch"], path["mean_cycle_days"], color=colour, linewidth=2)
        ax_sd.plot(path["epoch"], path["sd_between_women_days"], color=colour, linewidth=2)
        ax_pi.plot(path["epoch"], path["mean_missed_log_probability"], color=colour, linewidth=2)
        # Direct label at the end of the line, and the simulated truth as a thin line.
        end = path.iloc[-1]
        ax_pi.annotate(
            f"{scenario}: {end['mean_missed_log_probability']:.3f}",
            xy=(end["epoch"], end["mean_missed_log_probability"]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=TEXT_SECONDARY,
            fontsize=9,
        )
        truth = main.loc[scenario, "true_share_history_cycles_with_missed_log"]
        if truth > 0:
            ax_pi.axhline(truth, color=colour, linewidth=1, alpha=0.45)
            ax_pi.annotate(
                f"simulated in {scenario}: {truth:.3f}",
                xy=(0.02, truth),
                xycoords=("axes fraction", "data"),
                xytext=(0, 3),
                textcoords="offset points",
                va="bottom",
                color=TEXT_SECONDARY,
                fontsize=9,
            )

    style_axes(ax_loss, "1. Loss with fixed draws, above its lowest value", "Loss − lowest loss")
    style_axes(ax_mean, "2. Mean cycle length κ/γ", "Days")
    style_axes(ax_sd, "3. Spread between women √κ/γ", "Days")
    style_axes(ax_pi, "4. Mean missed-log probability α/(α+β)", "Probability")
    ax_pi.set_xlim(0, trajectories["epoch"].max() * 1.16)

    # Where the authors' stopping rule ended training on the clean data.
    rule = fits[(fits["label"] == "authors_stopping_rule") & (fits["scenario"] == "A")]
    if len(rule):
        last = int(rule["epochs"].max())
        ax_sd.axvline(last, color=TEXT_SECONDARY, linewidth=1)
        ax_sd.annotate(
            f"the authors' stopping rule ended\ntraining here ({int(rule['epochs'].min())} to {last} epochs)",
            xy=(last, 0.97),
            xycoords=("data", "axes fraction"),
            xytext=(48, 0),
            textcoords="offset points",
            va="top",
            color=TEXT_SECONDARY,
            fontsize=9,
        )

    handles, labels = ax_loss.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=10,
        labelcolor=TEXT_SECONDARY,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=2.2, w_pad=2.2)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / "training_convergence.png"
    fig.savefig(out, dpi=200)
    return out


def main():
    fits = pd.read_csv(TRAINING_DIR / "fits.csv")
    trajectories = pd.read_csv(TRAINING_DIR / "trajectories.csv")
    write_summary(fits)
    out = draw_figure(fits, trajectories)
    print(f"Wrote {TRAINING_DIR / 'summary.md'}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
