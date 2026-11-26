#!/usr/bin/env python3
"""Step 2 of the assignment: descriptive figure of the cleaned data.

Input
    assignment/data/processed/cycles_clean.csv   from clean_data.py
    assignment/data/processed/women.csv          from clean_data.py

Output
    assignment/results/figures/data_overview.png

Run from the repository root, after clean_data.py:
    .venv/bin/python -I assignment/figures_data.py

The figure has four panels. Each panel is a count of cycles or of women.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files, never open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROCESSED_DIR = HERE / "data" / "processed"
FIGURES_DIR = HERE / "results" / "figures"

# Colours: one series colour, neutral text and grid.
SURFACE = "#fcfcfb"
SERIES = "#2a78d6"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
TEXT_MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"

plt.rcParams.update(
    {
        "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
    }
)


def style_axes(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", color=TEXT_PRIMARY, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color=TEXT_SECONDARY)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.spines["bottom"].set_linewidth(1)
    ax.tick_params(colors=TEXT_MUTED, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def count_bars(ax, values, step):
    """Draw one bar per value of width `step`, with a gap between neighbouring bars."""
    values = np.asarray(values, dtype=float)
    edges = np.arange(values.min() - step / 2, values.max() + step, step)
    counts, edges = np.histogram(values, bins=edges)
    centres = (edges[:-1] + edges[1:]) / 2
    ax.bar(centres, counts, width=step * 0.78, color=SERIES, linewidth=0)
    return counts


def mark(ax, x, text, y_fraction=0.93, align="left"):
    """A thin vertical reference line with a text label next to it."""
    ax.axvline(x, color=TEXT_SECONDARY, linewidth=1)
    offset = 6 if align == "left" else -6
    ax.annotate(
        text,
        xy=(x, y_fraction),
        xycoords=("data", "axes fraction"),
        xytext=(offset, 0),
        textcoords="offset points",
        ha=align,
        va="top",
        color=TEXT_SECONDARY,
        fontsize=9,
    )


def main():
    cycles = pd.read_csv(PROCESSED_DIR / "cycles_clean.csv")
    women = pd.read_csv(PROCESSED_DIR / "women.csv")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    lengths = cycles["cycle_length"].to_numpy()
    poisson_sd = float(np.sqrt(lengths.mean()))

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4))
    (ax_a, ax_b), (ax_c, ax_d) = axes

    # A. Length of every cycle.
    count_bars(ax_a, lengths, step=1)
    style_axes(ax_a, f"A. Cycle length ({len(lengths):,} cycles)", "Cycle length (days)", "Number of cycles")
    mark(ax_a, lengths.mean(), f"mean {lengths.mean():.1f} days")

    # B. How many cycles each woman recorded.
    n_cycles = women["n_cycles"].to_numpy()
    count_bars(ax_b, n_cycles, step=1)
    style_axes(ax_b, f"B. Cycles recorded per woman ({len(women)} women)", "Number of cycles", "Number of women")
    mark(ax_b, np.median(n_cycles), f"median {np.median(n_cycles):.0f} cycles")

    # C. How much one woman's cycle lengths vary, against what a Poisson model assumes.
    sd = women["sd_length"].to_numpy()
    count_bars(ax_c, np.round(sd * 2) / 2, step=0.5)
    style_axes(
        ax_c,
        "C. Spread of each woman's cycle lengths",
        "Standard deviation of her cycle lengths (days)",
        "Number of women",
    )
    mark(ax_c, np.median(sd), f"median {np.median(sd):.1f} days", align="left")
    mark(ax_c, poisson_sd, f"assumed by a Poisson\nmodel: {poisson_sd:.1f} days", align="left")
    ax_c.set_xlim(0, max(sd.max(), poisson_sd) + 2.6)

    # D. The paper's regularity measure: median cycle length difference (CLD).
    cld = women["median_cld"].to_numpy()
    count_bars(ax_d, cld, step=0.5)
    style_axes(
        ax_d,
        "D. Median difference between consecutive cycles (CLD)",
        "Median CLD (days)",
        "Number of women",
    )
    mark(ax_d, np.median(cld), f"median {np.median(cld):.1f} days")

    fig.tight_layout(h_pad=2.2, w_pad=2.2)
    out = FIGURES_DIR / "data_overview.png"
    fig.savefig(out, dpi=200)
    print(f"Wrote {out}")
    print(f"Mean cycle length {lengths.mean():.2f} days; Poisson-implied SD {poisson_sd:.2f} days")
    print(f"Within-woman SD: median {np.median(sd):.2f}, share below the Poisson value {np.mean(sd < poisson_sd):.1%}")


if __name__ == "__main__":
    main()
