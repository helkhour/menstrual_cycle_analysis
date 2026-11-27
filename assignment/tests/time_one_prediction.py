#!/usr/bin/env python3
"""Timing behind section 6 of the report (embedding the model in an iOS app).

Run from the repository root, after train.py:
    .venv/bin/python -I assignment/tests/time_one_prediction.py     a few seconds

For one woman, it times the predictions for every day of the running cycle (days 0 to 89)
with the authors' predict(), using the four numbers fitted on the clean data. It also prints
the prediction with one cycle of history and with none. It writes nothing.
"""
import json
import platform
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

ASSIGNMENT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ASSIGNMENT))

import numpy as np
import torch

import ragged

TRAINING = ASSIGNMENT / "results" / "training"
HISTORIES = {
    "3 cycles": [27, 27, 25],
    "12 cycles": [27, 27, 25, 29, 30, 28, 26, 27, 31, 28, 27, 29],
}
DAYS = np.arange(0, 90)
REPEATS = 5


def predict(model, history, n_draws, s_predict, days):
    """One call to the authors' predict() for one woman. Returns (seconds, mean per day)."""
    torch.manual_seed(0)
    start = time.perf_counter()
    out = model.predict(
        np.array(history, dtype=float).reshape(1, -1),
        s_predict=s_predict,
        M=(1, n_draws),
        x_predict_max=ragged.MAX_CYCLE_DAYS,
        posterior_type=["mean"],
        day_range=days,
    )
    return time.perf_counter() - start, np.asarray(out["mean"]).ravel()


def main():
    numbers = json.loads((TRAINING / "population_numbers.json").read_text())["A/history_only/0"]
    model = ragged.model_with_numbers(numbers, numbers["s_max"])
    print(f"Computer: {platform.machine()}, {torch.get_num_threads()} threads for PyTorch")

    predict(model, HISTORIES["3 cycles"], 500, 0, DAYS)  # first call is slower, not counted
    modes = (("logged", 0), ("missed possible", ragged.REPO_SETTINGS["s_predict"]))
    for name, history in HISTORIES.items():
        for n_draws in (500, 2000, 20000):
            for label, s_predict in modes:
                runs = [predict(model, history, n_draws, s_predict, DAYS) for _ in range(REPEATS)]
                milliseconds = 1000 * np.median([seconds for seconds, _ in runs])
                means = runs[-1][1]
                print(
                    f"{name:9s} | {n_draws:6d} draws | {label:15s} | days 0 to 89: {milliseconds:6.1f} ms"
                    f" | day 0: {means[0]:.2f}, day 35: {means[35]:.2f}"
                )

    for name, history in (("1 cycle of 27 days", [27]), ("no history", [])):
        _, means = predict(model, history, 20000, 0, np.array([0]))
        print(f"{name}: prediction {means[0]:.2f} days")
    print(f"Population mean (kappa / gamma): {numbers['kappa'] / numbers['gamma']:.2f} days")
    print(f"File of 20,000 pairs, 8 bytes per number: {20000 * 2 * 8 / 1000:.0f} KB")


if __name__ == "__main__":
    main()
