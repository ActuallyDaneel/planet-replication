"""Shared paths, labels and loaders for the report's analysis and figure scripts.

The raw results are the runner's output in ablation_results/runs/ablation (see the README). Pass another
root with --root if they live elsewhere. Nothing here writes into the results folder.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPORT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = REPORT.parent / "ablation_results" / "runs" / "ablation"
DATA, TABLES, FIGURES = REPORT / "data", REPORT / "tables", REPORT / "figures"

TASKS = {"cartpole_swingup": "Cartpole swingup", "cheetah_run": "Cheetah run"}
PAPER_SETTING = "relu_1e-3"
# Setting chosen for each model by the cartpole tuning (runs/ablation/report.md, tuning table).
TUNED = {"rssm": "relu_1e-3", "ssm": "relu_1e-3", "det_mean": "elu_3e-4"}
SETTINGS = ["relu_1e-3", "relu_3e-4", "elu_1e-3", "elu_3e-4"]
SETTING_TEX = {"relu_1e-3": r"ReLU, $10^{-3}$", "relu_3e-4": r"ReLU, $3\cdot10^{-4}$",
               "elu_1e-3": r"ELU, $10^{-3}$", "elu_3e-4": r"ELU, $3\cdot10^{-4}$"}
MODEL_TEX = {"rssm": "RSSM (PlaNet)", "ssm": "SSM (stochastic only)", "det_mean": "Deterministic",
             "det_paper": "Deterministic, no KL", "det_mean_nofree": "Det., no free nats",
             "det_mse": "Det., squared-error transition"}

# Figure 4 of Hafner et al. (2019): medians over 5 seeds x 10 trajectories, read off the plot by eye
# (about +-20). "det" is the paper's purely deterministic GRU.
PAPER_FIG4 = {
    "cartpole_swingup": {"rssm": {100: 520, 250: 740, 500: 825},
                         "ssm": {100: 290, 250: 345, 500: 425},
                         "det": {100: 160, 250: 170, 500: 185}},
    "cheetah_run": {"rssm": {100: 420, 250: 530, 500: 595},
                    "ssm": {100: 75, 250: 100, 500: 105},
                    "det": {100: 30, 250: 20, 500: 25}},
}

# Colours: validated with the dataviz skill's validator (all pairs, light surface). Colour follows the model;
# the tuned deterministic model shares the deterministic colour and is told apart by a dashed line.
COLOR = {"rssm": "#257de0", "ssm": "#f47230", "det_mean": "#00b894",
         "det_mean_nofree": "#f2a600", "det_mse": "#ec4647", "det_paper": "#8a8a8a"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def parse_root() -> Path:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="runs/ablation folder")
    root = parser.parse_args().root
    if not (root / "runs.csv").exists():
        raise SystemExit(f"{root} has no runs.csv: pass the runner's output folder with --root")
    return root


def run_dir(root: Path, task: str, stage: str, variant: str, setting: str, seed: int) -> Path:
    if stage == "final":
        return root / task / "final" / variant / setting / f"seed{seed}"
    return root / task / stage / variant / setting


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def final_runs(root: Path) -> pd.DataFrame:
    """One row per final run, with the condition(s) it belongs to."""
    runs = pd.read_csv(root / "runs.csv")
    runs = runs[runs.stage == "final"].copy()
    rows = []
    for _, run in runs.iterrows():
        for condition in ("paper", "tuned"):
            wanted = PAPER_SETTING if condition == "paper" else TUNED[run.variant]
            if run.setting == wanted:
                rows.append({**run.to_dict(), "condition": condition})
    return pd.DataFrame(rows)


def random_returns(root: Path, task: str) -> np.ndarray:
    """Returns of the 5 random-action seed episodes that start every final run of this task."""
    values = [np.load(path)["rewards"][:5].sum(1) for path in sorted((root / task / "final").glob("*/*/seed*/episodes_compact.npz"))]
    return np.concatenate(values)


def smooth(values: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average that shrinks its window at the ends instead of padding."""
    half = window // 2
    return np.array([values[max(0, i - half): i + half + 1].mean() for i in range(len(values))])
