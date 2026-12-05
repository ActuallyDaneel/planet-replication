"""Poster versions of the report's figures, sized to the UZH A0 template's picture slots (variant 2).

    python report/scripts/poster_figures.py [--root ablation_results/runs/ablation]

Run analyze.py first. Writes report/poster/fig_learning_curves.png and fig_prediction.png at the exact size of their
slots, so they are placed 1:1 and the poster's text and figure lettering stay in proportion.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from common import COLOR, DATA, GRID, INK, INK2, PAPER_FIG4, PAPER_SETTING, REPORT, TASKS, TUNED, parse_root, smooth

OUT = REPORT / "poster"
DPI = 200
# Slot sizes in points, from the template (picture placeholders 14 and 17 of layout "Poster Variante 2").
HERO = (1463, 799)
SIDE = (703, 749)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Source Sans Pro", "Source Sans 3", "Segoe UI", "Arial"],
    "font.size": 26, "axes.titlesize": 30, "axes.titleweight": "bold", "axes.labelsize": 26,
    "xtick.labelsize": 22, "ytick.labelsize": 22, "legend.fontsize": 23,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 1.2, "axes.axisbelow": True, "axes.linewidth": 1.4,
    "xtick.major.width": 1.4, "ytick.major.width": 1.4, "xtick.major.size": 7, "ytick.major.size": 7,
})
SERIES = [("rssm", PAPER_SETTING, "-", "RSSM (PlaNet)"), ("ssm", PAPER_SETTING, "-", "SSM (stochastic only)"),
          ("det_mean", PAPER_SETTING, "-", "Deterministic"),
          ("det_mean", TUNED["det_mean"], "--", "Deterministic, tuned")]


def inches(size):
    return size[0] / 72, size[1] / 72


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=DPI)  # No tight bbox: the image must keep the slot's exact size.
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def learning_curves(root):
    curves = pd.read_csv(root / "curves.csv")
    random = pd.read_csv(DATA / "random_baseline.csv").set_index("task")
    fig, axes = plt.subplots(1, 2, figsize=inches(HERO))
    for ax, (task, title) in zip(axes, TASKS.items()):
        for variant, setting, style, _ in SERIES:
            runs = curves[(curves.task == task) & (curves.stage == "final") & (curves.variant == variant)
                          & (curves.setting == setting)]
            table = runs.pivot(index="episode", columns="seed", values="eval_return").sort_index()
            smoothed = np.stack([smooth(table[s].to_numpy(), 5) for s in table.columns], 1)
            x = table.index.to_numpy()
            ax.fill_between(x, smoothed.min(1), smoothed.max(1), color=COLOR[variant],
                            alpha=0.15 if style == "-" else 0.08, linewidth=0)
            ax.plot(x, smoothed.mean(1), style, color=COLOR[variant], linewidth=5 if style == "-" else 4)
        for variant, key in (("rssm", "rssm"), ("ssm", "ssm"), ("det_mean", "det")):
            points = PAPER_FIG4[task][key]
            ax.plot(list(points), list(points.values()), "D", markersize=15, markerfacecolor="white",
                    markeredgecolor=COLOR[variant], markeredgewidth=3.5, zorder=5)
        ax.axhline(random.loc[task, "random_mean"], color=INK2, linestyle=":", linewidth=3)
        ax.set(title=title, xlabel="Episode", xlim=(0, 510), ylim=(0, 900 if "cart" in task else 700))
        ax.set_xticks([0, 100, 200, 300, 400, 500])
    axes[0].set_ylabel("Test return")
    handles = [Line2D([], [], color=COLOR[v], linestyle=s, linewidth=5 if s == "-" else 4, label=label)
               for v, _, s, label in SERIES]
    handles += [Line2D([], [], marker="D", linestyle="", markersize=13, markerfacecolor="white",
                       markeredgecolor=INK2, markeredgewidth=3, label="Paper (Fig. 4)"),
                Line2D([], [], color=INK2, linestyle=":", linewidth=3, label="Random policy")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0),
               columnspacing=2.5, handlelength=2.4)
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.12, top=0.80, wspace=0.16)
    save(fig, "fig_learning_curves")


def prediction():
    pred = pd.read_csv(DATA / "prediction.csv")
    fig, axes = plt.subplots(2, 1, figsize=inches(SIDE))
    steps = np.arange(1, 13)
    for ax, (task, title) in zip(axes, TASKS.items()):
        for variant, setting, style, _ in SERIES[:3]:
            runs = pred[(pred.task == task) & (pred.variant == variant) & (pred.setting == setting)]
            values = runs[[f"step{k}" for k in steps]].to_numpy()
            ax.fill_between(steps, values.min(0), values.max(0), color=COLOR[variant], alpha=0.14, linewidth=0)
            ax.plot(steps, values.mean(0), style, color=COLOR[variant], linewidth=4.5, marker="o", markersize=8)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks([1, 2, 4, 6, 8, 10, 12])
        ax.set_xlim(0.6, 12.4)
        ax.set_title(title, loc="left")
        ax.set_ylabel("Reward error")
    axes[1].set_xlabel("Imagined steps ahead")
    handles = [Line2D([], [], color=COLOR[v], linewidth=4.5, marker="o", markersize=8, label=label.split(" (")[0])
               for v, _, _, label in SERIES[:3]]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.0, handlelength=1.8)
    fig.subplots_adjust(left=0.17, right=0.98, bottom=0.09, top=0.88, hspace=0.38)
    save(fig, "fig_prediction")


def main():
    root = parse_root()
    learning_curves(root)
    prediction()


if __name__ == "__main__":
    main()
