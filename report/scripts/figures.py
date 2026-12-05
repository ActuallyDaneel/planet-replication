"""Figures for the model-design ablation (the report's Claim 1).

    python report/scripts/figures.py [--root ablation_results/runs/ablation]

Run analyze.py first: some figures read its tidy CSVs in report/data. Writes report/figures/*.pdf.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from common import (COLOR, DATA, FIGURES, GRID, INK, INK2, PAPER_FIG4, PAPER_SETTING, SETTINGS, TASKS, TUNED,
                    load_json, parse_root, run_dir, smooth)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "mathtext.fontset": "cm", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "legend.fontsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.6, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
WIDTH = 6.5  # TMLR text width in inches.
LABEL = {"rssm": "RSSM (PlaNet)", "ssm": "SSM (stochastic only)", "det_mean": "Deterministic, paper settings",
         "det_tuned": "Deterministic, tuned (ELU, $3\\cdot10^{-4}$)"}
SERIES = [("rssm", PAPER_SETTING, "-"), ("ssm", PAPER_SETTING, "-"), ("det_mean", PAPER_SETTING, "-"),
          ("det_mean", TUNED["det_mean"], "--")]


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf")
    plt.close(fig)
    print("wrote", FIGURES / f"{name}.pdf")


def learning_curves(root):
    curves = pd.read_csv(root / "curves.csv")
    random = pd.read_csv(DATA / "random_baseline.csv").set_index("task")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.35))
    for ax, (task, title) in zip(axes, TASKS.items()):
        for variant, setting, style in SERIES:
            runs = curves[(curves.task == task) & (curves.stage == "final") & (curves.variant == variant)
                          & (curves.setting == setting)]
            table = runs.pivot(index="episode", columns="seed", values="eval_return").sort_index()
            smoothed = np.stack([smooth(table[s].to_numpy(), 5) for s in table.columns], 1)
            x = table.index.to_numpy()
            color = COLOR[variant]
            ax.fill_between(x, smoothed.min(1), smoothed.max(1), color=color, alpha=0.14 if style == "-" else 0.08,
                            linewidth=0)
            ax.plot(x, smoothed.mean(1), style, color=color, linewidth=1.6 if style == "-" else 1.3)
        for variant, paper_key in (("rssm", "rssm"), ("ssm", "ssm"), ("det_mean", "det")):
            points = PAPER_FIG4[task][paper_key]
            ax.plot(list(points), list(points.values()), "D", markersize=4.5, markerfacecolor="white",
                    markeredgecolor=COLOR[variant], markeredgewidth=1.2, zorder=5)
        ax.axhline(random.loc[task, "random_mean"], color=INK2, linestyle=":", linewidth=1)
        ax.set(title=title, xlabel="Episode", xlim=(0, 510), ylim=(0, 900 if "cart" in task else 700))
        ax.set_xticks([0, 100, 200, 300, 400, 500])
    axes[0].set_ylabel("Test return")
    handles = [Line2D([], [], color=COLOR["rssm"], label=LABEL["rssm"]),
               Line2D([], [], color=COLOR["ssm"], label=LABEL["ssm"]),
               Line2D([], [], color=COLOR["det_mean"], label=LABEL["det_mean"]),
               Line2D([], [], color=COLOR["det_mean"], linestyle="--", linewidth=1.3, label=LABEL["det_tuned"]),
               Line2D([], [], marker="D", linestyle="", markerfacecolor="white", markeredgecolor=INK2,
                      label="Paper, Fig. 4 (median, read off the plot)"),
               Line2D([], [], color=INK2, linestyle=":", linewidth=1, label="Random policy")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.4, handlelength=2.2)
    fig.tight_layout(w_pad=2)
    save(fig, "learning_curves")


def final_scores(root):
    finals = pd.read_csv(DATA / "final_runs.csv")
    random = pd.read_csv(DATA / "random_baseline.csv").set_index("task")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.1))
    models = ["rssm", "ssm", "det_mean"]
    names = ["RSSM", "SSM", "Deterministic"]
    for ax, (task, title) in zip(axes, TASKS.items()):
        ax.axhspan(random.loc[task, "random_mean"] - random.loc[task, "random_sd"],
                   random.loc[task, "random_mean"] + random.loc[task, "random_sd"], color=GRID, alpha=0.7, linewidth=0)
        ax.axhline(random.loc[task, "random_mean"], color=INK2, linestyle=":", linewidth=1)
        for i, variant in enumerate(models):
            for j, condition in enumerate(("paper", "tuned")):
                values = finals[(finals.task == task) & (finals.variant == variant)
                                & (finals.condition == condition)].sort_values("seed").final_mean.to_numpy()
                x = i + (j - 0.5) * 0.36
                filled = condition == "paper"
                ax.scatter(x + np.array([-0.06, 0, 0.06]), values, s=26, zorder=4, linewidths=1.2,
                           facecolors=COLOR[variant] if filled else "white", edgecolors=COLOR[variant])
                ax.plot([x - 0.13, x + 0.13], [values.mean()] * 2, color=INK, linewidth=1.4, zorder=5)
        ax.set_xticks(range(3), names)
        ax.grid(axis="x", visible=False)
        ax.set(title=title, xlim=(-0.6, 2.6), ylim=(0, 900 if "cart" in task else 700))
    axes[0].set_ylabel("Test return, episode 500")
    handles = [Line2D([], [], marker="o", linestyle="", color=INK2, markerfacecolor=INK2, label="Paper settings (left)"),
               Line2D([], [], marker="o", linestyle="", color=INK2, markerfacecolor="white", label="Tuned settings (right)"),
               Line2D([], [], color=INK, linewidth=1.4, label="Mean of 3 seeds"),
               Line2D([], [], color=INK2, linestyle=":", linewidth=1, label="Random policy (band: $\\pm$1 s.d.)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(w_pad=2)
    save(fig, "final_scores")


def prediction():
    pred = pd.read_csv(DATA / "prediction.csv")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.25))
    steps = np.arange(1, 13)
    for ax, (task, title) in zip(axes, TASKS.items()):
        for variant, setting, style in SERIES:
            runs = pred[(pred.task == task) & (pred.variant == variant) & (pred.setting == setting)]
            values = runs[[f"step{k}" for k in steps]].to_numpy()
            color = COLOR[variant]
            ax.fill_between(steps, values.min(0), values.max(0), color=color, alpha=0.12 if style == "-" else 0.07,
                            linewidth=0)
            ax.plot(steps, values.mean(0), style, color=color, marker="o", markersize=2.8,
                    linewidth=1.5 if style == "-" else 1.2)
            ax.plot([0], [runs.filtered.mean()], marker="s", markersize=4.5, color=color,
                    markerfacecolor=color if style == "-" else "white", linestyle="")
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks([0, 1, 2, 4, 6, 8, 10, 12], ["filt.", 1, 2, 4, 6, 8, 10, 12])
        ax.axvline(0.5, color=GRID, linewidth=1)
        ax.set(title=title, xlabel="Imagined steps ahead", xlim=(-0.5, 12.5))
    axes[0].set_ylabel("Reward error (absolute, per step)")
    handles = [Line2D([], [], color=COLOR["rssm"], marker="o", markersize=3, label=LABEL["rssm"]),
               Line2D([], [], color=COLOR["ssm"], marker="o", markersize=3, label=LABEL["ssm"]),
               Line2D([], [], color=COLOR["det_mean"], marker="o", markersize=3, label=LABEL["det_mean"]),
               Line2D([], [], color=COLOR["det_mean"], linestyle="--", marker="o", markersize=3, label=LABEL["det_tuned"])]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.2, handlelength=2.2)
    fig.tight_layout(w_pad=2)
    save(fig, "prediction")


def diagnostics(root):
    metrics = pd.read_csv(root / "metrics_all.csv")
    curves = pd.read_csv(root / "curves.csv")
    runs = [("rssm", "tune", "RSSM (reference)"), ("det_mean", "tune", "Deterministic (no sampling)"),
            ("det_mean_nofree", "diag", "Det., no free nats"), ("det_mse", "diag", "Det., squared-error transition")]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 1.8))
    for variant, stage, label in runs:
        keep = lambda f: f[(f.task == "cartpole_swingup") & (f.stage == stage) & (f.variant == variant)
                           & (f.setting == PAPER_SETTING)].sort_values("episode")
        color = COLOR[variant]
        c = keep(curves)
        axes[0].plot(c.episode, smooth(c.eval_return.to_numpy(), 5), color=color, label=label)
        m = keep(metrics)
        axes[1].plot(m.episode, smooth(m.kl.to_numpy(), 9), color=color)
        axes[2].plot(m.episode, smooth(m.prior_std.to_numpy(), 9), color=color)
    axes[1].axhline(3, color=INK2, linestyle=":", linewidth=1)
    axes[1].text(250, 3.1, "free nats", ha="right", va="bottom", fontsize=6.5, color=INK2)
    axes[2].set_yscale("log")
    axes[2].yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    axes[2].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axes[2].yaxis.set_minor_formatter(NullFormatter())
    axes[0].set(title="Test return", xlabel="Episode", ylim=(0, 800))
    axes[1].set(title="KL(posterior $\\|$ prior), nats", xlabel="Episode", ylim=(0, 4))
    axes[2].set(title="Prior standard deviation", xlabel="Episode")
    for ax in axes:
        ax.set_xlim(0, 255)
    fig.legend(loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0), columnspacing=1.2)
    fig.tight_layout(w_pad=1.5)
    save(fig, "diagnostics")


def tuning_curves(root):
    curves = pd.read_csv(root / "curves.csv")
    curves = curves[(curves.stage == "tune")]
    models = [("rssm", "RSSM (PlaNet)"), ("ssm", "SSM (stochastic only)"), ("det_mean", "Deterministic"),
              ("det_paper", "Deterministic, no KL (dropped)")]
    style = {"relu_1e-3": ("#191919", "-"), "relu_3e-4": ("#191919", "--"),
             "elu_1e-3": ("#6a4ce2", "-"), "elu_3e-4": ("#6a4ce2", "--")}
    names = {"relu_1e-3": "ReLU, $10^{-3}$ (paper)", "relu_3e-4": "ReLU, $3\\cdot10^{-4}$",
             "elu_1e-3": "ELU, $10^{-3}$", "elu_3e-4": "ELU, $3\\cdot10^{-4}$"}
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 1.9), sharey=True)
    for ax, (variant, title) in zip(axes, models):
        for setting in SETTINGS:
            run = curves[(curves.variant == variant) & (curves.setting == setting)].sort_values("episode")
            if run.empty:
                continue
            color, line = style[setting]
            ax.plot(run.episode, smooth(run.eval_return.to_numpy(), 5), line, color=color, linewidth=1.2,
                    label=names[setting])
        ax.set(title=title, xlabel="Episode", xlim=(0, 255), ylim=(0, 850))
    axes[0].set_ylabel("Test return")
    axes[0].legend(loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(2.3, 1.12))
    fig.tight_layout(w_pad=0.8)
    save(fig, "tuning_curves")


def frames(root):
    """Real against imagined frames, 12 steps open loop, cheetah, seed 0, after training."""
    fig, axes = plt.subplots(6, 12, figsize=(WIDTH, 3.55))
    models = [("rssm", PAPER_SETTING, "RSSM"), ("ssm", PAPER_SETTING, "SSM"), ("det_mean", PAPER_SETTING, "Det.")]
    for row, (variant, setting, name) in enumerate(models):
        example = np.load(run_dir(root, "cheetah_run", "final", variant, setting, 0) / "reward_error_example.npz")
        for k in range(12):
            for offset, key in ((0, "real"), (1, "imagined")):
                ax = axes[2 * row + offset, k]
                ax.imshow(example[key][k].transpose(1, 2, 0))
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if k == 0:
                    ax.set_ylabel(f"{name}\n{'real' if key == 'real' else 'imagined'}", fontsize=6.5,
                                  rotation=0, ha="right", va="center")
                if row == 0 and offset == 0:
                    ax.set_title(f"{k + 1}", fontsize=6.5)
    fig.subplots_adjust(wspace=0.04, hspace=0.06)
    save(fig, "frames")


def main():
    root = parse_root()
    learning_curves(root)
    final_scores(root)
    prediction()
    diagnostics(root)
    tuning_curves(root)
    frames(root)


if __name__ == "__main__":
    main()
