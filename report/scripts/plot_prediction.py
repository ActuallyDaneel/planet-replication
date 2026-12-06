"""Plot paired full-history vs short-history reward prediction errors."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CHECKPOINT_COLORS = ("#1C78E5", "#FF6B28", "#00B89C")
FULL_COLOR = CHECKPOINT_COLORS[0]
SHORT_COLOR = CHECKPOINT_COLORS[1]
INK = "#242424"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions_csv", type=Path)
    parser.add_argument("--out", type=Path, default=Path("claim2_prediction"))
    args = parser.parse_args()

    data = pd.read_csv(args.predictions_csv).sort_values(
        ["horizon", "seed", "env_seed"]
    )
    required = {
        "seed", "env_seed", "horizon", "full_error", "short_error",
        "error_reduction",
    }
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing))}")

    horizons = sorted(data["horizon"].unique())
    seeds = sorted(data["seed"].unique())
    means = data.groupby("horizon")[["full_error", "short_error"]].mean()

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "CMU Serif", "STIXGeneral", "DejaVu Serif"],
        "font.size": 10,
        "axes.titlesize": 11,
        "legend.fontsize": 8,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "pdf.fonttype": 42,
    })

    fig, (mae_ax, paired_ax) = plt.subplots(
        1, 2, figsize=(8.0, 3.15), width_ratios=(1, 1.2)
    )
    x = np.arange(len(horizons))

    # Mean forecast error by history condition. Lines intentionally have no markers.
    mae_ax.plot(
        x, means.loc[horizons, "full_error"], color=FULL_COLOR,
        linewidth=1.9, label="Full history",
    )
    mae_ax.plot(
        x, means.loc[horizons, "short_error"], color=SHORT_COLOR,
        linewidth=1.9, label="Last 5 observations",
    )
    mae_ax.set_xticks(x, [str(h) for h in horizons])
    mae_ax.set_xlabel("Forecast horizon (steps)")
    mae_ax.set_ylabel("Mean absolute reward error")
    mae_ax.set_title("Forecast error by history")
    mae_ax.grid(axis="y", color="#E1E1E1", linewidth=0.75)
    mae_ax.legend(loc="upper left", frameon=False)

    # Each dot is one matched start. Positive short-minus-full values favor full history.
    for i, seed in enumerate(seeds):
        color = CHECKPOINT_COLORS[i % len(CHECKPOINT_COLORS)]
        for j, horizon in enumerate(horizons):
            values = data.loc[
                (data["seed"] == seed) & (data["horizon"] == horizon),
                "error_reduction",
            ].sort_values().to_numpy()
            offsets = np.linspace(-0.17, 0.17, len(values))
            paired_ax.scatter(
                j + offsets, values, color=color, alpha=0.58,
                edgecolors="none", s=27,
                label=f"Checkpoint {seed}" if j == 0 else None,
            )

    overall = data.groupby("horizon")["error_reduction"].mean()
    paired_ax.scatter(
        x, overall.loc[horizons], marker="D", s=65, color=INK,
        edgecolor="white", linewidth=1.1, zorder=4, label="Mean",
    )
    paired_ax.set_xticks(x, [str(h) for h in horizons])
    paired_ax.set_xlabel("Forecast horizon (steps)")
    paired_ax.set_ylabel("Short − full-history absolute error")
    paired_ax.set_title("Paired error reduction")
    paired_ax.grid(axis="y", color="#E1E1E1", linewidth=0.75)
    paired_ax.axhline(0, color="#777777", linestyle="--", linewidth=0.9)
    paired_ax.legend(loc="upper left", frameon=False, ncol=2)

    for ax in (mae_ax, paired_ax):
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#666666")
        ax.tick_params(length=3, pad=3, color="#666666")

    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.18, top=0.83, wspace=0.43)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(args.out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
