"""Plot paired PlaNet memory effects from the formal evaluation."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CHECKPOINT_COLORS = ("#1C78E5", "#FF6B28", "#00B89C")
INK = "#242424"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired_csv", type=Path)
    parser.add_argument("--out", type=Path, default=Path("claim2_memory"))
    args = parser.parse_args()

    pairs = pd.read_csv(args.paired_csv).sort_values(["seed", "env_seed"])
    pairs["Normal vision"] = pairs["window_A"] - pairs["window_B"]
    pairs["Blackout"] = pairs["window_C"] - pairs["window_D"]
    pairs["Interaction"] = pairs["Blackout"] - pairs["Normal vision"]
    means = pairs.groupby("seed")[["Normal vision", "Blackout", "Interaction"]].mean()

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "CMU Serif", "STIXGeneral", "DejaVu Serif"],
        "font.size": 10,
        "axes.titlesize": 11,
        "legend.fontsize": 9,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "pdf.fonttype": 42,
    })
    fig, (gaps, interaction) = plt.subplots(
        1, 2, figsize=(8.0, 3.15), width_ratios=(1, 1.2)
    )
    for i, (seed, row) in enumerate(means.iterrows()):
        color = CHECKPOINT_COLORS[i % len(CHECKPOINT_COLORS)]
        gaps.plot(
            [0, 1], row[["Normal vision", "Blackout"]], "-",
            color=color, linewidth=1.8, label=f"Checkpoint {seed}",
        )
        values = pairs.loc[pairs["seed"] == seed, "Interaction"].sort_values()
        offsets = np.linspace(-0.16, 0.16, len(values))
        offsets = np.concatenate((offsets[::2], offsets[1::2]))
        interaction.scatter(
            i + offsets, values, color=color, alpha=0.58, edgecolors="none", s=29,
        )
        interaction.scatter(
            i, row["Interaction"], marker="D", s=65, color=color,
            edgecolor="white", linewidth=1.1, zorder=4,
        )

    handles, labels = gaps.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False)
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.18, top=0.79, wspace=0.43)

    gaps.set_xticks([0, 1], ["Normal vision", "Blackout"])
    gaps.set_xlim(-0.16, 1.16)
    gaps.set_ylabel("Full − short history return")
    gaps.set_title("History benefit by condition")
    gaps.grid(axis="y", color="#E1E1E1", linewidth=0.75)
    gaps.axhline(0, color="#777777", linestyle="--", linewidth=0.9)

    interaction.set_xticks(range(len(means)), [str(seed) for seed in means.index])
    interaction.set_xlim(-0.5, len(means) - 0.5)
    interaction.set_xlabel("Checkpoint seed")
    interaction.set_ylabel("Additional history benefit\nunder blackout")
    interaction.set_title("Effect across matched runs")
    interaction.grid(axis="y", color="#E1E1E1", linewidth=0.75)
    interaction.axhline(0, color="#777777", linestyle="--", linewidth=0.9)

    for ax in (gaps, interaction):
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#666666")
        ax.tick_params(length=3, pad=3, color="#666666")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(args.out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
