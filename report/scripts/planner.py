"""Tables, figure and numbers for the planner study (the report's Claim 3).

    python report/scripts/planner.py [--root runs/study]

Reads the study's results.jsonl per task and study.log (for run times), both committed under runs/study.
Writes tables/planner.tex (full grid), tables/planner_summary.tex, figures/planner.pdf and
data/planner_numbers.json. Every number about Claim 3 in
main.tex comes from that JSON or the table.
"""
import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from common import COLOR, DATA, FIGURES, INK, INK2, REPORT, TABLES, TASKS

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "mathtext.fontset": "cm", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "legend.fontsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.6, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
WIDTH = 6.5
HORIZONS, CANDIDATES = (6, 8, 12, 14), (100, 300, 1000)
SETTINGS = [(h, j) for h in HORIZONS for j in CANDIDATES]
PAPER = (12, 1000)
SEEDS = ("seed0", "seed1", "seed2")
# Table 1 of Hafner et al. (2019): mean over 5 seeds x 10 trajectories.
PAPER_TABLE1 = {"cartpole_swingup": {"planet": 821, "simulator": 850},
                "cheetah_run": {"planet": 662, "simulator": 656}}
# Colour follows the entity: the learned model is PlaNet's RSSM (blue, as in Claim 1); the true simulator is a
# neutral reference. Candidate count is told apart by line style, not colour.
SIM_COLOR, LEARNED_COLOR = INK, COLOR["rssm"]
STYLE = {100: ":", 300: "--", 1000: "-"}
BOOTSTRAPS = 4000


def ranks(values: np.ndarray) -> np.ndarray:
    """1 is the best; ranks along the last axis."""
    return (-values).argsort(-1).argsort(-1).astype(float) + 1


def spearman(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ra, rb = ranks(a), ranks(b)
    ra -= ra.mean(-1, keepdims=True)
    rb -= rb.mean(-1, keepdims=True)
    return (ra * rb).sum(-1) / np.sqrt((ra ** 2).sum(-1) * (rb ** 2).sum(-1))


def load(root: Path, task: str) -> tuple[dict, dict, dict]:
    """Simulator scores per setting, learned scores per seed and setting, and screen scores per seed."""
    rows = [json.loads(line) for line in (root / task / "results.jsonl").read_text().splitlines() if line.strip()]
    sim = {s: np.array([r["score"] for r in rows if r["condition"] == "true" and (r["horizon"], r["candidates"]) == s])
           for s in SETTINGS}
    learned = {seed: {s: np.array([r["score"] for r in rows if r["condition"] == "learned" and r["model"] == seed
                                   and (r["horizon"], r["candidates"]) == s]) for s in SETTINGS} for seed in SEEDS}
    screen = {seed: np.array([r["score"] for r in rows if r["condition"] == "screen" and r["model"] == seed])
              for seed in SEEDS}
    for s in SETTINGS:
        assert len(sim[s]) == 10 and all(len(learned[seed][s]) == 10 for seed in SEEDS), (task, s)
    seconds = {c: sum(r["seconds"] for r in rows if r["condition"] == c) for c in ("true", "learned", "screen")}
    return sim, learned, screen, seconds


def analyse(task: str, sim: dict, learned: dict, screen: dict, seconds: dict, rng) -> dict:
    sim_mean = np.array([sim[s].mean() for s in SETTINGS])
    seed_means = np.array([[learned[seed][s].mean() for s in SETTINGS] for seed in SEEDS])  # seeds x settings
    learned_mean = seed_means.mean(0)
    i_paper = SETTINGS.index(PAPER)
    i_sim_best, i_learned_best = int(sim_mean.argmax()), int(learned_mean.argmax())
    sim_rank, learned_rank = ranks(sim_mean), ranks(learned_mean)

    # Rank agreement over the 12 settings; the interval resamples the 10 episodes of every cell (within seed).
    draws_sim = np.stack([rng.choice(sim[s], (BOOTSTRAPS, 10)).mean(1) for s in SETTINGS], 1)
    draws_learned = np.stack([np.stack([rng.choice(learned[seed][s], (BOOTSTRAPS, 10)).mean(1) for s in SETTINGS], 1)
                              for seed in SEEDS]).mean(0)
    rho = float(spearman(sim_mean, learned_mean))
    rho_low, rho_high = np.percentile(spearman(draws_sim, draws_learned), [2.5, 97.5])
    rho_per_seed = [float(spearman(sim_mean, seed_means[k])) for k in range(len(SEEDS))]

    # Using the simulator's pick with the learned model, against the learned model's own best and the paper's.
    pick = seed_means[:, i_sim_best]
    loss_vs_best = 1 - learned_mean[i_sim_best] / learned_mean[i_learned_best]
    diff_vs_paper = pick - seed_means[:, i_paper]

    def by(axis_index, values, table):
        return {str(v): float(np.mean([table[k] for k, s in enumerate(SETTINGS) if s[axis_index] == v])) for v in values}

    horizon_sd = {str(h): [float(np.std(np.concatenate([learned[seed][(h, j)] for seed in SEEDS]))
                                 / np.sqrt(30)) for j in CANDIDATES] for h in HORIZONS}
    # Episodes that fail outright, by horizon: below 300, about half of a typical cheetah return at the paper's
    # setting. Learned: out of 3 models x 3 candidate counts x 10 episodes = 90 per horizon; simulator: 30.
    low_learned = {str(h): {seed: int(sum((learned[seed][(h, j)] < 300).sum() for j in CANDIDATES)) for seed in SEEDS}
                   for h in HORIZONS}
    low_sim = {str(h): int(sum((sim[(h, j)] < 300).sum() for j in CANDIDATES)) for h in HORIZONS}
    return dict(
        episodes_below_300_learned=low_learned, episodes_below_300_sim=low_sim,
        screen_min=float(min(screen[seed].min() for seed in SEEDS)),
        settings=[list(s) for s in SETTINGS],
        sim_mean=sim_mean.round(1).tolist(),
        sim_se=[float(sim[s].std(ddof=1) / np.sqrt(10)) for s in SETTINGS],
        learned_mean=learned_mean.round(1).tolist(),
        learned_seed_sd=seed_means.std(0, ddof=1).round(1).tolist(),
        learned_seed_means=seed_means.round(1).tolist(),
        sim_rank=sim_rank.tolist(), learned_rank=learned_rank.tolist(),
        sim_best=list(SETTINGS[i_sim_best]), learned_best=list(SETTINGS[i_learned_best]),
        sim_best_in_sim=float(sim_mean[i_sim_best]), sim_best_learned=float(learned_mean[i_sim_best]),
        sim_best_learned_rank=float(learned_rank[i_sim_best]),
        learned_best_learned=float(learned_mean[i_learned_best]),
        learned_best_sim_rank=float(sim_rank[i_learned_best]),
        loss_vs_learned_best=float(loss_vs_best),
        pick_minus_paper_per_seed=diff_vs_paper.round(1).tolist(),
        paper_sim=float(sim_mean[i_paper]), paper_learned=float(learned_mean[i_paper]),
        paper_sim_rank=float(sim_rank[i_paper]), paper_learned_rank=float(learned_rank[i_paper]),
        seeds_preferring_learned_best=int(sum(seed_means[k].argmax() == i_learned_best for k in range(len(SEEDS)))),
        seed_best=[list(SETTINGS[int(seed_means[k].argmax())]) for k in range(len(SEEDS))],
        rank_agreement=rho, rank_agreement_ci=[float(rho_low), float(rho_high)], rank_agreement_per_seed=rho_per_seed,
        sim_by_horizon=by(0, HORIZONS, sim_mean), learned_by_horizon=by(0, HORIZONS, learned_mean),
        sim_by_candidates=by(1, CANDIDATES, sim_mean), learned_by_candidates=by(1, CANDIDATES, learned_mean),
        learned_episode_se_by_horizon=horizon_sd,
        screen_means=[float(screen[seed].mean()) for seed in SEEDS],
        screen_failures=[int((screen[seed] < 0.5 * np.median(screen[seed])).sum()) for seed in SEEDS],
        paper_table1=PAPER_TABLE1[task],
        hours={"simulator": seconds["true"] / 3600, "learned": seconds["learned"] / 3600,
               "screen": seconds["screen"] / 3600},
    )


def training_hours(root: Path) -> dict:
    """Wall-clock hours per training stage, from START/DONE/STOPPED events in study.log (pauses excluded)."""
    hours, started = {}, {}
    pattern = re.compile(r"^\[(.{19})\] (START|DONE|STOPPED|FAILED) ?(.*?)(?:, attempt \d+|, exit code -?\d+)?$")
    current = None
    for line in (root / "study.log").read_text(encoding="utf-8").splitlines():
        match = pattern.match(line)
        if not match:
            continue
        time, event, name = datetime.strptime(match[1], "%Y-%m-%d %H:%M:%S"), match[2], match[3]
        if event == "START":
            current, started[name] = name, time
        elif current is not None and current in started:
            hours[current] = hours.get(current, 0.0) + (time - started.pop(current)).total_seconds() / 3600
            current = None if event != "FAILED" else current
    return {name: round(h, 2) for name, h in hours.items() if " train " in name}


def table(results: dict) -> str:
    def cells(task, k):
        r = results[task]
        bold = lambda value, best: f"\\textbf{{{value}}}" if best else value
        sim = bold(f"{r['sim_mean'][k]:.0f}", r["sim_rank"][k] == 1)
        lrn = bold(f"{r['learned_mean'][k]:.0f}", r["learned_rank"][k] == 1)
        return (f"{sim} & {r['sim_rank'][k]:.0f} & {lrn} $\\pm$ {r['learned_seed_sd'][k]:.0f} & "
                f"{r['learned_rank'][k]:.0f}")

    lines = []
    for k, (h, j) in enumerate(SETTINGS):
        mark = "$^\\ast$" if (h, j) == PAPER else ""
        lines.append(f"{h} & {j}{mark} & " + " & ".join(cells(task, k) for task in TASKS) + r" \\")
        if j == CANDIDATES[-1] and h != HORIZONS[-1]:
            lines.append(r"\addlinespace[2pt]")
    agree = " & ".join(
        f"\\multicolumn{{4}}{{c}}{{{results[t]['rank_agreement']:.2f} "
        f"[{results[t]['rank_agreement_ci'][0]:.2f}, {results[t]['rank_agreement_ci'][1]:.2f}]}}" for t in TASKS)
    return ("% Generated by report/scripts/planner.py; do not edit by hand.\n"
            r"\begin{tabular}{rr@{\hspace{10pt}}crcr@{\hspace{10pt}}crcr}" "\n" r"\toprule" "\n"
            r" & & \multicolumn{4}{c}{Cartpole swingup} & \multicolumn{4}{c}{Cheetah run} \\" "\n"
            r"\cmidrule(lr){3-6} \cmidrule(lr){7-10}" "\n"
            r"$H$ & $J$ & Simulator & Rank & Learned model & Rank & Simulator & Rank & Learned model & Rank \\"
            "\n" r"\midrule" "\n" + "\n".join(lines) + "\n" r"\midrule" "\n"
            r"\multicolumn{2}{l}{Rank agreement} & " + agree + r" \\" "\n" r"\bottomrule" "\n" r"\end{tabular}")


def summary_table(results: dict) -> str:
    """The claim's tests, one row each, per task."""
    def setting(hj):
        return f"$H={hj[0]}$, $J={hj[1]}$"

    rows = [
        ("Best setting in the true simulator", lambda r: f"{setting(r['sim_best'])}: {r['sim_best_in_sim']:.0f}"),
        ("\\quad same setting with the learned model",
         lambda r: f"{r['sim_best_learned']:.0f}, rank {r['sim_best_learned_rank']:.0f} of 12"),
        ("Best setting with the learned model",
         lambda r: f"{setting(r['learned_best'])}: {r['learned_best_learned']:.0f}"),
        ("\\quad same setting in the true simulator", lambda r: f"rank {r['learned_best_sim_rank']:.0f} of 12"),
        ("Return lost by using the simulator's best", lambda r: f"{100 * r['loss_vs_learned_best']:.0f}\\%"),
        ("Rank agreement, 12 settings [95\\% interval]",
         lambda r: f"{r['rank_agreement']:.2f} [{r['rank_agreement_ci'][0]:.2f}, {r['rank_agreement_ci'][1]:.2f}]"),
        ("\\quad per learned model (seeds 0, 1, 2)",
         lambda r: ", ".join(f"{v:.2f}" for v in r["rank_agreement_per_seed"])),
        ("Paper's setting: rank in simulator / learned", lambda r: f"{r['paper_sim_rank']:.0f} / {r['paper_learned_rank']:.0f}"),
        ("Paper's setting in the simulator (Table 1 of the paper)",
         lambda r: f"{r['paper_sim']:.0f} ({r['paper_table1']['simulator']})"),
    ]
    body = "\n".join(f"{label} & " + " & ".join(cell(results[t]) for t in TASKS) + r" \\" for label, cell in rows)
    return ("% Generated by report/scripts/planner.py; do not edit by hand.\n"
            r"\begin{tabular}{lcc}" "\n" r"\toprule" "\n"
            r" & Cartpole swingup & Cheetah run \\" "\n" r"\midrule" "\n" + body + "\n"
            r"\bottomrule" "\n" r"\end{tabular}")


def figure(results: dict, raw: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.3))
    for ax, (task, title) in zip(axes, TASKS.items()):
        r = results[task]
        for condition, color in (("sim", SIM_COLOR), ("learned", LEARNED_COLOR)):
            for j in CANDIDATES:
                ys = [r[f"{condition}_mean"][SETTINGS.index((h, j))] for h in HORIZONS]
                ax.plot(HORIZONS, ys, STYLE[j], color=color, linewidth=1.6 if j == 1000 else 1.1,
                        alpha=1 if j == 1000 else 0.75, marker="o" if j == 1000 else None, markersize=4,
                        markeredgecolor="white", markeredgewidth=0.8, zorder=3)
        seeds = np.array([[raw[task][seed][(h, 1000)].mean() for h in HORIZONS] for seed in SEEDS])
        ax.fill_between(HORIZONS, seeds.min(0), seeds.max(0), color=LEARNED_COLOR, alpha=0.14, linewidth=0)
        for condition, color in (("sim", SIM_COLOR), ("learned", LEARNED_COLOR)):
            h, j = r[f"{condition}_best"]
            y = r[f"{condition}_mean"][SETTINGS.index((h, j))]
            ax.plot([h], [y], marker="*", markersize=10, color=color, markeredgecolor="white",
                    markeredgewidth=0.8, zorder=5)
        ax.set(title=title, xlabel="Planning horizon $H$", xticks=HORIZONS, ylim=(250, 950))
        ax.axvline(PAPER[0], color=INK2, linestyle=(0, (1, 2)), linewidth=0.8, zorder=1)
        ax.text(PAPER[0], 945, " paper's $H$", color=INK2, fontsize=6.5, va="top", ha="left")
    axes[0].set_ylabel("Return (10 episodes per setting)")
    handles = [Line2D([], [], color=SIM_COLOR, label="True simulator"),
               Line2D([], [], color=LEARNED_COLOR, label="Learned model (mean of 3)"),
               Line2D([], [], color=INK2, linestyle="-", label="$J=1000$"),
               Line2D([], [], color=INK2, linestyle="--", linewidth=1.1, label="$J=300$"),
               Line2D([], [], color=INK2, linestyle=":", linewidth=1.1, label="$J=100$"),
               Line2D([], [], marker="*", linestyle="", color=INK2, markersize=9, label="Best setting")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.3, handlelength=2.2)
    fig.tight_layout(w_pad=2)
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "planner.pdf")
    plt.close(fig)
    print("wrote", FIGURES / "planner.pdf")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=REPORT.parent / "runs" / "study", help="runs/study folder")
    root = parser.parse_args().root
    rng = np.random.default_rng(0)
    results, raw, hours = {}, {}, {}
    for task in TASKS:
        sim, learned, screen, seconds = load(root, task)
        raw[task] = learned
        results[task] = analyse(task, sim, learned, screen, seconds, rng)
    results["training_hours"] = training_hours(root)
    DATA.mkdir(exist_ok=True)
    (DATA / "planner_numbers.json").write_text(json.dumps(results, indent=1))
    TABLES.mkdir(exist_ok=True)
    (TABLES / "planner.tex").write_text(table(results) + "\n")
    (TABLES / "planner_summary.tex").write_text(summary_table(results) + "\n")
    print("wrote", DATA / "planner_numbers.json", TABLES / "planner.tex", "and", TABLES / "planner_summary.tex")
    figure(results, raw)


if __name__ == "__main__":
    main()
