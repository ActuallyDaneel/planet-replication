"""Tidy CSVs, statistics and LaTeX tables for the model-design ablation (the report's Claim 1).

    python report/scripts/analyze.py [--root ablation_results/runs/ablation]

Writes report/data/*.csv, report/data/numbers.json and report/tables/*.tex. Reads only the small files
(runs.csv, evaluations.csv, metrics_all.csv, the JSON results and episodes_compact.npz), never checkpoints
or stored episodes.
"""
import json

import numpy as np
import pandas as pd
from scipy import stats

from common import (DATA, MODEL_TEX, PAPER_FIG4, PAPER_SETTING, SETTING_TEX, SETTINGS, TABLES, TASKS, TUNED,
                    final_runs, load_json, parse_root, random_returns, run_dir)

EPISODES = (100, 250, 500)
MODELS = ("rssm", "ssm", "det_mean")


def scores_at(root, task, variant, setting, seed, episode) -> list[float]:
    """The 10 test-episode returns of one run's evaluation at this episode."""
    folder = run_dir(root, task, "final", variant, setting, seed)
    if episode == 500:
        return load_json(folder / "final_eval.json")["scores"]
    return load_json(folder / "milestones.json")[str(episode)]["scores"]


def summary(root, finals) -> pd.DataFrame:
    rows = []
    for (task, condition, variant), group in finals.groupby(["task", "condition", "variant"]):
        setting = group.setting.iloc[0]
        for episode in EPISODES:
            per_seed = [scores_at(root, task, variant, setting, seed, episode) for seed in sorted(group.seed)]
            seed_means = np.array([np.mean(s) for s in per_seed])
            pooled = np.concatenate(per_seed)
            rows.append(dict(task=task, condition=condition, variant=variant, setting=setting, episode=episode,
                             mean=seed_means.mean(), sd=seed_means.std(ddof=1), min=seed_means.min(),
                             max=seed_means.max(), median_pooled=np.median(pooled),
                             p5=np.percentile(pooled, 5), p95=np.percentile(pooled, 95),
                             seeds=" ".join(f"{v:.0f}" for v in seed_means)))
    return pd.DataFrame(rows)


def welch(a, b) -> tuple[float, float, float, float]:
    """Mean of a minus mean of b, its 95% Welch interval and two-sided p."""
    test = stats.ttest_ind(a, b, equal_var=False)
    interval = test.confidence_interval(0.95)
    return float(np.mean(a) - np.mean(b)), float(interval.low), float(interval.high), float(test.pvalue)


def gaps(finals) -> pd.DataFrame:
    rows = []
    for (task, condition), group in finals.groupby(["task", "condition"]):
        rssm = group[group.variant == "rssm"].final_mean.to_numpy()
        for variant in ("ssm", "det_mean"):
            other = group[group.variant == variant].final_mean.to_numpy()
            gap, low, high, p = welch(rssm, other)
            rows.append(dict(task=task, condition=condition, variant=variant, gap=gap, ci_low=low, ci_high=high,
                             p=p, all_seeds_below=bool(other.max() < rssm.min())))
    return pd.DataFrame(rows)


def random_baseline(root, finals) -> pd.DataFrame:
    rows = []
    for task in TASKS:
        random = random_returns(root, task)
        row = dict(task=task, random_mean=random.mean(), random_sd=random.std(ddof=1), random_n=len(random))
        for condition in ("paper", "tuned"):
            det = finals[(finals.task == task) & (finals.condition == condition) & (finals.variant == "det_mean")]
            diff, low, high, p = welch(det.final_mean.to_numpy(), random)
            row.update({f"det_{condition}_minus_random": diff, f"det_{condition}_ci_low": low,
                        f"det_{condition}_ci_high": high, f"det_{condition}_p": p})
        rows.append(row)
    return pd.DataFrame(rows)


def early_late(root) -> pd.DataFrame:
    """Mean periodic test return over episodes 10-50 and 460-500, per final run."""
    curves = pd.read_csv(root / "curves.csv")
    curves = curves[curves.stage == "final"]
    rows = []
    for key, run in curves.groupby(["task", "variant", "setting", "seed"]):
        rows.append(dict(zip(["task", "variant", "setting", "seed"], key),
                         early=run[run.episode <= 50].eval_return.mean(),
                         late=run[run.episode > 450].eval_return.mean()))
    return pd.DataFrame(rows)


def tuning(root) -> pd.DataFrame:
    """Tuning score as the runner chose with it: mean of the final 10-episode evaluation and the periodic
    evaluations from the last 50 episodes (planet/ablation/grid.py, tune_score)."""
    curves = pd.read_csv(root / "curves.csv")
    rows = []
    for folder in sorted((root / "cartpole_swingup" / "tune").glob("*/*")):
        variant, setting = folder.parent.name, folder.name
        if not (folder / "final_eval.json").exists():
            rows.append(dict(variant=variant, setting=setting, score=np.nan))
            continue
        final = load_json(folder / "final_eval.json")["scores"]
        run = curves[(curves.stage == "tune") & (curves.variant == variant) & (curves.setting == setting)]
        periodic = run[run.episode > 200].eval_return.tolist()
        rows.append(dict(variant=variant, setting=setting, score=float(np.mean(final + periodic)),
                         final_mean=float(np.mean(final))))
    return pd.DataFrame(rows)


def prediction(root, finals) -> pd.DataFrame:
    """Imagination test on 5 fresh episodes after training (reward_error.json), per final run."""
    rows = []
    for _, run in finals.drop_duplicates(["task", "variant", "setting", "seed"]).iterrows():
        result = load_json(run_dir(root, run.task, "final", run.variant, run.setting, run.seed) / "reward_error.json")
        row = dict(task=run.task, variant=run.variant, setting=run.setting, seed=run.seed,
                   filtered=result["filtered_mae"], return_mae=result["return_mae"],
                   return_bias=result["return_bias"], spread=result["sample_spread"])
        row.update({f"step{k + 1}": value for k, value in enumerate(result["mae_by_step"])})
        rows.append(row)
    return pd.DataFrame(rows)


def diagnostics(root) -> pd.DataFrame:
    """Cartpole, seed 100, paper setting, 250 episodes: det_mean (its tuning run), the two diagnostic runs
    and RSSM for reference."""
    metrics = pd.read_csv(root / "metrics_all.csv")
    tune = tuning(root).set_index(["variant", "setting"]).score
    runs = {"rssm": ("tune", "rssm"), "det_mean": ("tune", "det_mean"),
            "det_mean_nofree": ("diag", "det_mean_nofree"), "det_mse": ("diag", "det_mse")}
    rows = []
    for name, (stage, variant) in runs.items():
        folder = run_dir(root, "cartpole_swingup", stage, variant, PAPER_SETTING, 100)
        final = load_json(folder / "final_eval.json")
        if stage == "tune":
            score = tune[(variant, PAPER_SETTING)]
        else:  # Same score as tuning, for comparability.
            curves = pd.read_csv(root / "curves.csv")
            run = curves[(curves.stage == "diag") & (curves.variant == variant)]
            score = float(np.mean(final["scores"] + run[run.episode > 200].eval_return.tolist()))
        last = metrics[(metrics.stage == stage) & (metrics.variant == variant) & (metrics.setting == PAPER_SETTING)
                       & (metrics.episode > 225)]
        prediction_ = final["prediction"]
        rows.append(dict(variant=name, score=score, filtered=prediction_["filtered_mae"],
                         step1=prediction_["mae_by_step"][0], step12=prediction_["mae_by_step"][11],
                         kl=last.kl.mean(), prior_std=last.prior_std.mean()))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- tables

def f0(x):
    return f"{x:.0f}"


def table_comparison(summ) -> str:
    """Paper Fig. 4 against ours at the paper's settings: median over seeds x 10 trajectories, as in Fig. 4."""
    lines = []
    for task, task_name in TASKS.items():
        lines.append(rf"\multicolumn{{8}}{{l}}{{\emph{{{task_name}}}}} \\")
        for variant in MODELS:
            paper_key = "det" if variant == "det_mean" else variant
            cells = []
            for episode in EPISODES:
                row = summ[(summ.task == task) & (summ.condition == "paper") & (summ.variant == variant)
                           & (summ.episode == episode)].iloc[0]
                cells += [rf"$\approx${PAPER_FIG4[task][paper_key][episode]}", f0(row.median_pooled)]
            row500 = summ[(summ.task == task) & (summ.condition == "paper") & (summ.variant == variant)
                          & (summ.episode == 500)].iloc[0]
            label = MODEL_TEX[variant] if variant != "det_mean" else "Deterministic$^\\dagger$"
            lines.append(rf"\quad {label} & " + " & ".join(cells) + rf" & {f0(row500['mean'])} $\pm$ {f0(row500.sd)} \\")
    body = "\n".join(lines)
    return (r"""\begin{tabular}{lccccccc}
\toprule
 & \multicolumn{2}{c}{Episode 100} & \multicolumn{2}{c}{Episode 250} & \multicolumn{2}{c}{Episode 500} & Episode 500 \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Model & Paper & Ours & Paper & Ours & Paper & Ours & Ours, mean $\pm$ s.d. \\
\midrule
""" + body + "\n" + r"\bottomrule" + "\n" + r"\end{tabular}")


def table_tuning(tune) -> str:
    order = ["rssm", "ssm", "det_mean", "det_paper"]
    lines = []
    for variant in order:
        scores = tune[tune.variant == variant].set_index("setting").score
        best = scores.idxmax()
        cells = []
        for setting in SETTINGS:
            value = scores.get(setting, np.nan)
            text = "not run" if np.isnan(value) else f0(value)
            cells.append(rf"\textbf{{{text}}}" if setting == best and variant != "det_paper" else text)
        chosen = "dropped" if variant == "det_paper" else SETTING_TEX[TUNED[variant]]
        lines.append(f"{MODEL_TEX[variant]} & " + " & ".join(cells) + f" & {chosen} \\\\")
    head = " & ".join(SETTING_TEX[s] for s in SETTINGS)
    return ("\\begin{tabular}{lccccl}\n\\toprule\nModel & " + head + " & Chosen \\\\\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}")


def table_conditions(summ, gap, rand) -> str:
    lines = []
    for task, task_name in TASKS.items():
        random = rand[rand.task == task].iloc[0]
        lines.append(rf"\multicolumn{{5}}{{l}}{{\emph{{{task_name}}} (random policy: {f0(random.random_mean)} $\pm$ {f0(random.random_sd)})}} \\")
        for variant in MODELS:
            cells = []
            for condition in ("paper", "tuned"):
                row = summ[(summ.task == task) & (summ.condition == condition) & (summ.variant == variant)
                           & (summ.episode == 500)].iloc[0]
                cells.append(f"{f0(row['mean'])} $\\pm$ {f0(row.sd)}")
                if variant == "rssm":
                    cells.append("--")
                else:
                    g = gap[(gap.task == task) & (gap.condition == condition) & (gap.variant == variant)].iloc[0]
                    cells.append(f"{f0(g.gap)} [{f0(g.ci_low)}, {f0(g.ci_high)}]")
            lines.append(rf"\quad {MODEL_TEX[variant]} & " + " & ".join(cells) + r" \\")
    return (r"""\begin{tabular}{lcccc}
\toprule
 & \multicolumn{2}{c}{Paper settings} & \multicolumn{2}{c}{Tuned settings} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Model & Return & Gap to RSSM [95\% CI] & Return & Gap to RSSM [95\% CI] \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}")


def table_diagnostics(diag) -> str:
    lines = []
    for _, row in diag.iterrows():
        lines.append(f"{MODEL_TEX[row.variant]} & {f0(row.score)} & {row.filtered:.3f} & {row.step1:.3f} & "
                     f"{row.step12:.2f} & {row.kl:.2f} & {row.prior_std:.2f} \\\\")
    return (r"""\begin{tabular}{lcccccc}
\toprule
 & & \multicolumn{3}{c}{Reward error (absolute)} & & \\
\cmidrule(lr){3-5}
Model & Score & Filtered & 1 step & 12 steps & KL (nats) & Prior s.d. \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}")


def table_per_seed(finals, early) -> str:
    lines = []
    for task, task_name in TASKS.items():
        lines.append(rf"\multicolumn{{6}}{{l}}{{\emph{{{task_name}}}}} \\")
        for variant, setting in [("rssm", "relu_1e-3"), ("ssm", "relu_1e-3"), ("det_mean", "relu_1e-3"),
                                 ("det_mean", "elu_3e-4")]:
            runs = finals[(finals.task == task) & (finals.variant == variant) & (finals.setting == setting)] \
                .drop_duplicates("seed").sort_values("seed")
            cells = [f"{f0(r.final_mean)} $\\pm$ {f0(r.final_std)}" for _, r in runs.iterrows()]
            el = early[(early.task == task) & (early.variant == variant) & (early.setting == setting)]
            lines.append(rf"\quad {MODEL_TEX[variant]}, {SETTING_TEX[setting]} & " + " & ".join(cells)
                         + f" & {f0(el.early.mean())} & {f0(el.late.mean())} \\\\")
    return (r"""\begin{tabular}{lccccc}
\toprule
Model and setting & Seed 0 & Seed 1 & Seed 2 & Ep.\ 10--50 & Ep.\ 460--500 \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}")


def table_prediction(pred) -> str:
    lines = []
    for task, task_name in TASKS.items():
        lines.append(rf"\multicolumn{{9}}{{l}}{{\emph{{{task_name}}}}} \\")
        for variant, setting in [("rssm", "relu_1e-3"), ("ssm", "relu_1e-3"), ("det_mean", "relu_1e-3"),
                                 ("det_mean", "elu_3e-4")]:
            p = pred[(pred.task == task) & (pred.variant == variant) & (pred.setting == setting)].mean(numeric_only=True)
            lines.append(rf"\quad {MODEL_TEX[variant]}, {SETTING_TEX[setting]} & {p.filtered:.3f} & {p.step1:.3f} & "
                         f"{p.step4:.3f} & {p.step8:.3f} & {p.step12:.3f} & {p.return_mae:.2f} & "
                         f"{p.return_bias:+.2f} & {p.spread:.2f} \\\\")
    return (r"""\begin{tabular}{lcccccccc}
\toprule
 & \multicolumn{5}{c}{Reward error (absolute), imagined steps ahead} & \multicolumn{3}{c}{12-step return} \\
\cmidrule(lr){2-6}\cmidrule(lr){7-9}
Model and setting & Filtered & 1 & 4 & 8 & 12 & Error & Bias & Spread \\
\midrule
""" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}")


def main():
    root = parse_root()
    DATA.mkdir(exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    finals = final_runs(root)
    summ = summary(root, finals)
    gap = gaps(finals)
    rand = random_baseline(root, finals)
    early = early_late(root)
    tune = tuning(root)
    pred = prediction(root, finals)
    diag = diagnostics(root)
    runs = pd.read_csv(root / "runs.csv")

    for name, frame in dict(final_runs=finals, summary=summ, gaps=gap, random_baseline=rand, early_late=early,
                            tuning=tune, prediction=pred, diagnostics=diag).items():
        frame.to_csv(DATA / f"{name}.csv", index=False)

    numbers = dict(
        gpu_hours_total=float(runs.hours.sum()),
        gpu_hours_by_stage=runs.groupby("stage").hours.sum().round(1).to_dict(),
        hours_per_run=runs[runs.stage == "final"].groupby("task").hours.mean().round(1).to_dict(),
        gpu=sorted(runs.gpu.unique().tolist()),
        peak_vram_gib=float(runs.peak_vram_gib.max()),
        runs=int(len(runs)),
        diverged=int(runs.diverged_at.notna().sum()),
    )
    (DATA / "numbers.json").write_text(json.dumps(numbers, indent=2))

    tables = dict(comparison=table_comparison(summ), tuning=table_tuning(tune),
                  conditions=table_conditions(summ, gap, rand), diagnostics=table_diagnostics(diag),
                  per_seed=table_per_seed(finals, early), prediction=table_prediction(pred))
    for name, tex in tables.items():
        (TABLES / f"{name}.tex").write_text("% Generated by report/scripts/analyze.py; do not edit by hand.\n" + tex + "\n")

    pd.set_option("display.width", 200)
    print(summ[summ.episode == 500][["task", "condition", "variant", "mean", "sd", "median_pooled", "seeds"]].round(1))
    print(gap.round(3))
    print(rand.round(3).T)
    print(tune.round(1))
    print(diag.round(3))
    print(json.dumps(numbers, indent=2))


if __name__ == "__main__":
    main()
