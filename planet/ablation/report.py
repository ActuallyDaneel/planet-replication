"""Tables from whatever runs have finished so far. Safe to run at any time.

    uv run python -m planet.ablation.report

Writes, under the root:
    report.md         the tables
    runs.csv          one row per run: state, final score, sample efficiency, cost, imagination test
    evaluations.csv   one row per 10-episode evaluation (every 50 episodes), with its imagination test
    curves.csv        every periodic test (3 episodes every 10), for learning curves like Figure 4
    metrics_all.csv   every episode of every run: returns, losses, randomness used, timings
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from .grid import (DIAGNOSTICS, DROPPED, FULL, PAPER, SEEDS, SETTINGS, SMOKE, TASKS, TUNE_TASK, VARIANTS, Scale,
                   diag_dir, eval_returns, final_dir, run_state, selection, tune_dir, tune_score)

LABELS = {
    "rssm": "RSSM (PlaNet)",
    "ssm": "SSM, purely stochastic",
    "det_paper": "Deterministic, no sampling, no KL",
    "det_mean": "Deterministic, no sampling, KL kept",
    "det_mean_nofree": "Deterministic, KL kept, no free nats",
    "det_mse": "Deterministic, squared error on the means, no free nats",
}


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def evaluation_at(logdir: Path, episode: int, last: int) -> dict | None:
    """The 10-episode evaluation at an episode: a milestone, or the final one."""
    if episode == last:
        return read_json(logdir / "final_eval.json")
    return (read_json(logdir / "milestones.json") or {}).get(str(episode))


def seed_scores(root: Path, task: str, variant: str, setting: str, episode: int, scale: Scale) -> list[float | None]:
    """Each seed's 10-episode mean at an episode; None when missing; nan when diverged earlier."""
    values = []
    for seed in SEEDS:
        logdir = final_dir(root, task, variant, setting, seed)
        result = evaluation_at(logdir, episode, scale.final_episodes)
        if result is not None:
            values.append(result["mean"])
        elif run_state(logdir) == "diverged":
            diverged = read_json(logdir / "diverged.json")
            values.append(math.nan if diverged["episode"] < episode else None)
        else:
            values.append(None)
    return values


def describe(values: list[float | None]) -> str:
    finished = [value for value in values if value is not None]
    if not finished:
        return "pending"
    usable = [value for value in finished if not math.isnan(value)]
    text = f"{np.mean(usable):.0f} ± {np.std(usable):.0f}" if usable else "diverged"
    notes = []
    if len(usable) < len(finished):
        notes.append(f"{len(finished) - len(usable)} diverged")
    if len(finished) < len(values):
        notes.append(f"{len(finished)}/{len(values)} seeds")
    return text + (f" ({', '.join(notes)})" if notes else "")


def mean_or_none(values: list[float | None]) -> float | None:
    usable = [value for value in values if value is not None and not math.isnan(value)]
    return float(np.mean(usable)) if usable else None


def tuning_section(root: Path, scale: Scale) -> list[str]:
    lines = [f"## Tuning on {TUNE_TASK}, seed 100, {scale.tune_episodes} episodes", "",
             f"Score: the mean of the final 10-episode evaluation and the periodic evaluations from the last "
             f"{scale.tune_window} episodes. The paper's setting is {PAPER} and wins ties.", "",
             "| Model | " + " | ".join(SETTINGS) + " | Chosen |", "|---|" + "---|" * (len(SETTINGS) + 1)]
    for variant in [*VARIANTS, *DROPPED]:
        chosen, scores = selection(root, variant, scale)
        if variant in DROPPED:
            chosen = None
        cells = []
        for setting, score in scores.items():
            state = run_state(tune_dir(root, variant, setting))
            if score is None:
                cells.append(state)
            elif score == -math.inf:
                cells.append("diverged")
            else:
                cells.append(f"**{score:.0f}**" if setting == chosen else f"{score:.0f}")
        status = "dropped" if variant in DROPPED else chosen or "waiting"
        lines.append(f"| {LABELS[variant]} | " + " | ".join(cells) + f" | {status} |")
    if DROPPED:
        lines += ["", "Dropped models get no final runs: with no KL loss nothing trains the prior that the "
                      "planner imagines with, so the model cannot plan by construction (findings.md)."]
    return lines + [""]


def diagnostics_section(root: Path, scale: Scale) -> list[str]:
    """Why does the deterministic model fail? One run each, scored like the tuning runs."""
    lines = [f"## Diagnostics on {TUNE_TASK}, seed 100, {PAPER}, {scale.tune_episodes} episodes", "",
             "Same score as the tuning table. Reward error from the final evaluation's imagination test: the "
             "filtered column uses the real frames, a floor; step k is k imagined steps ahead. The KL and the "
             "prior's std are means over the last 25 episodes.", "",
             "| Model | Score | Filtered | Step 1 | Step 12 | KL | Prior std |", "|---|---|---|---|---|---|---|"]
    rows = [("det_mean (tuning run)", tune_dir(root, "det_mean", PAPER))]
    rows += [(LABELS[name], diag_dir(root, name)) for name in DIAGNOSTICS]
    for label, logdir in rows:
        score = tune_score(logdir, scale)
        if score is None:
            lines.append(f"| {label} | {run_state(logdir)} | | | | | |")
            continue
        prediction = (read_json(logdir / "final_eval.json") or {}).get("prediction")
        cells = ["–"] * 3
        if prediction:
            steps = prediction["mae_by_step"]
            cells = [f"{prediction['filtered_mae']:.3f}", f"{steps[0]:.3f}", f"{steps[-1]:.3f}"]
        with (logdir / "metrics.csv").open(newline="") as file:
            last = list(csv.DictReader(file))[-25:]
        kl = np.mean([float(row["kl"]) for row in last]) if last and "kl" in last[0] else math.nan
        std = np.mean([float(row["prior_std"]) for row in last]) if last and "prior_std" in last[0] else math.nan
        text = "diverged" if score == -math.inf else f"{score:.0f}"
        lines.append(f"| {label} | {text} | " + " | ".join(cells) + f" | {kl:.2f} | {std:.2f} |")
    return lines + [""]


def results_section(root: Path, task: str, scale: Scale) -> list[str]:
    episodes = list(scale.report_episodes)
    lines = [f"## {task}", "", "Mean ± standard deviation over seeds of each seed's 10-episode evaluation.", ""]
    finals = {}
    for condition in ("paper", "tuned"):
        lines += [f"### Condition: {'paper settings' if condition == 'paper' else 'tuned settings'}", "",
                  "| Model | Setting | " + " | ".join(f"Episode {episode}" for episode in episodes)
                  + f" | RSSM minus this, episode {scale.final_episodes} |",
                  "|---|---|" + "---|" * (len(episodes) + 1)]
        rows = {}
        for variant in VARIANTS:
            setting = PAPER if condition == "paper" else selection(root, variant, scale)[0]
            if setting is None:
                lines.append(f"| {LABELS[variant]} | tuning | " + " | ".join("pending" for _ in episodes) + " | |")
                continue
            values = {episode: seed_scores(root, task, variant, setting, episode, scale) for episode in episodes}
            rows[variant] = (setting, values)
        reference = mean_or_none(rows["rssm"][1][scale.final_episodes]) if "rssm" in rows else None
        for variant, (setting, values) in rows.items():
            final = mean_or_none(values[scale.final_episodes])
            finals[(condition, variant)] = final
            gap = f"{reference - final:+.0f}" if reference is not None and final is not None and variant != "rssm" else ""
            lines.append(f"| {LABELS[variant]} | {setting} | " + " | ".join(describe(values[e]) for e in episodes)
                         + f" | {gap} |")
        lines.append("")
    for condition in ("paper", "tuned"):
        ranked = sorted((score, variant) for (cond, variant), score in finals.items()
                        if cond == condition and score is not None)
        if ranked:
            order = " > ".join(f"{LABELS[variant]} ({score:.0f})" for score, variant in reversed(ranked))
            lines.append(f"- Ranking with {condition} settings: {order}")
    lines.append("")
    lines += imagination_section(root, task, scale)
    lines += reward_error_section(root, task, scale)
    return lines


def imagination_section(root: Path, task: str, scale: Scale) -> list[str]:
    """How the imagination improves during training, from the tests run at each evaluation."""
    episodes = list(scale.report_episodes)
    lines = ["### Imagination during training", "",
             "Mean over seeds, measured on each evaluation's 10 episodes. Each cell: the error of the predicted "
             "12-step return, then in brackets the spread of that prediction across samples, which is how much "
             "randomness the model uses (0 for the deterministic models).", "",
             "| Model | Setting | " + " | ".join(f"Episode {episode}" for episode in episodes) + " |",
             "|---|---|" + "---|" * len(episodes)]
    found = False
    for variant in VARIANTS:
        for setting in sorted({PAPER, selection(root, variant, scale)[0]} - {None}):
            cells = []
            for episode in episodes:
                results = [evaluation_at(final_dir(root, task, variant, setting, seed), episode, scale.final_episodes)
                           for seed in SEEDS]
                predictions = [result["prediction"] for result in results if result and "prediction" in result]
                if predictions:
                    found = True
                    cells.append(f"{np.mean([p['return_mae'] for p in predictions]):.2f} "
                                 f"({np.mean([p['sample_spread'] for p in predictions]):.2f})")
                else:
                    cells.append("–")
            lines.append(f"| {LABELS[variant]} | {setting} | " + " | ".join(cells) + " |")
    return (lines if found else lines[:1] + ["", "No results yet."]) + [""]


def reward_error_section(root: Path, task: str, scale: Scale) -> list[str]:
    lines = ["### Reward prediction error over the planning horizon", "",
             "Mean over seeds. Step k is the absolute reward error k imagined steps ahead; the filtered column "
             "is the error with the real frames, as a floor. Return bias above 0 means the model is optimistic.", "",
             "| Model | Setting | Filtered | Step 1 | Step 4 | Step 8 | Step 12 | 12-step return error | Return bias |",
             "|---|---|---|---|---|---|---|---|---|"]
    found = False
    for variant in VARIANTS:
        settings = {PAPER, selection(root, variant, scale)[0]} - {None}
        for setting in sorted(settings):
            results = [read_json(final_dir(root, task, variant, setting, seed) / "reward_error.json") for seed in SEEDS]
            results = [result for result in results if result]
            if not results:
                continue
            found = True
            steps = np.mean([result["mae_by_step"] for result in results], 0)
            picks = [steps[k - 1] if k <= len(steps) else math.nan for k in (1, 4, 8, 12)]
            lines.append(
                f"| {LABELS[variant]} | {setting} | {np.mean([r['filtered_mae'] for r in results]):.3f} | "
                + " | ".join("–" if math.isnan(value) else f"{value:.3f}" for value in picks)
                + f" | {np.mean([r['return_mae'] for r in results]):.2f} | {np.mean([r['return_bias'] for r in results]):+.2f} |"
            )
    return (lines if found else lines[:1] + ["", "No results yet."]) + [""]


RUN_KEYS = ["task", "stage", "variant", "setting", "seed"]


def all_runs(root: Path) -> list[tuple[dict, Path]]:
    """Every run folder that has started, with what identifies it."""
    found = []
    for config in sorted(root.glob("*/*/*/*/**/config.json")):
        parts = config.relative_to(root).parts
        task, stage, variant, setting = parts[:4]
        seed = parts[4].removeprefix("seed") if stage == "final" else "100"
        found.append((dict(task=task, stage=stage, variant=variant, setting=setting, seed=seed), config.parent))
    return found


def write_csv(path: Path, header: list[str], rows: list[dict]) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=header, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_curves(root: Path, path: Path) -> None:
    rows = [dict(**keys, episode=episode, eval_return=value)
            for keys, logdir in all_runs(root) for episode, value in sorted(eval_returns(logdir).items())]
    write_csv(path, RUN_KEYS + ["episode", "eval_return"], rows)


def write_metrics(root: Path, path: Path) -> None:
    """Every row of every run's metrics.csv, for training curves, losses and timings."""
    rows, header = [], list(RUN_KEYS)
    for keys, logdir in all_runs(root):
        if (logdir / "metrics.csv").exists():
            with (logdir / "metrics.csv").open(newline="") as file:
                for row in csv.DictReader(file):
                    header += [name for name in row if name not in header]
                    rows.append({**keys, **row})
    write_csv(path, header, rows)


PREDICTION_FIELDS = ["return_mae", "return_bias", "sample_spread", "filtered_mae", "filtered_image_mse"]
HORIZON_STEPS = (1, 4, 8, 12)


def prediction_columns(prediction: dict | None, prefix: str = "") -> dict:
    if not prediction:
        return {}
    row = {prefix + name: prediction.get(name) for name in PREDICTION_FIELDS}
    for k in HORIZON_STEPS:
        for name, values in (("reward_mae", prediction.get("mae_by_step", [])),
                             ("image_mse", prediction.get("image_mse_by_step", []))):
            row[f"{prefix}{name}_step{k}"] = values[k - 1] if k <= len(values) else ""
    return row


def prediction_header(prefix: str = "") -> list[str]:
    return [prefix + name for name in PREDICTION_FIELDS] + [
        f"{prefix}{name}_step{k}" for k in HORIZON_STEPS for name in ("reward_mae", "image_mse")]


def write_evaluations(root: Path, path: Path) -> None:
    """One row per 10-episode evaluation (milestones and final), with its imagination test."""
    rows = []
    for keys, logdir in all_runs(root):
        results = dict(read_json(logdir / "milestones.json") or {})
        final, config = read_json(logdir / "final_eval.json"), read_json(logdir / "config.json")
        if final is not None:
            results[str(config["total_episodes"])] = final
        for episode, result in sorted(results.items(), key=lambda item: int(item[0])):
            rows.append(dict(**keys, episode=int(episode), mean=result["mean"], std=result["std"],
                             median=float(np.median(result["scores"])), min=min(result["scores"]),
                             max=max(result["scores"]), **prediction_columns(result.get("prediction"))))
    write_csv(path, RUN_KEYS + ["episode", "mean", "std", "median", "min", "max"] + prediction_header(), rows)


def write_runs(root: Path, path: Path) -> None:
    """One row per run: its state, scores, summary statistics, cost and final imagination test."""
    rows = []
    for keys, logdir in all_runs(root):
        info, final = read_json(logdir / "run_info.json") or {}, read_json(logdir / "final_eval.json")
        diverged = read_json(logdir / "diverged.json")
        periodic = eval_returns(logdir)
        train_returns = []
        if (logdir / "metrics.csv").exists():
            with (logdir / "metrics.csv").open(newline="") as file:
                train_returns = [float(row["train_return"]) for row in csv.DictReader(file)]
        row = dict(**keys, state=run_state(logdir),
                   final_mean=final["mean"] if final else "", final_std=final["std"] if final else "",
                   diverged_at=diverged["episode"] if diverged else "",
                   # Sample efficiency: the mean of all periodic test returns, the area under the curve.
                   eval_auc=float(np.mean(list(periodic.values()))) if periodic else "",
                   best_eval=max(periodic.values()) if periodic else "",
                   train_return_last50=float(np.mean(train_returns[-50:])) if train_returns else "",
                   episodes_done=len(train_returns), hours=info.get("hours", ""),
                   peak_vram_gib=info.get("peak_vram_gib", ""), gpu=info.get("gpu", ""), commit=info.get("commit", ""),
                   **prediction_columns(read_json(logdir / "reward_error.json"), "fresh_"))
        rows.append(row)
    header = RUN_KEYS + ["state", "final_mean", "final_std", "diverged_at", "eval_auc", "best_eval",
                         "train_return_last50", "episodes_done", "hours", "peak_vram_gib", "gpu", "commit"]
    write_csv(path, header + prediction_header("fresh_"), rows)


def build_report(root: Path, tasks: list[str], scale: Scale) -> str:
    lines = ["# Ablation: are both the stochastic and the deterministic parts necessary?", "",
             "Claim tested (PlaNet, Section 5 and Figure 4): without the stochastic part the agent does not learn. "
             "Each model is compared at the paper's settings and after the same small tuning budget.", ""]
    if TUNE_TASK in tasks:
        lines += tuning_section(root, scale)
        lines += diagnostics_section(root, scale)
    for task in tasks:
        lines += results_section(root, task, scale)
    return "\n".join(lines)


def write_report(root: Path, tasks: list[str], scale: Scale) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    write_curves(root, root / "curves.csv")
    write_metrics(root, root / "metrics_all.csv")
    write_evaluations(root, root / "evaluations.csv")
    write_runs(root, root / "runs.csv")
    path = root / "report.md"
    path.write_text(build_report(root, tasks, scale), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("runs/ablation"))
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    print(write_report(args.root, args.tasks, SMOKE if args.smoke else FULL).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
