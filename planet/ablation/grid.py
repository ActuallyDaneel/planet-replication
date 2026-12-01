"""The ablation's runs, worked out from what is already on disk.

Layout under the root (runs/ablation by default):
    <task>/tune/<variant>/<setting>/              tuning run, seed 100, cartpole only
    <task>/final/<variant>/<setting>/seed<N>/     final runs, seeds 0-2
    <task>/final/.../seed<N>/reward_error.json    12-step reward prediction error

Condition A (paper settings) is final/<variant>/relu_1e-3. Condition B (tuned) is
final/<variant>/<best setting from cartpole tuning>, which is the same folder as A when the
paper setting wins, so nothing is trained twice.
"""
import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

# Each model is RSSM plus a few flags. det_mean removes sampling and keeps everything else, as the
# official code's mean_only flag does; it is the paper's deterministic baseline.
VARIANTS = {
    "rssm": [],
    "ssm": ["--model", "ssm"],
    "det_mean": ["--mean-only"],
}
# Tuned on cartpole, then dropped (see findings.md). With no KL loss nothing trains the prior, and the
# planner imagines only through the prior, so this model cannot plan by construction. Its tuning runs
# stay on disk and in the report; nothing more is run for it.
DROPPED = {
    "det_paper": ["--mean-only", "--kl-scale", "0"],
}
# One cartpole run each at the paper's setting and the tuning seed, to find why det_mean fails.
# det_mean's KL settles under the 3 free nats, so its prior gets almost no gradient.
DIAGNOSTICS = {
    "det_mean_nofree": ["--mean-only", "--free-nats", "0"],  # Free nats only.
    "det_mse": ["--mean-only", "--free-nats", "0", "--unit-std-kl"],  # Plain squared error on the means.
}
FLAGS = {**VARIANTS, **DROPPED, **DIAGNOSTICS}
# The paper's setting is first, so it wins ties.
SETTINGS = {
    "relu_1e-3": ("relu", 1e-3),
    "relu_3e-4": ("relu", 3e-4),
    "elu_1e-3": ("elu", 1e-3),
    "elu_3e-4": ("elu", 3e-4),
}
PAPER = "relu_1e-3"
TASKS = {  # name: (domain, task, action repeat from the paper's Appendix A)
    "cartpole_swingup": ("cartpole", "swingup", 8),
    "cheetah_run": ("cheetah", "run", 4),
}
TUNE_TASK = "cartpole_swingup"
TUNE_SEED = 100  # Separate from the final seeds, so selection does not favour them.
SEEDS = (0, 1, 2)


@dataclass(frozen=True)
class Scale:
    tune_episodes: int
    final_episodes: int
    milestone_every: int  # A 10-episode evaluation with the imagination test every this many episodes.
    report_episodes: tuple[int, ...]  # Columns of the report's tables; the last is the end of the run.
    smoke: bool = False

    def milestones(self, episodes: int) -> str:
        return ",".join(str(episode) for episode in range(self.milestone_every, episodes, self.milestone_every))

    @property
    def tune_window(self) -> int:
        """Selection uses evaluations from the last fifth of a tuning run."""
        return max(1, self.tune_episodes // 5)


FULL = Scale(250, 500, 50, (100, 250, 500))
SMOKE = Scale(4, 6, 3, (3, 6), smoke=True)
# Every run: 3 test episodes every 10 episodes, for learning curves with error bars.
EVAL_EPISODES = 3


@dataclass
class Job:
    name: str
    logdir: Path
    arguments: list[str]  # For python -m ...
    kind: str  # "train" or "analysis"
    task: str
    episodes: int = 0
    needs: list[Path] = field(default_factory=list)  # Run folders that must have finished first.

    @property
    def state(self) -> str:
        return run_state(self.logdir, self.kind)


def run_state(logdir: Path, kind: str = "train") -> str:
    if kind == "analysis":
        return "done" if (logdir / "reward_error.json").exists() else (
            "failed" if (logdir / "reward_error.failed").exists() else "pending")
    if (logdir / "final_eval.json").exists():
        return "done"
    if (logdir / "diverged.json").exists():
        return "diverged"
    if (logdir / "failed.json").exists():
        return "failed"
    return "pending"


def tune_dir(root: Path, variant: str, setting: str) -> Path:
    return root / TUNE_TASK / "tune" / variant / setting


def diag_dir(root: Path, name: str) -> Path:
    return root / TUNE_TASK / "diag" / name / PAPER


def final_dir(root: Path, task: str, variant: str, setting: str, seed: int) -> Path:
    return root / task / "final" / variant / setting / f"seed{seed}"


def train_arguments(task: str, variant: str, setting: str, seed: int, logdir: Path, episodes: int,
                    milestones: str, scale: Scale, extra: list[str]) -> list[str]:
    domain, task_name, repeat = TASKS[task]
    activation, lr = SETTINGS[setting]
    arguments = [
        "-m", "planet.train", "--domain", domain, "--task", task_name, "--action-repeat", str(repeat),
        "--seed", str(seed), "--logdir", str(logdir), "--total-episodes", str(episodes),
        "--activation", activation, "--lr", str(lr), "--compress-episodes",
        # Episodes and the optimizer are kept (about 45 MB per cartpole run, 250 MB per cheetah run),
        # so a finished run can later be extended to more episodes.
        "--eval-episodes", str(EVAL_EPISODES), *FLAGS[variant],
    ]
    if milestones:
        arguments += ["--eval-milestones", milestones]
    if scale.smoke:
        arguments.append("--smoke")
    return arguments + extra


def eval_returns(logdir: Path) -> dict[int, float]:
    path = logdir / "metrics.csv"
    if not path.exists():
        return {}
    with path.open(newline="") as file:
        return {int(row["episode"]): float(row["eval_return"]) for row in csv.DictReader(file) if row["eval_return"]}


def tune_score(logdir: Path, scale: Scale) -> float | None:
    """Mean of the final 10-episode evaluation and the periodic evaluations in the last fifth.

    Diverged runs score minus infinity. None means not finished, or failed.
    """
    state = run_state(logdir)
    if state == "diverged":
        return -math.inf
    if state != "done":
        return None
    final = json.loads((logdir / "final_eval.json").read_text())["scores"]
    start = scale.tune_episodes - scale.tune_window
    periodic = [value for episode, value in eval_returns(logdir).items() if episode > start]
    scores = final + periodic
    return float(sum(scores) / len(scores))


def selection(root: Path, variant: str, scale: Scale) -> tuple[str | None, dict[str, float | None]]:
    """The best setting once all of a variant's tuning runs have ended, else None."""
    scores = {setting: tune_score(tune_dir(root, variant, setting), scale) for setting in SETTINGS}
    states = {setting: run_state(tune_dir(root, variant, setting)) for setting in SETTINGS}
    if any(state == "pending" for state in states.values()):
        return None, scores
    finished = {setting: score for setting, score in scores.items() if score is not None}
    if not finished or all(score == -math.inf for score in finished.values()):
        return PAPER, scores  # Nothing usable to choose from.
    return max(finished, key=lambda setting: finished[setting]), scores


def build_jobs(root: Path, tasks: list[str], scale: Scale, extra: list[str]) -> list[Job]:
    """All jobs that can be known right now, in priority order.

    Tuned runs appear once their variant's tuning has ended. Cheetah waits for all of cartpole's
    tuning, so long cheetah runs never hold up cartpole's tuned runs.
    """
    jobs: list[Job] = []
    chosen = {variant: selection(root, variant, scale)[0] for variant in VARIANTS}

    if TUNE_TASK in tasks:
        # First: they decide how to read det_mean's results, and take 2 runs.
        for name in DIAGNOSTICS:
            logdir = diag_dir(root, name)
            jobs.append(Job(
                f"{TUNE_TASK} diag {name} {PAPER}", logdir,
                train_arguments(TUNE_TASK, name, PAPER, TUNE_SEED, logdir, scale.tune_episodes,
                                scale.milestones(scale.tune_episodes), scale, extra),
                "train", TUNE_TASK, scale.tune_episodes,
            ))
        for setting in SETTINGS:
            for variant in VARIANTS:
                logdir = tune_dir(root, variant, setting)
                jobs.append(Job(
                    f"{TUNE_TASK} tune {variant} {setting}", logdir,
                    train_arguments(TUNE_TASK, variant, setting, TUNE_SEED, logdir, scale.tune_episodes,
                                    scale.milestones(scale.tune_episodes), scale, extra),
                    "train", TUNE_TASK, scale.tune_episodes,
                ))

    tuning_done = all(setting is not None for setting in chosen.values())
    for task in tasks:
        if task != TUNE_TASK and not tuning_done:
            continue
        conditions = [("paper", {variant: PAPER for variant in VARIANTS})]
        conditions.append(("tuned", {variant: setting for variant, setting in chosen.items() if setting}))
        # Seed by seed, so stopping early leaves both conditions complete with fewer seeds.
        # Cheetah's replay (1.5 GB at 500 episodes) stays in RAM, so 3 runs fit a 20 GB GPU.
        memory = ["--replay-device", "cpu"] if task == "cheetah_run" and not scale.smoke else []
        finals = []
        for seed in SEEDS:
            for condition, settings in conditions:
                for variant, setting in settings.items():
                    logdir = final_dir(root, task, variant, setting, seed)
                    if any(job.logdir == logdir for job in jobs):
                        continue  # The tuned setting is the paper one.
                    jobs.append(Job(
                        f"{task} {condition} {variant} {setting} seed{seed}", logdir,
                        train_arguments(task, variant, setting, seed, logdir, scale.final_episodes,
                                        scale.milestones(scale.final_episodes), scale, memory + extra),
                        "train", task, scale.final_episodes,
                    ))
                    finals.append(logdir)
        for logdir in finals:
            analysis = ["-m", "planet.ablation.reward_error", "--logdir", str(logdir)]
            if "--device" in extra:
                analysis += ["--device", extra[extra.index("--device") + 1]]
            jobs.append(Job(f"{task} reward-error {logdir.relative_to(root / task / 'final').as_posix()}",
                            logdir, analysis, "analysis", task, needs=[logdir]))
    return jobs
