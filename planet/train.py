"""PlaNet training loop. Run with: uv run python -m planet.train

Press Ctrl+C to stop: it finishes the current episode, saves, and exits. Rerunning with
the same --logdir resumes from there. A second Ctrl+C, or closing the window, stops at
once and resumes from the last periodic checkpoint, losing at most checkpoint_every episodes.

A run ends in one of two files: final_eval.json when it finished, or diverged.json when the
weights became NaN or infinite. Rerunning a run that has either file does nothing.

What a run folder holds:
    metrics.csv           one row per episode: returns, test results, losses averaged over the
                          episode's updates, how much randomness the model uses, timings
    milestones.json       10-episode evaluations at --eval-milestones, each with the imagination
                          test of planet.prediction run on those same episodes
    final_eval.json       the same at the end
    evals/epNNNNN.npz     rewards and actions of those evaluation episodes, the frames of the
                          first one (a video), and real against imagined frames for a figure
    episodes_compact.npz  rewards and actions of every training episode, kept after cleanup
    run_info.json         code version, library versions, GPU, peak memory, hours
"""
import csv
import dataclasses
import json
import math
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from .agent import Agent, Episode, configure_torch, random_episode
from .config import Config, parse_config
from .env import Env
from .interrupt import StopRequest
from .prediction import measure
from .replay import Replay

FIELDS = [
    "episode", "env_steps", "updates", "train_return", "eval_return", "eval_std", "image_loss", "reward_loss",
    "kl", "prior_std", "post_std", "grad_norm", "train_seconds", "collect_seconds", "elapsed_hours",
]


def save_episode(directory: Path, index: int, episode: Episode, compress: bool = False) -> None:
    save = np.savez_compressed if compress else np.savez
    save(directory / f"{index:05d}.npz", frames=episode.frames, actions=episode.actions, rewards=episode.rewards)


def load_episodes(directory: Path, count: int, replay: Replay) -> None:
    for index in range(count):
        with np.load(directory / f"{index:05d}.npz") as data:
            replay.add(data["frames"], data["actions"], data["rewards"])


def save_checkpoint(path: Path, agent: Agent, episode: int, updates: int, elapsed: float, weights_only: bool = False) -> None:
    temporary = path.with_suffix(".tmp")
    state = dict(model=agent.model.state_dict(), episode=episode, updates=updates, elapsed=elapsed)
    if not weights_only:
        state["optimizer"] = agent.optimizer.state_dict()
    torch.save(state, temporary)
    os.replace(temporary, path)  # Atomic, so stopping mid-save cannot corrupt the checkpoint.


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2))
    os.replace(temporary, path)


def trim_metrics(path: Path, episode: int) -> None:
    """Drops rows from after the checkpoint being resumed, as those episodes get redone."""
    if path.exists():
        with path.open(newline="") as file:
            rows = [row for row in csv.DictReader(file) if int(row["episode"]) <= episode]
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)


def append_metrics(path: Path, row: dict) -> None:
    is_new = not path.exists()
    with path.open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def summarize(episodes: list[Episode]) -> dict:
    scores = [episode.score for episode in episodes]
    return dict(mean=float(np.mean(scores)), std=float(np.std(scores)), scores=scores)


def record_evaluation(agent: Agent, episodes: list[Episode], directory: Path, episode: int) -> dict:
    """The scores, the imagination test on the same episodes, and the episodes themselves."""
    summary = summarize(episodes)
    example = {}
    try:
        summary["prediction"], example = measure(agent, episodes)
    except Exception as error:  # A diagnostic must never cost the run.
        summary["prediction_error"] = repr(error)
        print(f"Imagination test failed: {error!r}", flush=True)
    directory.mkdir(exist_ok=True)
    np.savez_compressed(
        directory / f"ep{episode:05d}.npz",
        rewards=np.stack([e.rewards for e in episodes]), actions=np.stack([e.actions for e in episodes]),
        video=episodes[0].frames, **{f"example_{key}": value for key, value in example.items()},
    )
    return summary


def save_compact(episode_dir: Path, path: Path) -> None:
    """Rewards and actions of every saved training episode: small, and enough for any later statistic."""
    files = sorted(episode_dir.glob("*.npz"))
    if not files:
        return
    rewards, actions = [], []
    for file in files:
        with np.load(file) as data:
            rewards.append(data["rewards"])
            actions.append(data["actions"])
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temporary, rewards=np.stack(rewards), actions=np.stack(actions))
    os.replace(temporary, path)


def git_output(*arguments: str) -> str:
    try:
        return subprocess.run(["git", *arguments], capture_output=True, text=True, timeout=10,
                              cwd=Path(__file__).parent).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def run_info(device: torch.device) -> dict:
    info = dict(commit=git_output("rev-parse", "HEAD"),
                uncommitted_changes=bool(git_output("status", "--porcelain", "--untracked-files=no")),
                python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                started=time.strftime("%Y-%m-%d %H:%M:%S"))
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
    return info


def weights_are_finite(agent: Agent) -> bool:
    return bool(torch.stack([p.isfinite().all() for p in agent.params]).all().item())


def lock_run(logdir: Path):
    """An exclusive lock on the run folder, so two copies never train into it. None if taken."""
    logdir.mkdir(parents=True, exist_ok=True)
    lock = (logdir / ".lock").open("a+")
    try:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock.close()
        return None
    return lock


def train(cfg: Config) -> None:
    logdir = Path(cfg.logdir)
    for name in ("final_eval.json", "diverged.json"):
        if (logdir / name).exists():
            print(f"{logdir} already has {name}, nothing to do.")
            return
    lock = lock_run(logdir)  # noqa: F841  Held until this process exits.
    if lock is None:
        raise SystemExit(f"Another process is already training in {logdir}.")
    stop = StopRequest("Stopping: finishing this episode, then saving.")
    device = configure_torch(cfg)
    episode_dir = logdir / "episodes"
    episode_dir.mkdir(parents=True, exist_ok=True)
    (logdir / "config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=2))
    checkpoint_path = logdir / "checkpoint.pt"
    milestone_path = logdir / "milestones.json"
    eval_dir = logdir / "evals"
    info_path = logdir / "run_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else run_info(device)
    info.setdefault("sessions", []).append(time.strftime("%Y-%m-%d %H:%M:%S"))  # Each start or resume.
    write_json(info_path, info)

    env = Env(cfg.domain, cfg.task, cfg.action_repeat, cfg.episode_steps, cfg.seed)
    eval_env = Env(cfg.domain, cfg.task, cfg.action_repeat, cfg.episode_steps, cfg.seed + 1)
    agent = Agent(cfg, env.action_dim, device)
    replay = Replay(cfg.total_episodes, env.max_steps, env.action_dim, device, cfg.replay_device)
    print(f"Device {device} | replay in {replay.storage} | jit={cfg.jit} amp={cfg.amp} | "
          f"model={cfg.model} activation={cfg.activation} mean_only={cfg.mean_only} kl_scale={cfg.kl_scale} lr={cfg.lr}")

    episode = updates = 0
    previous_elapsed = 0.0
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        agent.model.load_state_dict(checkpoint["model"])
        agent.optimizer.load_state_dict(checkpoint["optimizer"])
        episode, updates = checkpoint["episode"], checkpoint["updates"]
        previous_elapsed = checkpoint["elapsed"]
        load_episodes(episode_dir, episode, replay)
        print(f"Resumed at episode {episode}, update {updates}")
    else:
        for _ in range(cfg.seed_episodes):
            seed_episode = random_episode(env)
            save_episode(episode_dir, episode, seed_episode, cfg.compress_episodes)
            replay.add(seed_episode.frames, seed_episode.actions, seed_episode.rewards)
            episode += 1
        print(f"Collected {episode} random seed episodes")

    milestones = json.loads(milestone_path.read_text()) if milestone_path.exists() else {}
    trim_metrics(logdir / "metrics.csv", episode)
    start = time.perf_counter()
    start_episode = episode
    while episode < cfg.total_episodes:
        tick = time.perf_counter()
        sums = {}
        for _ in range(cfg.collect_interval):
            for key, value in agent.update(*replay.sample(cfg.batch_size, cfg.chunk_length)).items():
                sums[key] = sums[key] + value if key in sums else value
        updates += cfg.collect_interval
        # Averaged over the episode's updates, read with one GPU sync instead of one per update.
        metrics = {key: value.item() / cfg.collect_interval for key, value in sums.items()}
        if not all(math.isfinite(value) for value in metrics.values()) or not weights_are_finite(agent):
            # A result, not a crash: retrying from the checkpoint would usually diverge again.
            save_compact(episode_dir, logdir / "episodes_compact.npz")
            write_json(logdir / "diverged.json", dict(episode=episode, updates=updates, metrics=metrics))
            print(f"DIVERGED at episode {episode}, update {updates}: {metrics}", flush=True)
            return
        if device.type == "cuda":
            torch.cuda.synchronize()
        tock = time.perf_counter()

        collected = agent.run_episode(env, cfg.exploration_noise)
        replay.add(collected.frames, collected.actions, collected.rewards)
        save_episode(episode_dir, episode, collected, cfg.compress_episodes)
        episode += 1
        collect_seconds = time.perf_counter() - tock

        eval_return = eval_std = ""
        if episode % cfg.eval_every == 0:
            tests = [agent.run_episode(eval_env, 0.0).score for _ in range(cfg.eval_episodes)]
            eval_return, eval_std = float(np.mean(tests)), float(np.std(tests))

        now = time.perf_counter() - start
        elapsed = previous_elapsed + now
        append_metrics(logdir / "metrics.csv", dict(
            episode=episode, env_steps=episode * cfg.episode_steps, updates=updates,
            train_return=round(collected.score, 2),
            eval_return=round(eval_return, 2) if eval_return != "" else "",
            eval_std=round(eval_std, 2) if eval_std != "" else "",
            train_seconds=round(tock - tick, 3), collect_seconds=round(collect_seconds, 3),
            elapsed_hours=round(elapsed / 3600, 4),
            **{key: round(value, 4) for key, value in metrics.items()},
        ))
        remaining = (cfg.total_episodes - episode) * now / (episode - start_episode)
        print(
            f"ep {episode:4d}/{cfg.total_episodes} | return {collected.score:6.1f}"
            + (f" | eval {eval_return:6.1f}" if eval_return != "" else "")
            + f" | img {metrics['image_loss']:7.1f} rew {metrics['reward_loss']:.3f} kl {metrics['kl']:.2f}"
            + f" | train {tock - tick:5.1f}s collect {collect_seconds:5.1f}s"
            + f" | elapsed {elapsed / 3600:.2f}h, left {remaining / 3600:.2f}h",
            flush=True,
        )
        if device.type == "cuda" and episode - start_episode in (1, 10):
            info["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            write_json(info_path, info)
            print(f"Peak VRAM: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB allocated, "
                  f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GiB reserved", flush=True)

        # Before the checkpoint, so a checkpoint at a milestone always has its evaluation.
        if episode in cfg.milestones and episode < cfg.total_episodes and str(episode) not in milestones:
            tests = [agent.run_episode(eval_env, 0.0) for _ in range(cfg.final_eval_episodes)]
            milestones[str(episode)] = record_evaluation(agent, tests, eval_dir, episode)
            write_json(milestone_path, milestones)
            print(f"Milestone {episode}: {milestones[str(episode)]['mean']:.1f} "
                  f"+/- {milestones[str(episode)]['std']:.1f} over {cfg.final_eval_episodes} episodes", flush=True)

        if episode % cfg.checkpoint_every == 0 or stop.requested:
            save_checkpoint(checkpoint_path, agent, episode, updates, elapsed)
        if stop.requested:
            print(f"Saved at episode {episode}. Run the same command to resume.", flush=True)
            return

    elapsed = previous_elapsed + time.perf_counter() - start
    save_checkpoint(checkpoint_path, agent, episode, updates, elapsed)
    tests = []
    for _ in range(cfg.final_eval_episodes):
        if stop.requested:
            print("Training is saved. Run the same command to redo the final evaluation.", flush=True)
            return
        tests.append(agent.run_episode(eval_env, 0.0))
    save_compact(episode_dir, logdir / "episodes_compact.npz")
    summary = record_evaluation(agent, tests, eval_dir, episode)
    info.update(hours=round(elapsed / 3600, 3), finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    if device.type == "cuda":
        info["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    write_json(info_path, info)
    write_json(logdir / "final_eval.json", summary)  # Last, as it marks the run as finished.
    print(f"Final evaluation over {len(tests)} episodes: {summary['mean']:.1f} +/- {summary['std']:.1f}")
    if cfg.cleanup:
        # Frames and optimizer only: episodes_compact.npz keeps the rewards and actions.
        save_checkpoint(checkpoint_path, agent, episode, updates, elapsed, weights_only=True)
        shutil.rmtree(episode_dir, ignore_errors=True)


if __name__ == "__main__":
    config, _ = parse_config("Train PlaNet.")
    try:
        train(config)
    except KeyboardInterrupt:
        print("Stopped at once. Run the same command to resume from the last checkpoint.", flush=True)
