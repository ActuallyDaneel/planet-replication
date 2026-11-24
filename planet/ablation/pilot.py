"""Measures how many runs in parallel give the most training per hour on this machine.

    uv run python -m planet.ablation.pilot --workers 1 2 3 --minutes 8

For each count, it starts that many full-size cartpole RSSM runs at once, lets them train for
the given minutes, then stops them and reads their per-episode times. It prints episodes per
hour in total, the lowest free VRAM seen, and how long the whole ablation would take. The
first minutes of each run (seed episodes and TorchScript warm-up) are left out. The pilot's
folders are deleted afterwards. Allow (minutes + 2) per count.
"""
import argparse
import csv
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from .check_env import pick_gl_backend
from ..config import Config
from .grid import EVAL_EPISODES, FULL, SEEDS, SETTINGS, TASKS, VARIANTS

WARMUP_EPISODES = 6  # Seed episodes plus the first, slower one.
CHEETAH_COST = 2.0  # Cheetah has twice the agent steps per episode; updates cost the same, so this is an upper bound.


def free_vram_gib() -> float | None:
    try:
        output = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                                capture_output=True, text=True, timeout=20).stdout
        return float(output.split()[0]) / 1024
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def free_vram_torch() -> float | None:
    """On a MIG slice nvidia-smi may report N/A, so ask CUDA in a short-lived child."""
    code = "import torch; f, t = torch.cuda.mem_get_info(); print(f / 2**30)"
    try:
        return float(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60).stdout)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def seconds_per_episode(logdir: Path) -> list[float]:
    path = logdir / "metrics.csv"
    if not path.exists():
        return []
    with path.open(newline="") as file:
        rows = [row for row in csv.DictReader(file) if int(row["episode"]) > WARMUP_EPISODES]
    hours = [float(row["elapsed_hours"]) for row in rows]
    return [3600 * (b - a) for a, b in zip(hours, hours[1:])]  # Includes evaluation and saving.


def collect_share(logdir: Path) -> float:
    """The share of an episode spent playing it, which is what each test episode costs again."""
    path = logdir / "metrics.csv"
    with path.open(newline="") as file:
        rows = [row for row in csv.DictReader(file) if int(row["episode"]) > WARMUP_EPISODES]
    collect = sum(float(row["collect_seconds"]) for row in rows)
    return collect / max(1e-9, collect + sum(float(row["train_seconds"]) for row in rows))


def evaluation_overhead(share: float) -> float:
    """Extra time per training episode from the queue's tests: 3 every 10, and 10 every 50 episodes."""
    return share * (EVAL_EPISODES / Config.eval_every + Config.final_eval_episodes / FULL.milestone_every)


def queue_episodes() -> dict[str, int]:
    """Training episodes in the full queue, assuming every tuned setting differs from the paper's."""
    finals = len(VARIANTS) * len(SEEDS) * FULL.final_episodes * 2
    return {"cartpole_swingup": len(VARIANTS) * len(SETTINGS) * FULL.tune_episodes + finals, "cheetah_run": finals}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--minutes", type=float, default=8.0)
    parser.add_argument("--root", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--train-args", default="")
    args = parser.parse_args()

    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
               PYTORCH_CUDA_ALLOC_CONF=os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"))
    backend = pick_gl_backend()
    if os.name != "nt":
        if backend is None:
            sys.exit("No MuJoCo rendering backend works. Run python -m planet.ablation.check_env.")
        env["MUJOCO_GL"] = env["PYOPENGL_PLATFORM"] = backend
    domain, task, repeat = TASKS["cartpole_swingup"]
    vram = free_vram_torch()
    print(f"Free VRAM before: {vram:.1f} GiB" if vram is not None else "Free VRAM unknown", flush=True)

    results = {}
    for count in args.workers:
        folder = args.root / f"workers{count}"
        shutil.rmtree(folder, ignore_errors=True)
        processes = []
        for index in range(count):
            logdir = folder / f"run{index}"
            logdir.mkdir(parents=True)
            extra = dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == "nt" else dict(start_new_session=True)
            log = (logdir / "train.log").open("w")
            processes.append((subprocess.Popen(
                [sys.executable, "-m", "planet.train", "--domain", domain, "--task", task, "--action-repeat", str(repeat),
                 "--seed", str(index), "--logdir", str(logdir), "--total-episodes", "500", "--compress-episodes",
                 *args.train_args.split()],
                stdout=log, stderr=subprocess.STDOUT, env=env, **extra), log))
        print(f"{count} runs started, measuring for {args.minutes:g} minutes", flush=True)
        deadline = time.time() + 60 * args.minutes
        lowest = None
        while time.time() < deadline:
            time.sleep(20)
            free = free_vram_gib() or free_vram_torch()  # nvidia-smi can say N/A on a MIG slice.
            if free is not None:
                lowest = free if lowest is None else min(lowest, free)
            if any(process.poll() not in (None, 0) for process, _ in processes):
                break
        crashed = [index for index, (process, _) in enumerate(processes) if process.poll() not in (None, 0)]
        for process, _ in processes:
            if process.poll() is None:
                process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
        for process, log in processes:
            try:
                process.wait(timeout=120)
            except subprocess.TimeoutExpired:
                process.kill()
            log.close()
        if crashed:
            print(f"  {len(crashed)} of {count} runs CRASHED; last lines of run{crashed[0]}:", flush=True)
            print("  " + "\n  ".join((folder / f"run{crashed[0]}" / "train.log").read_text(errors="replace").splitlines()[-15:]))
            results[count] = None
            continue
        per_run = [seconds_per_episode(folder / f"run{index}") for index in range(count)]
        if any(len(times) < 2 for times in per_run):
            print(f"  Too few episodes past warm-up in {args.minutes:g} minutes; use more --minutes.", flush=True)
            results[count] = None
            continue
        peaks = [float(line.split()[2]) for index in range(count)
                 for line in (folder / f"run{index}" / "train.log").read_text(errors="replace").splitlines()
                 if line.startswith("Peak VRAM")]
        if peaks:
            print(f"  Peak VRAM allocated per run: {max(peaks):.1f} GiB (the replay adds about 0.8 GiB by episode 500)")
        overhead = evaluation_overhead(sum(collect_share(folder / f"run{i}") for i in range(count)) / count)
        means = [sum(times) / len(times) * (1 + overhead) for times in per_run]
        throughput = sum(3600 / mean for mean in means)
        results[count] = throughput
        print(f"  {sum(means) / count:.1f} s per episode per run including tests (+{overhead:.0%}), "
              f"{throughput:.0f} episodes per hour in total"
              + (f", lowest free VRAM {lowest:.1f} GiB" if lowest is not None else ""), flush=True)
        shutil.rmtree(folder, ignore_errors=True)

    shutil.rmtree(args.root, ignore_errors=True)
    usable = {count: value for count, value in results.items() if value}
    if not usable:
        sys.exit("No setting worked. Check the train.log output above.")
    best = max(usable, key=lambda count: usable[count])
    episodes = queue_episodes()
    cartpole_hours = episodes["cartpole_swingup"] / usable[best]
    cheetah_hours = episodes["cheetah_run"] * CHEETAH_COST / usable[best]
    print()
    print(f"Best: --workers {best}, {usable[best]:.0f} cartpole episodes per hour.")
    print(f"Projected, at most: cartpole {cartpole_hours:.0f} h, then cheetah {cheetah_hours:.0f} h "
          f"(fewer if some tuned settings are the paper's, which are then not rerun).")
    print("Wall-clock projections assume every run is RSSM; SSM is a little faster.")


if __name__ == "__main__":
    main()
