"""Runs the ablation as a queue with several training runs in parallel. Restartable.

    uv run python -m planet.ablation --workers 3          Runs everything left to do
    uv run python -m planet.ablation --list               Shows each job's state
    uv run python -m planet.ablation --smoke --root runs/ablation_smoke    Tiny version, to test it

Stopping: Ctrl+C, `touch <root>/STOP`, or `kill -INT $(cat <root>/runner.pid)`. Each run saves
after its current episode, and running the same command resumes. A run that crashes is retried
from its checkpoint, up to 3 times, and again after the runner restarts. A run whose log stops
moving for 30 minutes is restarted.
Change the number of parallel runs while it runs by writing a number to <root>/WORKERS.

The runner rewrites <root>/status.md every minute and <root>/report.md after every finished job.
With less than 2 GiB of free disk it starts no new training runs, and carries on once there is room.
"""
import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from .check_env import pick_gl_backend
from .grid import FULL, SMOKE, TASKS, Job, build_jobs, run_state
from .report import write_report

RETRIES = 3
RETRY_WAIT_SECONDS = 60
STALL_SECONDS = 30 * 60
STOP_WAIT_SECONDS = 180
POLL_SECONDS = 5
STATUS_SECONDS = 60
MIN_FREE_GIB = 2.0  # A run that fills the disk mid-save would crash, so none start below this.

stop_requested = False


def request_stop(*_) -> None:
    global stop_requested
    stop_requested = True


@dataclass
class Running:
    job: Job
    process: subprocess.Popen
    log: Path
    started: float
    log_file: object


class Log:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("a", encoding="utf-8")

    def event(self, message: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        print(line, flush=True)
        self.file.write(line + "\n")
        self.file.flush()


def hold_single_instance(root: Path):
    """Stops a second copy starting on the same folder. The OS drops the lock if this process dies."""
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / ".lock").open("a+")
    try:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit(f"The ablation is already running on {root}. Stop that one first.")
    return lock


def start(job: Job, root: Path, env: dict) -> Running:
    job.logdir.mkdir(parents=True, exist_ok=True)
    log = job.logdir / ("analysis.log" if job.kind == "analysis" else "train.log")
    log_file = log.open("a", encoding="utf-8")
    log_file.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(job.arguments)}\n")
    log_file.flush()
    # A separate process group, so Ctrl+C reaches only the runner, which then stops each run cleanly.
    extra = dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == "nt" else dict(start_new_session=True)
    process = subprocess.Popen([sys.executable, *job.arguments], stdout=log_file, stderr=subprocess.STDOUT,
                               env=env, cwd=Path.cwd(), **extra)
    return Running(job, process, log, time.time(), log_file)


def ask_to_stop(process: subprocess.Popen) -> None:
    """The same as one Ctrl+C: the run finishes its episode and saves."""
    try:
        process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
    except (OSError, ValueError):
        pass


def episode_progress(logdir: Path) -> int:
    path = logdir / "metrics.csv"
    if not path.exists():
        return 0
    lines = path.read_text().strip().splitlines()
    try:
        return int(lines[-1].split(",")[0]) if len(lines) > 1 else 0
    except ValueError:
        return 0


def free_gib(root: Path) -> float:
    return shutil.disk_usage(root).free / 2**30


def read_workers(root: Path, default: int) -> int:
    try:
        return max(0, int((root / "WORKERS").read_text().strip()))
    except (OSError, ValueError):
        return default


def write_status(root: Path, jobs: list[Job], running: dict[str, Running], attempts: dict[str, int],
                 workers: int, started: float) -> None:
    counts: dict[str, int] = {}
    lines = [f"# Ablation status, {time.strftime('%Y-%m-%d %H:%M:%S')}", "",
             f"Runner up {(time.time() - started) / 3600:.1f} h, {workers} parallel runs, pid {os.getpid()}, "
             f"{free_gib(root):.1f} GiB free disk.", ""]
    rows = []
    remaining: dict[str, int] = {}
    for job in jobs:
        state = "running" if job.name in running else job.state
        counts[state] = counts.get(state, 0) + 1
        if job.kind == "train" and state in ("pending", "running"):
            remaining[job.task] = remaining.get(job.task, 0) + job.episodes - episode_progress(job.logdir)
        if state == "running":
            run = running[job.name]
            done = episode_progress(job.logdir)
            progress = f"{done}/{job.episodes}" if job.kind == "train" else "analysis"
            rows.append(f"| {job.name} | {progress} | {(time.time() - run.started) / 3600:.2f} h | {attempts.get(job.name, 0) + 1} |")
    lines.append("Jobs: " + ", ".join(f"{count} {state}" for state, count in sorted(counts.items())))
    lines.append("Episodes left to train: " + ", ".join(f"{task} {count}" for task, count in remaining.items()))
    lines += ["", "| Running | Episodes | Time in this attempt | Attempt |", "|---|---|---|---|", *rows, ""]
    problems = [job.name + ": " + job.state for job in jobs if job.state in ("failed", "diverged")]
    if problems:
        lines += ["Ended without a score:", *[f"- {problem}" for problem in problems], ""]
    lines.append("Tuned runs appear once their model's tuning has ended; cheetah once all cartpole tuning has.")
    temporary = root / "status.tmp"
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(temporary, root / "status.md")


def show_list(jobs: list[Job]) -> None:
    for job in jobs:
        progress = f"{episode_progress(job.logdir)}/{job.episodes}" if job.kind == "train" else ""
        print(f"  {job.name:60s} {job.state:9s} {progress}")


def needs_state(job: Job) -> str:
    """ready, waiting (a needed run is still going), or blocked (a needed run has no score)."""
    states = [run_state(path) for path in job.needs]
    if all(state == "done" for state in states):
        return "ready"
    if any(state in ("diverged", "failed") for state in states):
        return "blocked"
    return "waiting"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("runs/ablation"))
    parser.add_argument("--workers", type=int, default=3, help="Runs in parallel. The pilot recommends a number.")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--smoke", action="store_true", help="Tiny version of everything, to test the pipeline.")
    parser.add_argument("--list", action="store_true", help="Show each job's state and exit.")
    parser.add_argument("--train-args", default="", help='Extra flags for every run, such as "--device cpu".')
    args = parser.parse_args()
    scale = SMOKE if args.smoke else FULL
    extra = args.train_args.split()
    root = args.root

    if args.list:
        show_list(build_jobs(root, args.tasks, scale, extra))
        return

    lock = hold_single_instance(root)  # noqa: F841  Held until this process exits.
    (root / "STOP").unlink(missing_ok=True)
    (root / "runner.pid").write_text(str(os.getpid()))
    log = Log(root / "runner.log")
    # A restart gets fresh attempts for runs that gave up, since the cause may be fixed. Diverged runs stay.
    for marker in [*root.rglob("failed.json"), *root.rglob("reward_error.failed")]:
        marker.unlink()
        log.event(f"RETRYING {marker.parent}, which gave up last time")
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, request_stop)

    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
               PYTORCH_CUDA_ALLOC_CONF=os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"))
    backend = pick_gl_backend()
    if os.name != "nt":
        if backend is None:
            sys.exit("No MuJoCo rendering backend works here. Run python -m planet.ablation.check_env.")
        env["MUJOCO_GL"] = backend
        env["PYOPENGL_PLATFORM"] = backend
    log.event(f"START root={root} workers={args.workers} tasks={args.tasks} smoke={args.smoke} "
              f"render={backend or 'glfw'} extra={extra}")

    running: dict[str, Running] = {}
    attempts: dict[str, int] = {}
    not_before: dict[str, float] = {}
    started = time.time()
    last_status = 0.0
    report_due = True
    low_disk = False
    while True:
        if (root / "STOP").exists():
            request_stop()
        if stop_requested:
            break

        for name, run in list(running.items()):
            code = run.process.poll()
            stalled = code is None and time.time() - max(run.started, run.log.stat().st_mtime) > STALL_SECONDS
            if stalled:
                log.event(f"STALLED {name}: no output for {STALL_SECONDS // 60} min, restarting it")
                run.process.kill()
                code = run.process.wait()
            if code is None:
                continue
            run.log_file.close()
            del running[name]
            state = run.job.state
            if state in ("done", "diverged"):
                log.event(f"{state.upper()} {name} after {(time.time() - run.started) / 3600:.2f} h")
                report_due = True
                continue
            attempts[name] = attempts.get(name, 0) + 1
            log.event(f"FAILED {name}, exit code {code}, attempt {attempts[name]} of {RETRIES}; see {run.log}")
            if attempts[name] >= RETRIES:
                marker = run.job.logdir / ("reward_error.failed" if run.job.kind == "analysis" else "failed.json")
                marker.write_text(f'{{"exit_code": {code}, "attempts": {attempts[name]}}}\n')
                log.event(f"GAVE UP on {name}")
                report_due = True
            else:
                not_before[name] = time.time() + RETRY_WAIT_SECONDS

        jobs = build_jobs(root, args.tasks, scale, extra)
        workers = read_workers(root, args.workers)
        waiting = False
        disk_full = free_gib(root) < MIN_FREE_GIB
        if disk_full != low_disk:
            log.event(f"LOW DISK: {free_gib(root):.1f} GiB free, starting no new training runs until there is "
                      f"{MIN_FREE_GIB} GiB" if disk_full else "Disk space is back, starting runs again")
            low_disk = disk_full
        for job in jobs:
            if len(running) >= workers:
                break
            if job.name in running or job.state != "pending" or time.time() < not_before.get(job.name, 0):
                waiting = waiting or (job.name not in running and job.state == "pending")
                continue
            # Two jobs never share a folder at once: an analysis waits for its training run.
            if any(run.job.logdir == job.logdir for run in running.values()):
                waiting = True
                continue
            if disk_full and job.kind == "train":
                waiting = True
                continue
            needs = needs_state(job)
            if needs == "waiting":
                waiting = True
                continue
            if needs == "blocked":
                continue
            running[job.name] = start(job, root, env)
            log.event(f"START {job.name}" + (f", attempt {attempts[job.name] + 1}" if job.name in attempts else ""))

        if time.time() - last_status > STATUS_SECONDS or report_due:
            write_status(root, jobs, running, attempts, workers, started)
            last_status = time.time()
        if report_due:
            write_report(root, args.tasks, scale)
            report_due = False

        pending = [job for job in jobs if job.state == "pending" and job.name not in running
                   and needs_state(job) != "blocked"]
        if not running and not pending and not waiting:
            break
        time.sleep(POLL_SECONDS)

    if stop_requested and running:
        log.event(f"STOPPING {len(running)} runs: each finishes its episode and saves")
        for run in running.values():
            ask_to_stop(run.process)
        deadline = time.time() + STOP_WAIT_SECONDS
        while time.time() < deadline and any(run.process.poll() is None for run in running.values()):
            time.sleep(1)
        for run in running.values():
            if run.process.poll() is None:
                run.process.kill()  # Resumes from its last periodic checkpoint.
            run.log_file.close()
        running.clear()

    jobs = build_jobs(root, args.tasks, scale, extra)
    write_status(root, jobs, running, attempts, 0, started)
    report = write_report(root, args.tasks, scale)
    if stop_requested:
        log.event(f"STOPPED. Progress is saved; run the same command to resume. Results so far: {report}")
    else:
        unfinished = [job.name for job in jobs if job.state not in ("done",)]
        log.event(f"FINISHED. {len(jobs) - len(unfinished)} of {len(jobs)} jobs done"
                  + (f"; without a score: {', '.join(unfinished)}" if unfinished else "") + f". See {report}")
    (root / "runner.pid").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
