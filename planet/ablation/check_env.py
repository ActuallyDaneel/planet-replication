"""Checks a machine before the ablation runs on it. About 2-4 minutes.

    uv run python -m planet.ablation.check_env

Reports the GPU, CPUs, memory and free disk, finds a MuJoCo rendering backend that works,
then trains each model for a few episodes at smoke size on the GPU. Exits non-zero if
anything fails. The runner uses the same backend search.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .grid import DIAGNOSTICS, VARIANTS

RENDER_TEST = (
    "from planet.env import Env\n"
    "env = Env('cartpole', 'swingup', 8, 80, 0)\n"
    "frame = env.reset()\n"
    "assert frame.shape == (3, 64, 64) and frame.std() > 0, 'blank frame'\n"
    "print('rendered', frame.shape, round(float(frame.std()), 1))\n"
)


def child_env(**overrides: str) -> dict:
    return dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", **overrides)


def render_works(backend: str | None) -> tuple[bool, str]:
    env = child_env()
    if backend:
        env["MUJOCO_GL"] = backend
        env["PYOPENGL_PLATFORM"] = backend if backend in ("egl", "osmesa") else env.get("PYOPENGL_PLATFORM", "")
        if not env["PYOPENGL_PLATFORM"]:
            del env["PYOPENGL_PLATFORM"]
    try:
        result = subprocess.run([sys.executable, "-c", RENDER_TEST], capture_output=True, text=True, timeout=180, env=env)
    except subprocess.TimeoutExpired:
        return False, "timed out"
    output = (result.stdout + result.stderr).strip().splitlines()
    return result.returncode == 0, output[-1] if output else ""


def pick_gl_backend() -> str | None:
    """The MUJOCO_GL value to use: whatever is set if it works, else EGL, then OSMesa."""
    if os.name == "nt":
        return None  # planet.env picks GLFW, the only Windows backend.
    candidates = [os.environ["MUJOCO_GL"]] if os.environ.get("MUJOCO_GL") else []
    candidates += [backend for backend in ("egl", "osmesa") if backend not in candidates]
    for backend in candidates:
        if render_works(backend)[0]:
            return backend
    return None


def show(label: str, value: object) -> None:
    print(f"  {label:28s} {value}", flush=True)


def main() -> None:
    failures = []
    print("Machine", flush=True)
    show("Python", sys.version.split()[0])
    show("CPUs", os.cpu_count())
    if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
        show("RAM", f"{os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE') / 2**30:.0f} GiB")
    for path in {Path.cwd(), Path(tempfile.gettempdir())}:
        show(f"Free disk at {path}", f"{shutil.disk_usage(path).free / 2**30:.1f} GiB")
    try:
        import torch
        show("torch", torch.__version__)
        show("CUDA available", torch.cuda.is_available())
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            show("GPU", torch.cuda.get_device_name(0))
            show("VRAM free / total", f"{free / 2**30:.1f} / {total / 2**30:.1f} GiB")
            x = torch.randn(512, 512, device="cuda")
            show("GPU matmul", f"ok, {float((x @ x).sum()):.1f}")
        else:
            failures.append("CUDA is not available")
    except Exception as error:  # noqa: BLE001  Any failure here is the answer.
        failures.append(f"torch: {error}")

    print("Rendering", flush=True)
    if os.name == "nt":
        ok, message = render_works(None)
        show("glfw", message)
        backend = "glfw" if ok else None
    else:
        backend = None
        for candidate in ("egl", "osmesa"):
            ok, message = render_works(candidate)
            show(candidate, ("OK " if ok else "FAILED ") + message)
            if ok and backend is None:
                backend = candidate
    if backend is None:
        failures.append("no MuJoCo rendering backend works (see README for EGL/OSMesa setup)")
    else:
        show("Using", backend)

    if not failures:
        print("Smoke training, each model at smoke size on the GPU", flush=True)
        env = child_env(**({"MUJOCO_GL": backend} if backend and os.name != "nt" else {}))
        with tempfile.TemporaryDirectory() as directory:
            for variant, flags in {**VARIANTS, **DIAGNOSTICS}.items():
                for activation in ("relu", "elu"):
                    logdir = Path(directory) / f"{variant}_{activation}"
                    start = time.perf_counter()
                    result = subprocess.run(
                        [sys.executable, "-m", "planet.train", "--smoke", "--domain", "cartpole", "--task", "swingup",
                         "--action-repeat", "8", "--logdir", str(logdir), "--activation", activation,
                         "--eval-milestones", "3", "--compress-episodes", "--cleanup", *flags],
                        capture_output=True, text=True, env=env, timeout=900,
                    )
                    ok = result.returncode == 0 and (logdir / "final_eval.json").exists()
                    show(f"{variant} {activation}", f"{'OK' if ok else 'FAILED'} in {time.perf_counter() - start:.0f} s")
                    if not ok:
                        print((result.stdout + result.stderr)[-3000:], flush=True)
                        failures.append(f"smoke training {variant} {activation}")

    print()
    if failures:
        print("FAILED:\n  " + "\n  ".join(failures))
        sys.exit(1)
    print("All checks passed.")


if __name__ == "__main__":
    main()
