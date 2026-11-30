#!/usr/bin/env bash
# Installs everything on a RenkuLab session and checks it. Run from the repository root:
#     bash scripts/renku_setup.sh
# Safe to rerun. Ends with planet.ablation.check_env, which must say "All checks passed."
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/renku_env.sh

echo "== Disk"
df -h . /tmp | sed 's/^/   /'

echo "== uv"
if ! command -v uv >/dev/null 2>&1; then
    # Wherever the install lands (pip --user base, a conda/venv bin, or ~/.local/bin), put it on PATH.
    python3 -m pip install --user --quiet uv 2>/dev/null \
        || python3 -m pip install --quiet uv 2>/dev/null \
        || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$HOME/.local/bin" sh
    export PATH="$(python3 -m site --user-base)/bin:$(dirname "$(command -v python3)"):$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    hash -r
fi
if ! command -v uv >/dev/null 2>&1; then
    echo "   uv installed but not found on PATH. Locations checked: $PATH" >&2
    exit 1
fi
uv --version

echo "== Python environment in $UV_PROJECT_ENVIRONMENT"
uv sync --frozen
uv cache clean >/dev/null 2>&1 || true  # The cache would double the space torch takes.

render_ok() {
    MUJOCO_GL="$1" PYOPENGL_PLATFORM="$1" uv run --frozen python -c "
from planet.env import Env
frame = Env('cartpole', 'swingup', 8, 80, 0).reset()
assert frame.std() > 0" >/dev/null 2>&1
}

echo "== Rendering"
if render_ok egl; then
    echo "   EGL (GPU) works"
elif render_ok osmesa; then
    echo "   OSMesa (CPU) works"
else
    echo "   Neither EGL nor OSMesa works; installing a renderer"
    if command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null && command -v apt-get >/dev/null 2>&1; then
        sudo apt-get update -qq && sudo apt-get install -y -qq libegl1 libgl1 libosmesa6 >/dev/null
    else
        # No root: Mesa (software EGL) plus the glvnd GL libraries from conda-forge into /tmp,
        # wired up through LD_LIBRARY_PATH and __EGL_VENDOR_LIBRARY_FILENAMES in renku_env.sh.
        if [ ! -x /tmp/micromamba/bin/micromamba ]; then
            mkdir -p /tmp/micromamba
            curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C /tmp/micromamba bin/micromamba
        fi
        /tmp/micromamba/bin/micromamba create -y -q -p /tmp/mesa -c conda-forge \
            mesalib libglvnd libopengl libgl >/dev/null
        source scripts/renku_env.sh
    fi
    if render_ok egl; then echo "   EGL works now"
    elif render_ok osmesa; then echo "   OSMesa works now"
    else echo "   STILL NO RENDERER. Send the output of check_env below." ; fi
fi

echo "== Full check"
uv run --frozen python -m planet.ablation.check_env
