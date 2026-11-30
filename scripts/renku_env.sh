# Shared settings for the RenkuLab scripts. Sourced, not run.
#
# The Python environment (about 5 GB with CUDA torch) goes in /tmp, outside the 10 GB persistent
# disk, so the disk keeps room for results. /tmp is wiped when a session pauses; renku_start.sh
# then rebuilds the environment, which takes a few minutes. Override any of these before sourcing.
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-/tmp/uv-python}"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-/tmp/planet-venv}"
export UV_LINK_MODE=copy
# The Renku image has its own Python (3.13) and venv. Its PYTHONPATH or user site-packages would
# shadow our venv's packages (e.g. a cp313 numpy loaded into our 3.12 interpreter), so drop them.
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
export PYTHONNOUSERSITE=1
export PATH="$HOME/.local/bin:$PATH"
# pip --user may install uv under a different user base (PYTHONUSERBASE), so add that too.
if command -v python3 >/dev/null 2>&1; then
    export PATH="$(python3 -m site --user-base 2>/dev/null)/bin:$PATH"
fi
# The CPU renderer from conda-forge, if renku_setup.sh had to install it: EGL on Mesa's software
# rasterizer (llvmpipe). Mesa >= 25.1 has no OSMesa, and the GPU (a MIG slice) cannot render, so
# EGL is pinned to the Mesa vendor; otherwise glvnd picks the NVIDIA driver and fails.
if [ -d /tmp/mesa/lib ]; then
    export LD_LIBRARY_PATH="/tmp/mesa/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    if [ -f /tmp/mesa/share/glvnd/egl_vendor.d/50_mesa.json ]; then
        export __EGL_VENDOR_LIBRARY_FILENAMES=/tmp/mesa/share/glvnd/egl_vendor.d/50_mesa.json
        export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
    fi
fi
ROOT="${ABLATION_ROOT:-runs/ablation}"
