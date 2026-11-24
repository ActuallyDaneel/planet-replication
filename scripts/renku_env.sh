# Shared settings for the RenkuLab scripts. Sourced, not run.
#
# The Python environment (about 5 GB with CUDA torch) goes in /tmp, outside the 10 GB persistent
# disk, so the disk keeps room for results. /tmp is wiped when a session pauses; renku_start.sh
# then rebuilds the environment, which takes a few minutes. Override any of these before sourcing.
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-/tmp/uv-python}"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-/tmp/planet-venv}"
export UV_LINK_MODE=copy
export PATH="$HOME/.local/bin:$PATH"
# The CPU renderer from conda-forge, if renku_setup.sh had to install it.
if [ -d /tmp/mesa/lib ]; then
    export LD_LIBRARY_PATH="/tmp/mesa/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
ROOT="${ABLATION_ROOT:-runs/ablation}"
