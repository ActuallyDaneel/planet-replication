#!/usr/bin/env bash
# Starts or resumes the ablation in the background, so it survives closing the browser tab.
#     bash scripts/renku_start.sh 3        3 runs in parallel (use the pilot's recommendation)
# After a session pause, run the same line again: it rebuilds the environment if /tmp was wiped
# and resumes every run from its checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/renku_env.sh
WORKERS="${1:-3}"
mkdir -p "$ROOT"

if [ -f "$ROOT/runner.pid" ] && kill -0 "$(cat "$ROOT/runner.pid")" 2>/dev/null; then
    echo "Already running (pid $(cat "$ROOT/runner.pid")). Progress: $ROOT/status.md"
    exit 0
fi
if [ ! -x "$UV_PROJECT_ENVIRONMENT/bin/python" ]; then
    echo "Environment missing (session was paused?), rebuilding it first"
    bash scripts/renku_setup.sh
fi

nohup setsid uv run --frozen python -m planet.ablation --root "$ROOT" --workers "$WORKERS" \
    >> "$ROOT/nohup.out" 2>&1 < /dev/null &
sleep 30
echo "Started. Last runner lines:"
tail -n 5 "$ROOT/runner.log"
echo
echo "Watch:   cat $ROOT/status.md      tail -f $ROOT/runner.log"
echo "Stop:    touch $ROOT/STOP         (each run saves; rerun this script to resume)"
echo "Workers: echo 5 > $ROOT/WORKERS   (takes effect as runs finish)"
