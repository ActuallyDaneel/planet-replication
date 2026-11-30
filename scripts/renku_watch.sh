#!/usr/bin/env bash
# Shows the ablation's progress and the machine's load, refreshed every minute. Read-only:
# Ctrl+C or closing the tab stops only this display, never the experiment.
#     bash scripts/renku_watch.sh          refresh every 60 s
#     bash scripts/renku_watch.sh 300      refresh every 5 minutes
#     bash scripts/renku_watch.sh once     print once and exit
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/renku_env.sh
INTERVAL="${1:-60}"

show() {
    echo "== $(date '+%Y-%m-%d %H:%M:%S')   (refresh: ${INTERVAL}, Ctrl+C stops only this view)"
    if [ -f "$ROOT/runner.pid" ] && kill -0 "$(cat "$ROOT/runner.pid")" 2>/dev/null; then
        echo "Runner: RUNNING (pid $(cat "$ROOT/runner.pid"))"
    else
        echo "Runner: NOT RUNNING. Resume with: bash scripts/renku_start.sh <workers>"
    fi
    echo

    # Per-run progress from status.md (which runs are going) and each run's metrics.csv (returns, speed).
    python3 - "$ROOT" <<'EOF'
import csv, re, sys
from pathlib import Path

root = Path(sys.argv[1])
status = root / "status.md"
if not status.exists():
    print("No status.md yet (the runner writes it every minute).")
    sys.exit()
text = status.read_text()
for line in text.splitlines():
    if line.startswith(("Jobs:", "Episodes left", "Runner up")):
        print(line)
print()

def logdir(name):
    parts = name.split()
    if parts[1] == "tune":  # <task> tune <variant> <setting>
        return root / parts[0] / "tune" / parts[2] / parts[3]
    if len(parts) == 5:     # <task> <condition> <variant> <setting> <seed>
        return root / parts[0] / "final" / parts[2] / parts[3] / parts[4]
    return None

def last(rows, key):
    for row in reversed(rows):
        if row.get(key):
            return float(row[key])
    return None

total_rate = 0.0
print(f"{'Run':48s} {'Episodes':>9s} {'Train ret':>9s} {'Eval ret':>9s} {'Ep/h':>6s} {'Left':>7s}")
for match in re.finditer(r"^\| (.+?) \| (\d+)/(\d+) \|", text, re.M):
    name, done, total = match.group(1), int(match.group(2)), int(match.group(3))
    path = logdir(name)
    rows = []
    if path and (path / "metrics.csv").exists():
        with (path / "metrics.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
    train, evaluation, rate = last(rows, "train_return"), last(rows, "eval_return"), None
    window = [row for row in rows if row.get("elapsed_hours")][-10:]
    if len(window) >= 2:
        hours = float(window[-1]["elapsed_hours"]) - float(window[0]["elapsed_hours"])
        if hours > 0:
            rate = (int(window[-1]["episode"]) - int(window[0]["episode"])) / hours
            total_rate += rate
    left = f"{(total - done) / rate:.1f} h" if rate else "?"
    fmt = lambda value, spec: format(value, spec) if value is not None else "-"
    print(f"{name[:48]:48s} {f'{done}/{total}':>9s} {fmt(train, '9.1f'):>9s} {fmt(evaluation, '9.1f'):>9s} "
          f"{fmt(rate, '6.0f'):>6s} {left:>7s}")

match = re.search(r"Episodes left to train: (.*)", text)
if match and total_rate:
    print()
    for item in match.group(1).split(", "):
        task, _, count = item.rpartition(" ")
        if count.isdigit():
            print(f"{task}: {int(count)} listed episodes left, about {int(count) / total_rate:.0f} h at "
                  f"{total_rate:.0f} episodes/h (tuned runs are added later, so this is a lower bound)")
EOF

    echo
    echo "== Machine"
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null \
            | sed 's/^/   GPU: /'
    fi
    read -r load1 load5 _ < /proc/loadavg
    echo "   CPU load: $load1 (1 min), $load5 (5 min) on $(nproc) CPUs"
    command -v free >/dev/null && free -h | awk '/^Mem:/ {print "   RAM: " $3 " used of " $2 ", " $7 " available"}'
    df -h "$ROOT" | awk 'NR==2 {print "   Disk: " $4 " free of " $2}'
    echo
    echo "== Last runner events"
    tail -n 4 "$ROOT/runner.log" 2>/dev/null | sed 's/^/   /'
    if grep -qE "FAILED|GAVE UP|LOW DISK" "$ROOT/runner.log" 2>/dev/null; then
        echo "   Problems so far: $(grep -cE "FAILED|GAVE UP|LOW DISK" "$ROOT/runner.log")," \
             "see: grep -E 'FAILED|GAVE UP|LOW DISK' $ROOT/runner.log"
    fi
}

if [ "$INTERVAL" = "once" ]; then
    show
    exit 0
fi
while true; do
    output="$(show 2>&1)"
    clear
    echo "$output"
    sleep "$INTERVAL"
done
