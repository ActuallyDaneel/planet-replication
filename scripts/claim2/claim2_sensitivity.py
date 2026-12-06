"""Summarise Claim 2 sensitivity to individual checkpoints and matched starts."""
import argparse
import csv
from pathlib import Path
from statistics import mean, median

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("paired_csv", type=Path)
args = parser.parse_args()
with args.paired_csv.open(newline="") as stream:
    rows = list(csv.DictReader(stream))

effects = {}
for row in rows:
    key = int(row["seed"]), int(row["env_seed"])
    if key in effects:
        raise ValueError(f"Duplicate matched block: {key}")
    a, b, c, d = (float(row[f"window_{cond}"]) for cond in "ABCD")
    effects[key] = (c - d) - (a - b)

expected = {(s, e) for s in range(3) for e in range(9100, 9110)}
if effects.keys() != expected:
    raise ValueError("Expected the 30 formal checkpoint-by-start blocks.")

print(f"Mean {mean(effects.values()):+.2f}; median {median(effects.values()):+.2f}")
for axis, label in enumerate(["checkpoint", "environment seed"]):
    for value in sorted({key[axis] for key in effects}):
        retained = [effect for key, effect in effects.items() if key[axis] != value]
        print(f"Omit {label} {value}: {mean(retained):+.2f} ({len(retained)} blocks)")
