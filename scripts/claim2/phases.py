"""Decompose the archived formal 20-decision interaction."""
import argparse
import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean

p = argparse.ArgumentParser()
p.add_argument("source", type=Path)
p.add_argument("out", type=Path)
args = p.parse_args()
with (args.source / "paired.csv").open() as f:
    pairs = list(csv.DictReader(f))
keys = {(int(x["seed"]), int(x["env_seed"])) for x in pairs}
if len(pairs) != 30 or keys != {(s,e) for s in range(3) for e in range(9100,9110)}:
    raise ValueError("Expected 30 formal blocks")
rows = []
for pair in pairs:
    s, e = int(pair["seed"]), int(pair["env_seed"])
    block = [json.loads((args.source / f"{s}-{e}-{c}.json").read_text()) for c in "ABCD"]
    if len({(r["onset"], r["prefix"], r["protocol"], r["model_digest"]) for r in block}) != 1:
        raise ValueError(f"Unmatched block {s}, {e}")
    t = block[0]["onset"]
    for c,r in zip("ABCD",block):
        if ((r["seed"], r["env_seed"], r["condition"]) != (s,e,c)
                or len(r["rewards"]) < t+20
                or not isclose(sum(r["rewards"][t:t+20]),float(pair[f"window_{c}"]),abs_tol=1e-8)):
            raise ValueError(f"Condition or rewards mismatch: {s}, {e}, {c}")
    effects = []
    for name, start in [("blackout interval", t), ("recovery interval", t+10)]:
        a,b,c,d = [sum(r["rewards"][start:start+10]) for r in block]
        effect = (c-d)-(a-b)
        effects.append(effect)
        rows.append(dict(seed=s, env_seed=e, phase=name, normal_gap=a-b, blackout_arm_gap=c-d, interaction=effect))
    if not isclose(sum(effects),float(pair["window_interaction"]),abs_tol=1e-8):
        raise ValueError(f"Phase mismatch: {s}, {e}")
args.out.mkdir(exist_ok=True,parents=True)
with (args.out/"phases.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
for phase in ("blackout interval","recovery interval"):
    for seed in (0,1,2,"all"):
        group=[r["interaction"] for r in rows if r["phase"]==phase and (seed=="all" or seed==r["seed"])]
        print(phase, seed, f"{mean(group):+.3f}")
