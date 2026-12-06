"""Run inside the pinned PlaNet repository as python -m planet.memory_eval."""
import argparse
import csv
import hashlib
import json
import math
import time
from collections import deque
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .agent import Agent, configure_torch
from .config import Config
from .env import Env
from .models import preprocess

CONDITIONS = ("A", "B", "C", "D")


def rng_seed(env_seed, step, stream):
    return env_seed * 1000 + step * 3 + stream


@torch.inference_mode()
def evaluate(agent, env, env_seed, condition, onset):
    cfg, model = agent.cfg, agent.model
    env.seed(env_seed)
    frame = env.reset()
    state = torch.zeros(1, cfg.state_size, device=agent.device)
    belief = torch.zeros(1, cfg.belief_size, device=agent.device)
    previous = torch.zeros(1, env.action_dim, device=agent.device)
    history = deque(maxlen=5)
    prefix = hashlib.sha256()
    rewards = []
    for step in range(env.max_steps):
        if step == onset and condition in ("B", "D"):
            state, belief = torch.zeros_like(state), torch.zeros_like(belief)
            for old_step, incoming_action, embedding in history:
                torch.manual_seed(rng_seed(env_seed, old_step, 1))
                state, belief = model.rssm.filter_step(state, incoming_action, belief, embedding)
        if condition in ("C", "D") and onset <= step < onset + 10:
            torch.manual_seed(rng_seed(env_seed, step, 1))
            features = model.rssm.imagine(state, belief, previous[:, None, :])[:, 0]
            state, belief = features.split([cfg.state_size, cfg.belief_size], dim=-1)
        else:
            torch.manual_seed(rng_seed(env_seed, step, 0))
            image = torch.from_numpy(frame).to(agent.device)[None]
            with agent._cnn_autocast():
                embedding = model.encoder(preprocess(image, cfg.bit_depth)).float()
            torch.manual_seed(rng_seed(env_seed, step, 1))
            state, belief = model.rssm.filter_step(state, previous, belief, embedding)
            if step < onset:
                history.append((step, previous, embedding))
        torch.manual_seed(rng_seed(env_seed, step, 2))
        previous = model.planner(state, belief)[None]
        action = previous[0].cpu().numpy()
        if step < onset:
            prefix.update(frame.tobytes())
            prefix.update(action.tobytes())
        frame, reward = env.step(action)
        if step < onset:
            prefix.update(np.float64(reward).tobytes())
        rewards.append(float(reward))
    if not all(math.isfinite(r) for r in rewards):
        raise ValueError("Non-finite rewards")
    return dict(prefix=prefix.hexdigest(), rewards=rewards, window=sum(rewards[onset:onset+20]),
                total=sum(rewards))


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    args.out.mkdir(parents=True, exist_ok=True)
    rows, paired = [], []
    protocol = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for seed in ([0] if args.pilot else range(3)):
        folder = args.models / f"cartpole_swingup_seed{seed}"
        config_bytes = (folder / "config.json").read_bytes()
        cfg = Config(**json.loads(config_bytes))
        if (cfg.domain, cfg.task, cfg.seed, cfg.action_repeat, cfg.episode_steps,
            cfg.horizon, cfg.opt_iters, cfg.candidates, cfg.top_k) != (
            "cartpole", "swingup", seed, 8, 1000, 12, 10, 1000, 100):
            raise ValueError(f"Unexpected configuration in {folder}")
        cfg.device = "cuda"
        device = configure_torch(cfg)
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
        env = Env(cfg.domain, cfg.task, cfg.action_repeat, cfg.episode_steps, 0)
        agent = Agent(cfg, env.action_dim, device)
        weight = folder / "checkpoint.pt"
        identity = hashlib.sha256(config_bytes + weight.read_bytes()).hexdigest()
        checkpoint = torch.load(weight, weights_only=True, map_location="cpu")
        if checkpoint.get("episode") != 1000:
            raise ValueError(f"Expected episode 1000: {weight}")
        agent.model.load_state_dict(checkpoint["model"])
        agent.model.eval()

        # Unscored first rollout for this checkpoint.
        warm_seed = 9099
        warm_onset = int(np.random.default_rng(warm_seed).integers(25, 76))
        warm_env = Env(cfg.domain, cfg.task, cfg.action_repeat, cfg.episode_steps, warm_seed)
        print(f"Unscored warm-up for checkpoint {seed}...", flush=True)
        evaluate(agent, warm_env, warm_seed, "A", warm_onset)
        del warm_env
        for e in ([9099] if args.pilot else range(9100, 9110)):
            onset = int(np.random.default_rng(e).integers(25, 76))
            block = {}
            for c in CONDITIONS:
                key = dict(seed=seed, env_seed=e, condition=c, onset=onset,
                           model_digest=identity, protocol=protocol)
                path = args.out / f"{seed}-{e}-{c}.json"
                if path.exists():
                    row = json.loads(path.read_text())
                    if any(row[k] != v for k, v in key.items()):
                        raise ValueError(f"Changed inputs. Use a new output folder: {path}")
                else:
                    start = time.monotonic()
                    condition_env = Env(cfg.domain, cfg.task, cfg.action_repeat, cfg.episode_steps, e)
                    row = dict(**key, **evaluate(agent, condition_env, e, c, onset), seconds=time.monotonic()-start)
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(row))
                    tmp.replace(path)
                block[c] = row
                rows.append({k:v for k,v in row.items() if k != "rewards"})
                print(path.name, "window", round(row["window"], 2), flush=True)
            if len({r["prefix"] for r in block.values()}) != 1:
                raise ValueError(f"Pre-intervention trajectories differ: {seed}, {e}")
            pair = dict(seed=seed, env_seed=e)
            for metric in ("window", "total"):
                a,b,c,d = (block[k][metric] for k in CONDITIONS)
                for label,value in zip(("A","B","C","D","clean_gap","blackout_gap","interaction"),
                                       (a,b,c,d,a-b,c-d,(c-d)-(a-b))):
                    pair[f"{metric}_{label}"] = value
            paired.append(pair)
    write_csv(args.out/"episodes.csv", rows)
    write_csv(args.out/"paired.csv", paired)
    summaries = []
    for s in sorted({r["seed"] for r in paired}):
        group = [r for r in paired if r["seed"] == s]
        summaries.append(dict(seed=s, **{k:mean(r[k] for r in group) for k in group[0]
                                        if k not in ("seed","env_seed")}))
    write_csv(args.out/"by_seed.csv", summaries)
    print("Complete:", len(rows), "episodes;", len(paired), "matched blocks.")


if __name__ == "__main__":
    main()
