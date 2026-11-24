"""The finished model's imagination, measured on fresh episodes no training or evaluation used.

    uv run python -m planet.ablation.reward_error --logdir runs/ablation/.../seed0

Plays 5 episodes without exploration noise from new starting states, then measures them with
planet.prediction (see there for every field). Writes reward_error.json in the run folder, with
score_mean added, and reward_error_example.npz with real against imagined frames for a figure.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from ..agent import Agent, configure_torch
from ..config import Config
from ..env import Env
from ..prediction import measure

EPISODES = 5
SEED_OFFSET = 1000  # Starting states no training or evaluation episode used.


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--logdir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    saved = json.loads((args.logdir / "config.json").read_text())
    cfg = Config(**{**saved, "device": args.device})
    device = configure_torch(cfg)
    env = Env(cfg.domain, cfg.task, cfg.action_repeat, cfg.episode_steps, cfg.seed + SEED_OFFSET)
    agent = Agent(cfg, env.action_dim, device)
    agent.model.load_state_dict(torch.load(args.logdir / "checkpoint.pt", map_location=device)["model"])
    episodes = [agent.run_episode(env, 0.0) for _ in range(EPISODES)]
    result, example = measure(agent, episodes)
    result["score_mean"] = float(np.mean([episode.score for episode in episodes]))
    np.savez_compressed(args.logdir / "reward_error_example.npz", **example)
    temporary = args.logdir / "reward_error.tmp"
    temporary.write_text(json.dumps(result, indent=2))
    os.replace(temporary, args.logdir / "reward_error.json")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
