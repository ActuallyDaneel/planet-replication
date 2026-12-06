"""Random-collection ablation (paper Fig. 5): collect training episodes with random actions
instead of the planner. Everything else (model, updates, evaluation) is unchanged.

Run:  uv run python -m planet.collection_study --random-collection --domain cartpole --task swingup ...
Without --random-collection it is the normal planned run.
"""
from pathlib import Path

from planet.agent import Agent, random_episode
from planet.config import parse_config
from planet.train import train

counts = {"random": 0}


def install_random_collection():
    original = Agent.run_episode

    def run_episode(self, env, noise=0.0, *rest, **kwargs):
        # Training episodes use exploration noise > 0 (0.3). Test episodes use 0, so they still plan.
        if noise and noise > 0:
            counts["random"] += 1
            return random_episode(env)
        return original(self, env, noise, *rest, **kwargs)

    Agent.run_episode = run_episode


if __name__ == "__main__":
    cfg, args = parse_config("PlaNet with random data collection.",
                             random_collection="Collect training episodes with random actions.")
    if args.random_collection:
        install_random_collection()
        Path(cfg.logdir).mkdir(parents=True, exist_ok=True)
        (Path(cfg.logdir) / "collection.txt").write_text("random\n")
    train(cfg)
    if args.random_collection:
        print(f"Random training episodes collected: {counts['random']}")
        if counts["random"] == 0:
            raise SystemExit("ERROR: the patch never fired, so this was a normal planned run.")
