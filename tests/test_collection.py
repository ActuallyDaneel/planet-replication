"""Random collection must replace planned training episodes but leave test episodes alone."""
from planet import collection_study
from planet.agent import Agent
from planet.config import Config, smoke_config
from planet.train import train


def test_random_collection_fires_during_training(tmp_path, monkeypatch):
    monkeypatch.setattr(Agent, "run_episode", Agent.run_episode)  # restores the original afterwards
    collection_study.counts["random"] = 0
    collection_study.install_random_collection()
    cfg = smoke_config(Config(device="cpu", replay_device="cpu", jit=False, logdir=str(tmp_path / "run")))
    train(cfg)
    assert collection_study.counts["random"] > 0
    assert (tmp_path / "run" / "final_eval.json").exists()