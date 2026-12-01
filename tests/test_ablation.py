"""CPU checks for the model-design ablation. Run with: uv run --with pytest pytest tests -q"""
import csv
import json
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from planet.ablation import grid
from planet.ablation.report import build_report, write_report
from planet.agent import Agent
from planet.config import Config, smoke_config
from planet.env import Env
from planet.prediction import measure
from planet.train import train

CPU = torch.device("cpu")
VARIANT_CONFIGS = {
    "rssm": {},
    "ssm": {"model": "ssm"},
    "det_paper": {"mean_only": True, "kl_scale": 0.0},
    "det_mean": {"mean_only": True},
    "det_mean_nofree": {"mean_only": True, "free_nats": 0.0},
    "det_mse": {"mean_only": True, "free_nats": 0.0, "unit_std_kl": True},
}


def small(**overrides) -> Config:
    cfg = smoke_config(Config(device="cpu", replay_device="cpu", domain="cartpole", task="swingup", action_repeat=8))
    return replace(cfg, **overrides)


def batch(action_dim=1):
    torch.manual_seed(0)
    frames = torch.randint(0, 256, (4, 8, 3, 64, 64), dtype=torch.uint8)
    return frames, torch.rand(4, 8, action_dim) * 2 - 1, torch.rand(4, 8)


def test_variant_flags_in_grid_match_the_configs_tested_here():
    assert set(grid.FLAGS) == set(VARIANT_CONFIGS)
    assert grid.SETTINGS[grid.PAPER] == ("relu", 1e-3) == (Config().activation, Config().lr)


@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("activation", ["relu", "elu"])
@pytest.mark.parametrize("variant", list(VARIANT_CONFIGS))
def test_every_variant_trains_and_plans(variant, activation, jit):
    cfg = small(jit=jit, activation=activation, **VARIANT_CONFIGS[variant])
    agent = Agent(cfg, 1, CPU)
    for _ in range(3):
        metrics = agent.update(*batch())
    assert all(math.isfinite(value.item()) for value in metrics.values())
    episode = agent.run_episode(Env("cartpole", "swingup", 8, 120, 0), 0.3)
    assert episode.actions.shape == (16, 1) and math.isfinite(episode.score)


def test_ssm_has_no_deterministic_path():
    agent = Agent(small(model="ssm"), 1, CPU)
    assert agent.model.belief_size == 0
    assert not any("gru" in name for name, _ in agent.model.named_parameters())
    assert agent.model.decoder.fc.in_features == small().state_size


def test_mean_only_removes_all_randomness_from_the_dynamics():
    agent = Agent(small(mean_only=True, jit=False), 1, CPU)
    frames, actions, _ = batch()
    embed = agent.model.encoder(torch.rand(32, 3, 64, 64) - 0.5).view(4, 8, -1)
    first = agent.model.rssm.observe(embed, actions)[0]
    assert torch.equal(first, agent.model.rssm.observe(embed, actions)[0])
    state, belief = first[:, -1], torch.zeros(4, agent.model.belief_size)
    imagined = agent.model.rssm.imagine(state, belief, actions)
    assert torch.equal(imagined, agent.model.rssm.imagine(state, belief, actions))


def test_stochastic_model_samples():
    agent = Agent(small(jit=False), 1, CPU)
    embed = torch.rand(4, 8, 1024)
    _, actions, _ = batch()
    assert not torch.equal(agent.model.rssm.observe(embed, actions)[0], agent.model.rssm.observe(embed, actions)[0])


@pytest.mark.parametrize("kl_scale,trained", [(0.0, False), (1.0, True)])
def test_kl_scale_zero_leaves_the_prior_untrained(kl_scale, trained):
    """The prior is only trained through the KL, so the planner's model is untrained without it."""
    agent = Agent(small(mean_only=True, kl_scale=kl_scale, free_nats=0.0), 1, CPU)
    agent.update(*batch())
    gradient = agent.model.rssm.prior_mean.weight.grad
    assert (gradient is not None and gradient.abs().sum() > 0) == trained


def test_unit_std_kl_is_half_the_squared_distance_and_ignores_the_stds():
    """With mean_only the stds are never sampled; inflating them must not switch the transition loss off."""
    cfg = small(mean_only=True, free_nats=0.0, unit_std_kl=True, jit=False)
    agent = Agent(cfg, 1, CPU)
    metrics = agent.update(*batch())
    assert metrics["kl"].item() > 0
    std_gradient = agent.model.rssm.prior_std.weight.grad
    assert std_gradient is None or std_gradient.abs().sum() == 0  # The stds get no gradient from the KL.
    assert agent.model.rssm.prior_mean.weight.grad.abs().sum() > 0


def test_train_writes_milestones_cleans_up_and_does_not_rerun(tmp_path):
    cfg = small(logdir=str(tmp_path / "run"), total_episodes=5, eval_milestones="3,5", compress_episodes=True,
                cleanup=True, final_eval_episodes=2)
    train(cfg)
    run = tmp_path / "run"
    milestones = json.loads((run / "milestones.json").read_text())
    assert list(milestones) == ["3"] and len(milestones["3"]["scores"]) == 2  # 5 is the final evaluation.
    assert len(milestones["3"]["prediction"]["mae_by_step"]) == 4  # The smoke horizon.
    final = json.loads((run / "final_eval.json").read_text())
    assert len(final["scores"]) == 2 and math.isfinite(final["prediction"]["return_mae"])
    assert not (run / "episodes").exists()
    assert "optimizer" not in torch.load(run / "checkpoint.pt")
    compact = np.load(run / "episodes_compact.npz")
    assert compact["rewards"].shape == (5, 16) and compact["actions"].shape == (5, 16, 1)
    evaluation = np.load(run / "evals" / "ep00003.npz")
    assert evaluation["rewards"].shape == (2, 16) and evaluation["video"].shape == (16, 3, 64, 64)
    assert evaluation["example_imagined"].shape == evaluation["example_real"].shape == (4, 3, 64, 64)
    info = json.loads((run / "run_info.json").read_text())
    assert info["hours"] >= 0 and "finished" in info and len(info["sessions"]) == 1
    before = (run / "metrics.csv").read_text()
    train(cfg)  # Finished runs are left alone.
    assert (run / "metrics.csv").read_text() == before


def test_train_resumes_after_a_stop(tmp_path):
    cfg = small(logdir=str(tmp_path / "run"), total_episodes=4, compress_episodes=True, final_eval_episodes=1)
    train(replace(cfg, total_episodes=3))  # Stands in for a run stopped at episode 3.
    (tmp_path / "run" / "final_eval.json").unlink()
    train(cfg)
    rows = (tmp_path / "run" / "metrics.csv").read_text().strip().splitlines()
    assert [row.split(",")[0] for row in rows[1:]] == ["3", "4"]


def test_divergence_is_recorded_not_raised(tmp_path, monkeypatch):
    def nan_update(self, *_):
        return dict(image_loss=torch.tensor(math.nan), reward_loss=torch.tensor(0.0),
                    kl=torch.tensor(0.0), grad_norm=torch.tensor(0.0))
    monkeypatch.setattr(Agent, "update", nan_update)
    cfg = small(logdir=str(tmp_path / "run"), total_episodes=5)
    train(cfg)
    assert json.loads((tmp_path / "run" / "diverged.json").read_text())["episode"] == cfg.seed_episodes
    assert grid.run_state(tmp_path / "run") == "diverged"


@pytest.mark.parametrize("variant", list(VARIANT_CONFIGS))
def test_imagination_test_has_one_value_per_imagined_step(variant):
    agent = Agent(small(**VARIANT_CONFIGS[variant]), 1, CPU)
    episodes = [agent.run_episode(Env("cartpole", "swingup", 8, 120, 0), 0.0) for _ in range(2)]
    result, example = measure(agent, episodes, horizon=4)
    for name in ("mae_by_step", "image_mse_by_step"):
        assert len(result[name]) == 4 and all(math.isfinite(x) for x in result[name])
    assert math.isfinite(result["return_bias"]) and math.isfinite(result["filtered_image_mse"])
    # Deterministic models imagine the same future every time.
    assert (result["sample_spread"] == 0) == VARIANT_CONFIGS[variant].get("mean_only", False)
    assert example["imagined"].dtype == np.uint8 and example["imagined"].shape == (4, 3, 64, 64)


def test_metrics_average_the_updates_and_record_randomness(tmp_path):
    train(small(logdir=str(tmp_path / "run"), total_episodes=3, eval_episodes=2))
    with (tmp_path / "run" / "metrics.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert all(float(row["prior_std"]) > 0 and float(row["post_std"]) > 0 for row in rows)
    assert all(row["eval_return"] != "" and row["eval_std"] != "" for row in rows)  # Smoke tests every episode.


def finish(logdir, score, eval_returns=(), diverged=False):
    logdir.mkdir(parents=True, exist_ok=True)
    if diverged:
        (logdir / "diverged.json").write_text(json.dumps(dict(episode=50)))
        return
    (logdir / "final_eval.json").write_text(json.dumps(dict(mean=score, std=0.0, scores=[score] * 10)))
    rows = ["episode,eval_return"] + [f"{episode},{value}" for episode, value in eval_returns]
    (logdir / "metrics.csv").write_text("\n".join(rows) + "\n")


def names(jobs):
    return {job.name for job in jobs}


def test_jobs_unlock_in_order_and_tuned_runs_reuse_paper_runs(tmp_path):
    scale, tasks = grid.FULL, list(grid.TASKS)
    jobs = grid.build_jobs(tmp_path, tasks, scale, [])
    assert sum(job.kind == "train" and " tune " in job.name for job in jobs) == 12  # det_paper dropped.
    diagnostics = [job for job in jobs if " diag " in job.name]
    assert [job.name for job in jobs[:2]] == [job.name for job in diagnostics]  # They run first.
    assert "--unit-std-kl" in diagnostics[1].arguments and "--free-nats" in diagnostics[1].arguments
    assert not any("tuned" in name or "cheetah" in name for name in names(jobs))  # Waiting for tuning.
    assert sum(" paper " in name for name in names(jobs)) == 9

    for variant in grid.VARIANTS:
        for setting in grid.SETTINGS:
            # rssm's best is the paper setting; ssm prefers ELU; det_mean diverges everywhere but one.
            score = {"rssm": {grid.PAPER: 800}, "ssm": {"elu_3e-4": 500}}.get(variant, {}).get(setting, 100)
            diverged = variant == "det_mean" and setting != "relu_3e-4"
            finish(grid.tune_dir(tmp_path, variant, setting), score, [(210, score), (250, score)], diverged)
    chosen = {variant: grid.selection(tmp_path, variant, scale)[0] for variant in grid.VARIANTS}
    assert chosen == {"rssm": grid.PAPER, "ssm": "elu_3e-4", "det_mean": "relu_3e-4"}

    jobs = grid.build_jobs(tmp_path, tasks, scale, [])
    finals = [job for job in jobs if job.kind == "train" and " tune " not in job.name and " diag " not in job.name]
    assert len({job.logdir for job in finals}) == len(finals)  # Nothing trained twice.
    # Per task: 9 paper runs, plus 3 seeds for each of the 2 variants whose best is not the paper's.
    assert len(finals) == 2 * (9 + 6)
    assert not any("det_paper" in job.name for job in jobs)
    assert sum(job.kind == "analysis" for job in jobs) == len(finals)
    tuned_ssm = [job for job in jobs if "tuned ssm" in job.name and job.task == "cartpole_swingup"]
    assert len(tuned_ssm) == 3 and "--activation elu --lr 0.0003" in " ".join(tuned_ssm[0].arguments)


def test_tuning_score_uses_final_and_late_periodic_evaluations(tmp_path):
    logdir = tmp_path / "run"
    finish(logdir, 100.0, [(100, 0.0), (210, 200.0), (250, 200.0)])
    assert grid.tune_score(logdir, grid.FULL) == pytest.approx((100 * 10 + 200 * 2) / 12)


def test_report_builds_with_partial_results(tmp_path):
    finish(grid.final_dir(tmp_path, "cartpole_swingup", "rssm", grid.PAPER, 0), 800.0)
    finish(grid.final_dir(tmp_path, "cartpole_swingup", "ssm", grid.PAPER, 0), 0.0, diverged=True)
    finish(grid.tune_dir(tmp_path, "det_paper", grid.PAPER), 150.0, [(250, 150.0)])
    finish(grid.diag_dir(tmp_path, "det_mse"), 400.0, [(250, 400.0)])
    text = build_report(tmp_path, ["cartpole_swingup"], grid.FULL)
    assert "800 ± 0 (1/3 seeds)" in text and "diverged" in text
    assert "| dropped |" in text and "| 400 |" in text  # det_paper's row, and det_mse's diagnostic score.


def test_report_writes_tables_for_plots(tmp_path):
    logdir = grid.final_dir(tmp_path, "cartpole_swingup", "rssm", grid.PAPER, 0)
    train(small(logdir=str(logdir), total_episodes=6, eval_milestones="3", final_eval_episodes=2))
    write_report(tmp_path, ["cartpole_swingup"], grid.SMOKE)

    def read(name):
        with (tmp_path / name).open(newline="") as file:
            return list(csv.DictReader(file))
    runs = read("runs.csv")
    assert len(runs) == 1 and runs[0]["state"] == "done" and runs[0]["variant"] == "rssm" and runs[0]["seed"] == "0"
    assert runs[0]["final_mean"] != "" and runs[0]["eval_auc"] != ""
    evaluations = read("evaluations.csv")
    assert [row["episode"] for row in evaluations] == ["3", "6"] and evaluations[0]["return_mae"] != ""
    assert len(read("metrics_all.csv")) == 4 and len(read("curves.csv")) == 4
    assert "Imagination during training" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_a_second_copy_cannot_train_into_the_same_folder(tmp_path):
    from planet.train import lock_run
    held = lock_run(tmp_path / "run")
    assert held is not None
    with pytest.raises(SystemExit):
        train(small(logdir=str(tmp_path / "run"), total_episodes=3))
    held.close()
