# PlaNet replication: cheetah-run

A PyTorch port of [PlaNet](https://arxiv.org/abs/1811.04551) (Hafner et al., 2019), optimized for a single
RTX 4080 Super on native Windows. The [official code](https://github.com/google-research/planet) uses
TensorFlow 1.x and CUDA 10, which cannot run on RTX 40-series cards, so this is a port and not a patched copy.

**Target:** the paper reports **662** on cheetah-run after 1,000 episodes (mean of 5 seeds, 10 trajectories each).
One seed can land well away from that number.

> **Running the model-design ablation on a GPU machine?** Start at
> [Running the ablation: step by step](#running-the-ablation-step-by-step). You don't need anything else in this file.

## Running the ablation: step by step

This guide runs the whole model-design experiment (what it tests is in
[Model-design ablation](#model-design-ablation-extension)). It's written for RenkuLab, but works the same on any Linux
machine with an NVIDIA GPU. You only type the commands below; everything else is automatic. Every command is run in a
terminal **from the repository folder**.

### What you need

- A Linux session with **one NVIDIA GPU with at least 12 GB of memory**. On RenkuLab, pick a resource class with a
  GPU when you start the session.
- **30 GB of disk** for the repository folder. The whole experiment writes about 12 GB, and the test run below writes
  about 3 GB before you delete it.
- About **1 hour of your time** for setup and testing. Then the experiment runs by itself for several days.

### Step 1: get the code (2 minutes)

```bash
git clone https://github.com/swierlik/planet-replication.git
cd planet-replication
```

### Step 2: install and check the machine (about 10 minutes)

```bash
bash scripts/renku_setup.sh
```

This installs Python and every library, finds a way to render the simulator's images on this machine, then trains
each model for a few seconds as a check.

**It must end with `All checks passed.`** If it doesn't, stop here and send the whole output to the team. The
installed environment lives in `/tmp`, so it doesn't use your disk, and is rebuilt automatically if it disappears.

### Step 3: load the settings in this terminal (every new terminal)

```bash
source scripts/renku_env.sh
```

Run this once in **every new terminal** before the `uv run` commands below; otherwise `uv` is not found or reinstalls
everything. The two `bash scripts/...` commands do it for themselves.

### Step 4: test the whole pipeline at tiny size (about 7 minutes)

```bash
uv run --frozen python -m planet.ablation --smoke --root runs/ablation_smoke --workers 4
```

This runs the **entire experiment in miniature**: every job (every model, tuning, diagnostics, both conditions,
both tasks, the analyses and the report), each a few seconds long. It took 7 minutes on an RTX 3060.

**Check:** the last line must say `FINISHED. N of N jobs done.`, with the same number twice (about 100). If any line says `FAILED`, send
`runs/ablation_smoke/runner.log` to the team. Optionally look at `runs/ablation_smoke/report.md` to see what the final
report will look like (the numbers are meaningless at this size).

Then delete the test, which frees about 3 GB:

```bash
rm -rf runs/ablation_smoke
```

### Step 5: measure this GPU's speed (about 30 minutes)

```bash
uv run --frozen python -m planet.ablation.pilot
```

This trains real-size runs with 1, then 2, then 3 running at the same time, for 8 minutes each, and prints a line like
`Best: --workers 3, 150 cartpole episodes per hour.` and a projected duration. **Note the number after `--workers`.**
If it shows a run `CRASHED`, send the output to the team.

### Step 6: start the real experiment (1 minute)

Use the number from step 5 (3 if you skipped it):

```bash
bash scripts/renku_start.sh 3
```

It starts in the background, so **closing the browser tab or terminal does not stop it**. After about 30 seconds it
prints the first lines of `runner.log`, which should include `START cartpole_swingup tune ...` lines.

### Step 7: check it's healthy before you leave (15 minutes and 1 hour after starting)

```bash
cat runs/ablation/status.md
```

You should see 3 (or your number of) runs under "Running", with the episode counts growing between checks, and enough
free disk. Also check for problems:

```bash
grep -E "FAILED|LOW DISK" runs/ablation/runner.log
```

No output means no problems. One `FAILED` that is retried is fine; `GAVE UP` is not.

### The one thing that can stop it: the session pausing

RenkuLab may **pause a session after a while without anyone using the browser tab** (35 minutes by default), which
stops the experiment. Nothing is lost: every run saves every 10 episodes. **Check the session settings** for a longer
idle time or "never pause" and use it if there is one. Otherwise, check on the session as often as you can.

**After a pause, or any time you're unsure whether it's still running,** reopen the session and run the start command
again. It says `Already running` if it is, and otherwise resumes every run from its last save (rebuilding the
environment first if needed, a few minutes):

```bash
bash scripts/renku_start.sh 3
```

### While it runs

| To                                  | Run                                                                        |
| ----------------------------------- | -------------------------------------------------------------------------- |
| See progress                        | `cat runs/ablation/status.md`                                              |
| See results so far                  | `cat runs/ablation/report.md` (updated after every finished run)           |
| See the event log                   | `tail -n 30 runs/ablation/runner.log`                                      |
| Stop cleanly (e.g. to free the GPU) | `touch runs/ablation/STOP`, then wait up to 3 minutes. Resume with step 6. |
| Change how many run at once         | `echo 2 > runs/ablation/WORKERS` (takes effect as runs finish)             |

Rules the runner follows on its own:

- **Crashes:** it retries a crashed run up to 3 times from its last save, and restarts a run whose log stops moving
  for 30 minutes.
- **Divergence:** a run whose numbers blow up (NaN) is recorded as "diverged". That is a real result and is not retried.
- **Disk:** below 2 GB of free disk it starts no new runs, and carries on by itself once there is room again.

### Order and duration

It works through the jobs in this order, so stopping early still leaves complete results:

1. 2 diagnostic runs on cartpole (why the deterministic model fails; see [findings.md](findings.md)), then the
   12 tuning runs.
2. Cartpole finals, seed 0 of every model in both conditions, then seed 1, then seed 2.
3. Cheetah, which takes the longest and comes last.

At an RTX 3060's speed, the cartpole part takes about 7 days; a faster GPU running 3 at once needs much less. The
pilot in step 5 prints the projection for your GPU. There's no need to wait for cheetah: stopping any time after the
cartpole seeds you need have finished is fine.

### Sending the results back

Pack everything except the large files (weights and stored episodes):

```bash
tar czf ablation_results.tar.gz --exclude='*.pt' --exclude='episodes' runs/ablation
```

Download `ablation_results.tar.gz` from the session's file browser (right-click, Download) and share it with the team.
It's small, a few hundred MB at most. Leave `runs/ablation` itself in place: the weights and episodes let the runs be
extended or re-analysed later.

## Running it

Check the GPU path and measure this machine's speed (about a minute in total):

```bash
uv run python -m planet.train --smoke --logdir runs/smoke
```

```bash
uv run python -m planet.benchmark
```

Train:

```bash
uv run python -m planet.train
```

- **Stopping:** press Ctrl+C whenever you need the GPU back. It finishes the current episode (under 30 seconds), saves
  and exits, and the same command resumes from there. A second Ctrl+C or closing the window stops at once and resumes
  from the last periodic checkpoint, losing at most 10 episodes.
- **Output:** `runs/cheetah_run/` holds `metrics.csv`, `checkpoint.pt`, `episodes/` and, at the end, `final_eval.json`.
- **Sleep:** turn off Windows sleep for the duration, because it pauses the run.
- **Options:** every value in `planet/config.py` is a flag, such as `--seed 1 --logdir runs/seed1`.

## Trained models

Six trained models are attached to the `models` release, not committed: cheetah-run and cartpole-swingup, seeds 0-2,
each trained for 1,000 episodes. The zip is 119 MB. Download it and unzip at the project root:

```bash
gh release download models --repo ActuallyDaneel/planet-replication --pattern planet_models.zip
```

```bash
unzip planet_models.zip
```

This gives `models/<task>_seed<N>/`, each with `checkpoint.pt` (weights only, 21 MB, no optimizer state),
`config.json`, `metrics.csv` and `final_eval.json`. Score one at the paper's planner setting over 30 episodes:

```bash
uv run python -m planet.study.evaluate --task cheetah_run --condition screen --logdir models/cheetah_run_seed0 --model seed0 --results check.jsonl
```

Loading one in Python:

```python
import json, torch
from planet.agent import Agent, configure_torch
from planet.config import Config
from planet.env import Env

folder = "models/cheetah_run_seed0"
cfg = Config(**json.load(open(f"{folder}/config.json")))
device = configure_torch(cfg)
env = Env(cfg.domain, cfg.task, cfg.action_repeat, cfg.episode_steps, 0)
agent = Agent(cfg, env.action_dim, device)
agent.model.load_state_dict(torch.load(f"{folder}/checkpoint.pt", map_location=device)["model"])
print(agent.run_episode(env, 0.0).score)
```

These checkpoints cannot resume training, because the optimizer state is left out. To rerun the study's evaluations
on them, copy each `checkpoint.pt` into the matching run folder under `runs/`. Cheetah seed 0 goes in
`runs/cheetah_run`, and the others go in `runs/study/<task>/seed<N>`.

## Runtime estimate

**About 5 hours for 1,000 episodes, with the GPU otherwise idle.** The benchmark projects 4.7 hours; the rest is an
allowance for saving episodes and sustained load, which a one-minute benchmark does not capture. The actual run took
5.3 hours, with other programs sharing the CPU. The paper took 10 to 20 hours on a V100.

Measured with `planet.benchmark` on this RTX 4080 Super:

| Work                     | Count   | Cost each | Total  |
| ------------------------ | ------- | --------- | ------ |
| Model updates            | 99,500  | 104.6 ms  | 2.9 h  |
| Planning, train and eval | 276,250 | 21.8 ms   | 1.7 h  |
| Physics and rendering    | 276,250 | 1.64 ms   | 0.13 h |

| Variant               | Update   | Plan step | Projected total |
| --------------------- | -------- | --------- | --------------- |
| Plain Python          | 110.0 ms | 32.6 ms   | 5.7 h           |
| TorchScript (default) | 104.6 ms | 21.8 ms   | 4.7 h           |
| TorchScript + `--amp` | 89.5 ms  | 21.8 ms   | 4.3 h           |

The same code on the CPU alone measured about 115 hours, so the GPU is required.

The benchmark reported 9.8 GiB of peak VRAM reserved, including the 3.1 GB replay. That figure spans all three
variants, so a single run may reserve less. Disk use is about 3 GB and RAM use is modest. If another program is using
the GPU, expect the run to slow down. If the replay does not fit in VRAM, it automatically moves to RAM.

## Optimizations

None of these change the algorithm's hyperparameters.

| Change                                               | Why it helps                                                                         |
| ---------------------------------------------------- | ------------------------------------------------------------------------------------ |
| Replay stored in VRAM                                | Sampling no longer copies 30 MB from CPU to GPU on every update                      |
| TorchScript RSSM and CEM loops                       | Measured on GPU: planning 33% faster, updates 5% faster, about 1 hour saved in total |
| No `torch.distributions` objects                     | Closed-form KL and sampling avoid constructing objects in the hot loops              |
| Reward head batched over the whole rollout           | One call per CEM iteration instead of one per horizon step                           |
| Fused Adam, `cudnn.benchmark`, deferred metric reads | Faster optimizer step and no forced GPU sync on each update                          |
| One CPU math thread when using CUDA                  | Stops idle math threads competing with MuJoCo                                        |

`--amp` runs the CNNs in bfloat16 and saves about 0.4 hours (8%). It is off by default because it is not in the paper
and its effect on results is untested, which is not worth risking for that saving.

## Choices where the sources differ

The official repository produced the published results, so it is the default where it disagrees with the paper's text.

| Setting            | Paper text     | Official code (used) | Flag                                |
| ------------------ | -------------- | -------------------- | ----------------------------------- |
| Reward head        | 2 layers × 200 | 3 layers × 300       | `--reward-layers`, `--reward-units` |
| Reward loss scale  | Not stated     | 10                   | `--reward-scale`                    |
| RSSM hidden layers | 2 × 200        | 1 × 200              | None                                |

Known remaining differences from the original:

- MuJoCo and `dm_control` are much newer, so task physics may differ slightly.
- Replay chunks are sampled uniformly, as in the paper's Algorithm 1. The official `recent_loader` is close to
  uniform at one new episode per collection, so this is unlikely to matter.
- PyTorch's `GRUCell` is initialized differently from TensorFlow's `GRUBlockCell`.

Latent overshooting is left out, as the paper's Appendix A says it was not necessary.

## Verification status

Tested on CPU: 11 unit tests (`uv run --with pytest python -m pytest tests -q`), an end-to-end run, and stop and resume.
Tested on GPU: a small end-to-end run, the full-settings benchmark, a full run to 1,000 episodes, and stop and resume.

**Seed 0 finished at 686.1 ± 18.5 over 10 episodes, against the paper's 662.** One seed cannot confirm the replication:
the paper's number averages 5 seeds, and this run's spread only reflects episodes within one seed.

Seed 0 against the paper. Episodes 100-750 use the Figure 4 median over 5 seeds, read by eye from the plot. Episode 1,000
uses the exact mean from Table 1.

| Episode | Paper     | Mean over 10 episodes | Median       |
| ------- | --------- | --------------------- | ------------ |
| 100     | about 400 | 166 ± 73              | not computed |
| 250     | about 540 | 410 ± 180             | 521          |
| 500     | about 580 | 613.5 ± 8.6           | 614          |
| 750     | about 635 | 393.9 ± 218.3         | 546          |
| 1,000   | 662       | 686.1 ± 18.5          | 688          |

**The run lagged early, reached the paper's curve by episode 500 and finished above 662, but single snapshots of the
weights can score far below the trend, as episode 750 did.** At episode 250, 3 of 10 evaluation episodes scored under 150. At episode 500, all 10 scored 598-627. Training returns stayed flat until about episode 175, then rose.

Each checkpoint was re-tested with 30 fresh episodes, and with snapshots taken after further updates:

| Weights evaluated                                                  | Episodes | Scoring under 300 | Mean |
| ------------------------------------------------------------------ | -------- | ----------------- | ---- |
| Episode 750 checkpoint (final evaluation plus 30 fresh episodes)   | 40       | 15                | 407  |
| 100-500 updates after episode 750, no new data, not saved          | 50       | 0                 | 646  |
| Periodic evaluations, episodes 701-750 (different weights each)    | 5        | 0                 | 642  |
| Episode 1,000 checkpoint (final evaluation plus 30 fresh episodes) | 40       | 0                 | 688  |
| 100-500 updates after episode 1,000, no new data, not saved        | 50       | 0                 | 679  |
| Periodic evaluations, episodes 951-1,000 (different weights each)  | 5        | 0                 | 667  |

The episode 750 score comes from one bad set of weights and does not represent the run around it. In the one failed
episode viewed, the cheetah flipped onto its back within about 50 steps and stayed there, as seen in the training
episode viewed at episode 100. Why those weights do this is not established. The further updates were discarded, so the
checkpoint holds the episode 1,000 weights exactly. A score from one snapshot should not be read alone, and the
episode 500 result could not be re-tested this way.

Flipping is not fully gone. With exploration noise on, 8% of training episodes from 951 to 1,000 scored under 300, compared
with 22% from 451 to 500 and 2% from 801 to 850. An audit against the official code at episode 100 found no bug. The paper's
own result with the true simulator is 656, and newer MuJoCo physics may shift scores, so being above 662 should not be
read as beating the paper. Episodes 1-1,000 took 5.3 hours.

## Planner study (extension)

Tests whether planner settings rank the same when CEM imagines in the true simulator and in the learned model, on
cheetah-run and cartpole-swingup: horizon 6, 8, 12, 14 × candidates 100, 300, 1,000, with 10 CEM iterations and 10
episodes per setting, using 3 trained models per task. It refits to the best 10% instead of a fixed 100, because 100 of
100 candidates would select nothing.

### Results

All 20 stages finished on 9 November 2026, 34.6 hours after it started (22:10 on 7 November to 08:49 on 9 November), including two pauses with Ctrl+C. Full tables are in
`runs/study/report.md`.

**Settings tuned in the true simulator carried over to the learned model on cartpole, but not on cheetah. The
paper's setting, horizon 12 with 1,000 candidates, scored best with the learned model on both tasks.**

|                                                             | Cheetah               | Cartpole              |
| ----------------------------------------------------------- | --------------------- | --------------------- |
| Best in the true simulator                                  | H 8, J 1,000: 893     | H 14, J 1,000: 853    |
| That setting with the learned model                         | 545, ranked 8th of 12 | 808, ranked 2nd of 12 |
| Best with the learned model                                 | H 12, J 1,000: 673    | H 12, J 1,000: 822    |
| Loss from using the simulator's pick                        | 19%                   | 2%                    |
| Rank agreement over 12 settings (95% interval)              | 0.41 (0.35 to 0.58)   | 0.94 (0.81 to 0.97)   |
| Paper's setting: rank in simulator, rank with learned model | 4th, 1st              | 2nd, 1st              |

Mean score by horizon, averaged over candidate counts:

| Horizon | Cheetah, simulator | Cheetah, learned | Cartpole, simulator | Cartpole, learned |
| ------- | ------------------ | ---------------- | ------------------- | ----------------- |
| 6       | 605                | 350              | 404                 | 359               |
| 8       | 864                | 544              | 486                 | 376               |
| 12      | 750                | 636              | 840                 | 795               |
| 14      | 690                | 600              | 844                 | 799               |

- **Candidates:** more candidates helped in every task and condition.
- **Horizon on cheetah:** the best horizon moves from 8 in the simulator to 12 with the learned model. With the learned
  model, horizon 8 also varies widely between episodes, with standard errors of 22-28 against 3-5 at horizon 12.
  Flipping, as seen in training, would fit this, but replays were not checked.
- **The paper's figure:** Figure 12 puts the best horizon near 8, yet the paper uses 12. That figure matches the true
  simulator here, and the learned model is what favours 12.
- **Trained models:** each scored close to the paper at the paper's setting, over 30 episodes. Cheetah seeds 0-2
  scored 690, 663 and 671, against 662. Cartpole seeds 0-2 scored 826, 801 and 823, against 821. Cartpole training
  took about 4 hours per seed, as estimated.

Caveats:

- Only 3 models per task. The rank intervals reflect variation between episodes, not between models.
- Cheetah in the true simulator scores well above the paper, 773 at the paper's setting against 656, and the reason is
  unknown. Rankings are unaffected, because both conditions use the same task.
- Rewards in the true simulator were tested against the real environment, but only one simulator was used.

### Running it

Run everything left to do, which is about 26 hours from the start, mostly training:

```bash
uv run python -m planet.study
```

Show each stage's progress and the estimated time left:

```bash
uv run python -m planet.study --list
```

Run only part of it, by stage name or by task and seed:

```bash
uv run python -m planet.study --only "cheetah_run true" "cartpole_swingup true"
```

```bash
uv run python -m planet.study --tasks cheetah_run --seeds 0 1
```

Update the report from whatever has finished so far:

```bash
uv run python -m planet.study.report
```

**Stopping:** press Ctrl+C at any point, and run the same command to resume, as often as you like. Each stage works out
what is left from its files. Training saves after the current episode, and a grid keeps finished episodes and redoes the
one in progress, which can be up to about 2 minutes on the true simulator. A second copy refuses to start. A stage that
fails by itself is retried, then only the stages that need it are skipped.

**GPU:** close other GPU-heavy programs first. Training needs about 7 GB of VRAM. If VRAM overflows, Windows swaps it and
training crawls without any error, so the log warns when too little is free. The true-simulator stages use only the CPU.

**Output:** under `runs/study/`, each task has `results.jsonl` and its trained seeds, with `report.md` and `study.log` at
the top level. Cheetah's seed 0 reuses `runs/cheetah_run`, read-only.

**Status:** the full study ran to completion with all 20 stages succeeding. It was stopped with Ctrl+C twice, once
during full-size cheetah training, and resumed each time. Each simulator's rewards are tested against the real
environment.

In the true simulator at the paper's setting, cartpole scored 850 over 10 episodes, matching Table 1's 850, and cheetah
scored 773, against 656. That cheetah gap is unexplained, and newer MuJoCo physics is one possibility. If physics made
cheetah easier, it would also affect the 686 against 662 in the verification section.

## Model-design ablation (extension)

Tests the paper's claim that both the stochastic and the deterministic parts of the RSSM are necessary (Section 5,
Figure 4), when every model gets the same small tuning budget instead of PlaNet's own settings. It compares RSSM,
a purely stochastic SSM, and a deterministic model without sampling (`det_mean`, the official code's `mean_only`).
A second deterministic model without the KL loss (`det_paper`) was tuned and then dropped, because nothing trains
its prior, so it cannot plan; two diagnostic runs test why `det_mean` fails. What the runs have shown so far is in
[findings.md](findings.md). The design and run matrix are in [plan.md](plan.md); how to run it is in
[Running the ablation: step by step](#running-the-ablation-step-by-step).

**What is recorded.** Each run folder (`runs/ablation/<task>/tune/<model>/<setting>/` or
`.../final/<model>/<setting>/seed<N>/`) holds:

| File                                 | Contents                                                                                                                                                                                                                                     |
| ------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `metrics.csv`                        | One row per episode: training return, test return (mean and std of 3 test episodes every 10 episodes), losses averaged over the episode's 100 updates, the prior's and posterior's average std (how much randomness the model uses), timings |
| `milestones.json`, `final_eval.json` | 10-episode evaluations every 50 episodes and at the end, each with an imagination test on the same episodes: reward and image error 1-12 steps ahead, 12-step return error and bias, and the spread across samples                           |
| `evals/epNNNNN.npz`                  | Those evaluation episodes' rewards and actions, the frames of one (a video), and real against imagined frames                                                                                                                                |
| `episodes_compact.npz`               | Rewards and actions of every training episode                                                                                                                                                                                                |
| `reward_error.json`                  | The same imagination test on 5 fresh episodes after training                                                                                                                                                                                 |
| `run_info.json`                      | Code version, library versions, GPU, peak GPU memory, hours                                                                                                                                                                                  |
| `episodes/`, `checkpoint.pt`         | All training episodes and the full checkpoint with the optimizer, so a run can be extended later                                                                                                                                             |

At the root, `report.md` has the tables. The CSVs are made for plotting:

- `runs.csv`: one row per run, with its final score, area under the learning curve, divergence, cost and imagination test.
- `evaluations.csv`: one row per 10-episode evaluation.
- `curves.csv`: every periodic test.
- `metrics_all.csv`: every episode of every run.

New training flags, all off by default so earlier runs are unchanged: `--model ssm`, `--activation elu`, `--mean-only`,
`--kl-scale`, `--unit-std-kl`, `--eval-episodes`, `--eval-milestones 50,100`, `--compress-episodes` and `--cleanup`.

## Layout

| File                                       | Contents                                                                      |
| ------------------------------------------ | ----------------------------------------------------------------------------- |
| `planet/config.py`                         | Hyperparameters and CLI flags                                                 |
| `planet/models.py`                         | Encoder, decoder, RSSM, CEM planner                                           |
| `planet/agent.py`                          | Loss, update step, episode collection                                         |
| `planet/replay.py`                         | Pre-allocated episode storage                                                 |
| `planet/env.py`                            | DM Control wrapper with pixels and action repeat                              |
| `planet/train.py`                          | Training loop, checkpoints, metrics                                           |
| `planet/benchmark.py`                      | Speed measurement and runtime projection                                      |
| `planet/interrupt.py`                      | Ctrl+C handling                                                               |
| `planet/study/pipeline.py`                 | The planner study's ordered, restartable stages                               |
| `planet/study/tasks.py`                    | Study tasks and their rewards from simulator rollouts                         |
| `planet/study/sim_planner.py`              | CEM imagining in the true simulator                                           |
| `planet/study/results.py`                  | Settings grid and append-only results                                         |
| `planet/study/evaluate.py`                 | Runs one grid or model screen                                                 |
| `planet/study/report.py`                   | Rankings and comparisons from the results                                     |
| `planet/ablation/grid.py`                  | Ablation models, settings grid, jobs and tuning selection                     |
| `planet/ablation/runner.py`                | Parallel, restartable job queue                                               |
| `planet/ablation/report.py`                | Ablation tables and learning curves                                           |
| `planet/prediction.py`                     | Imagination test: reward and image prediction error over the planning horizon |
| `planet/ablation/reward_error.py`          | That test on fresh episodes after training                                    |
| `planet/ablation/check_env.py`, `pilot.py` | Machine check and parallel-throughput pilot                                   |
| `scripts/renku_*.sh`                       | RenkuLab setup and background start                                           |
