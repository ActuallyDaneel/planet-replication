# Findings

What our runs have shown, with the evidence for each claim. This is the source for the report, poster and
presentation: add to it whenever a result comes in, and never state a result more strongly than its status here.

**Status of each claim**

- **Verified:** enough seeds and episodes to state it in the report.
- **Supported:** consistent evidence, but too few seeds or episodes so far. Say "early results suggest".
- **Open:** a question we are testing. Do not state a conclusion yet.
- **Ruled out:** something we tested and found not to hold, or an experiment we found to be invalid.

Paper numbers are from Hafner et al. (2019), Table 1, Figure 4 and the appendix (`PlaNetPaper.pdf`).

---

## 1. The replication works

### 1.1 Our PlaNet port reaches the paper's scores (Verified)

The paper reports PlaNet's score after 1,000 episodes as the mean over 10 test trajectories (Table 1).

| Task | Paper (Table 1) | Ours, seed 0 | Seed 1 | Seed 2 | Mean of seeds |
|---|---|---|---|---|---|
| cheetah_run | 662 | 686 ± 19 | 656 ± 13 | 640 ± 92 | 661 |
| cartpole_swingup | 821 | 828 ± 35 | 789 ± 56 | 840 ± 20 | 819 |

Each cell is the mean ± standard deviation of 10 test episodes at episode 1,000. Sources:
`runs/cheetah_run/final_eval.json` (seed 0) and `runs/study/<task>/seed<N>/final_eval.json`.

- The paper averages 5 seeds; we have 3. Our means are within 3 points of the paper's on both tasks.
- Learning is not monotonic. Cheetah seed 0 scored 614 at episode 500, 394 ± 218 at episode 750, then 686 at
  episode 1,000. A single evaluation can land far from the trend.

### 1.2 The learned model ranks planner settings like the true simulator on cartpole, much less on cheetah (Verified)

Source: `runs/study/report.md`. We scored 12 planner settings (horizon 6, 8, 12 or 14 and 100, 300 or 1,000 candidates),
once planning with the real simulator and once with the learned model, using 3 trained models per task.

- **Cartpole:** rank agreement 0.94 (95% interval 0.81 to 0.97). The learned model is a faithful stand-in for the
  simulator when choosing planner settings.
- **Cheetah:** rank agreement 0.41 (0.35 to 0.58). With the simulator the best horizon is 8 (893); with the learned
  model it is 12 (673). Short horizons hurt the learned model much more than the simulator.
- On both tasks, the paper's setting (horizon 12, 1,000 candidates) is the best or joint-best for the learned model.

---

## 2. Model-design ablation: are both the stochastic and the deterministic parts necessary?

**The paper's claim** (Section 5, Figure 4): "We observe the importance of both stochastic and deterministic elements
in the transition function on all tasks. [...] The stochastic component is even more important – the agent does not
learn without it." The paper suggests two reasons: partial observability of the initial states, and noise adding a
safety margin that makes plans robust.

**Our test:** every model gets the same small tuning budget (2 activations × 2 learning rates on cartpole, seed 100,
250 episodes). Then 3 seeds × 500 episodes on cartpole and cheetah, at both the paper's settings and the tuned ones.
Status: tuning is almost done and no final runs have finished yet, so everything below rests on **one seed**.

### 2.1 Tuning results, cartpole, seed 100, 250 episodes

Score: the mean of the final 10-episode evaluation and the periodic evaluations from the last 50 episodes.

| Model | relu_1e-3 (paper) | relu_3e-4 | elu_1e-3 | elu_3e-4 |
|---|---|---|---|---|
| RSSM (PlaNet) | 667 | 579 | 516 | running |
| SSM, purely stochastic | 359 | 229 | 281 | pending |
| Deterministic, no sampling (`det_mean`) | 194 | 161 | running (~140 so far) | pending |
| Deterministic, no sampling, no KL (`det_paper`, dropped) | 158 | 169 | 146 | not run |

### 2.2 The pipeline is sound (Verified as checks, not as results)

- **RSSM matches our earlier full runs.** The tuning run's 667 at episode 250 is within the range our 1,000-episode
  cartpole runs scored at episode 250 (651, 707 and 774). The ablation code reproduces PlaNet.
- **Every model learns its world model.** In all 13 tuning runs the image loss falls 5–10× and the reward loss falls
  10× or more. Nothing diverged.
- **The variants are what they claim to be.** The spread of imagined returns across samples is 0.00 for both
  deterministic models and 4.6–8.7 for RSSM and SSM.

### 2.3 Without the deterministic part, the agent learns much more slowly (Supported, one seed)

At every one of the 3 finished settings, SSM scores 229–359 and RSSM scores 516–667. Its curve still rises at
episode 250 (mean evaluation per 50-episode block at relu_1e-3: 72, 178, 304, 311, 331), so "learns more slowly" fits
the data better than "cannot learn". Final runs to 500 episodes will tell which.

### 2.4 Without the stochastic part, the agent does not improve at all (Supported, one seed)

Both deterministic models sit at 140–200 from the first evaluation to episode 250, in every setting. This matches
the paper's "the agent does not learn without it".

### 2.5 The deterministic models fail at prediction, not at perception (Supported, one seed)

From the imagination test at the end of each relu_1e-3 tuning run. Reward error per step; "filtered" is the error
when the model sees the real images, a floor.

| Model | Filtered | 1 step ahead | 4 steps | 12 steps |
|---|---|---|---|---|
| RSSM | 0.036 | 0.040 | 0.104 | 1.731 |
| SSM | 0.119 | 0.224 | 0.679 | 2.205 |
| det_mean | 0.150 | 0.489 | 1.047 | 1.325 |
| det_paper | 0.133 | 0.443 | 0.910 | 0.981 |

RSSM's error one step ahead is barely above its floor. Both deterministic models are 3–4× above theirs after only
one step, so the planner works with unreliable predictions from the start. (At 12 steps, RSSM's per-sample error is
larger because its samples spread out; that spread is the model expressing uncertainty.)

### 2.6 `det_paper` cannot test the claim and was dropped (Ruled out)

`det_paper` removes sampling and the KL loss. But the KL loss is the only thing that trains the prior, and the planner
imagines only through the prior (`planet/models.py`, `RSSM.imagine`). So this model plans with a transition network
that keeps its random starting weights. Its KL rose to 6–55 nats while every other model stayed near 1–3. The
official PlaNet code has no model without the KL loss either. Its failure says nothing about randomness, so it gets no
final runs. Its 3 tuning runs stay on disk and in the report.

### 2.7 Is `det_mean`'s failure caused by missing randomness, or by an untrained transition? (Open)

`det_mean` is our closest match to the paper's deterministic baseline: the official code's `mean_only` flag keeps the
KL loss and the 3 free nats, and only stops sampling. The paper itself only says "purely deterministic GRU" and does
not state how its open-loop transition is trained.

The evidence that its transition is barely trained:

- With free nats, the KL loss is zero whenever the KL is below 3 nats. `det_mean`'s KL settles at 1.0–1.8, below the
  threshold, so its prior gets almost no gradient. RSSM's KL stays at 2.5–2.6, close to the threshold.
- It never samples, so nothing stops its standard deviations growing, which shrinks the KL. Its prior's std rose from
  about 1 to 1.3–3.6. RSSM's stayed at 0.3–0.4.

**Test (queued first):** two cartpole runs, seed 100, relu_1e-3, 250 episodes, in
`runs/ablation/cartpole_swingup/diag/`:

| Run | Change from `det_mean` | Tests |
|---|---|---|
| `det_mean_nofree` | free nats 0 | whether the free-nats threshold alone stops the prior training |
| `det_mse` | free nats 0, and the KL with stds fixed at 1, i.e. half the squared distance between prior and posterior means | a deterministic model whose transition is properly trained |

How to read the outcome:

- **If `det_mse` still scores under ~250:** the claim survives a fairer deterministic baseline. Randomness itself
  matters, as the paper argues. That is a stronger version of the paper's result.
- **If `det_mse` scores close to RSSM (~500 or more):** the paper's deterministic baseline fails because of how it is
  trained, not because it lacks randomness. That is our headline finding, and `det_mse` should get final runs.
- **In between:** both factors contribute. Report the size of each.

### 2.8 Activation functions: the paper's appendix is not reproduced (Supported, one seed)

The paper's appendix says ELU helps the purely stochastic model and RSSM is robust to the activation. In our tuning,
ELU does not help SSM (281 against 359 with ReLU at lr 1e-3), and RSSM drops from 667 to 516 with ELU. With one seed
per setting this may be noise. Our earlier cartpole runs swung by ±150 between consecutive evaluations.

---

## Log

| Date | Change |
|---|---|
| 2026-12-01 | Health check of tuning runs. `det_paper` dropped (2.6). Diagnostics `det_mean_nofree` and `det_mse` queued (2.7). |
