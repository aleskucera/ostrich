# Is smoothed dynamics easier to learn? Results, 2026-09-26/27

Claim tested: a NeRD-style MLP learns the velocity-noise-smoothed dynamics
f_sigma = E[f(x + eps)] of the Ostrich Helhest Junior more easily than the hard
dynamics f. Noise: base angular/linear velocity sd 0.1, wheel rate sd 1.0
("scale 1"); scale 2 doubles it. Metric: one-step 1 - R^2 (error variance over
target variance, Monte Carlo floor removed for averaged labels) and 100-step
rollout error (median over 64 test trajectories). Seeds: 3 (2 for capacity).

## 1. Per training transition: yes (grid1, grid08, gridT, hist10)
NeRD Ant MLP, 20k iterations, K = 256 copies per smoothed label.

| 1 - R^2 vs own target at 64k | hard | smoothed s1 | smoothed s2 |
|---|---|---|---|
| flat, dt 0.02 | 0.021 | 0.017 (-20%) | 0.014 (-32%) |
| flat, dt 0.08 | 0.019 | 0.012 (-37%) | 0.009 (-51%) |
| terrain, dt 0.02 | 0.049 | 0.041 (-17%) | 0.036 (-27%) |

Same ordering at 2k/8k/32k, in rollouts against each target's own reference,
and with each target normalized by its own spread. Training on single noisy
copies is much worse at these sizes. History inputs (h = 10) hurt: the engine
is Markov. Terrain: shared heightfield, per-slot tangent-plane features, test
on an unseen terrain; errors double, relative gap does not grow.

## 2. Per simulator step: no (budget, budget08)
A smoothed label costs K simulator steps. Same budget spent as hard labels,
single noisy copies, or K-copy averages; 100k iterations.

| flat dt 0.02, 1 - R^2 vs HARD labels | 256k steps | 1M | 4M |
|---|---|---|---|
| hard | **0.011** | **0.009** | **0.009** |
| single copy | 0.034 | 0.016 | 0.013 |
| K4 | 0.038 | 0.018 | 0.013 |
| K256 | 0.117 | 0.050 | 0.026 |

- Hard labels give the best model of the hard simulator at every budget, in
  one-step error and rollouts.
- For the smoothed target, few copies per state (single, K4) beat many (K64,
  K256): the network averages over neighbouring states itself.
- dt 0.08: same, and at 4M the hard-trained net predicts the SMOOTHED labels
  as well as the smoothed-trained nets (0.0053 vs 0.0054). The earlier dt 0.08
  "smoothed beats hard even vs the hard simulator" was a small-data effect.

## 3. Per network size: only for small networks (capacity)
Fixed 4M-step budget, flat dt 0.02; hard (4M), single (4M), K4 (1M).

| 1 - R^2 vs own target | tiny 128-64 | small 256-128 | NeRD 512-256-128 | large 1024-512-256 |
|---|---|---|---|---|
| hard | 0.035 | 0.018 | 0.0087 | **0.0053** |
| single | 0.032 | **0.013** | 0.0076 | 0.0074 |
| K4 | **0.030** | 0.015 | **0.0074** | 0.0061 |

The smoothed target is 14-29% easier for capacity-limited networks; the gap
closes and reverses with the large network, which also predicts the smoothed
labels as well as K4 does (0.0064 vs 0.0061).

## Verdict
With velocity-state noise on this robot, "smoothed dynamics is easier to learn"
holds per transition and for small networks, but not per unit of simulator
compute or at scale: plentiful hard data plus a large enough MLP learns the
hard simulator best and is as good a model of the smoothed dynamics as the
smoothed-trained nets. The earlier absolute errors (20k iterations) were
undertrained; within-grid comparisons are unaffected.

Open directions (not run): states that are expensive (real-robot logs, where
per-transition efficiency matters); noise that is not a smooth velocity
perturbation (terrain/friction belief, where f_sigma differs from f
structurally); the gradient of the learned model (Pang/Suh: f_sigma's gradient
is the useful one; the hard-trained net's gradient need not match it).

## Reproduce
generate.py (data), train.py (one run), reference_rollouts.py + eval_models.py
(evaluation), analyze_{grid,eval,budget,capacity}.py (tables). Grid command
lists and pipelines ran on dasenka (runs_*_cmds.txt, pipeline_*.sh there).
