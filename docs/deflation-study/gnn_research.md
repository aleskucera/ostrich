# GNN research: choosing the contact rows for DPCR

Can a small graph neural network (GNN) choose which contact rows DPCR should eliminate, after the joint and control
rows? Written 2026-12-17, rewritten 2026-12-30. Short versions of the results: `research_findings.md`. Similar papers:
`related_works.md`.

**Status (2026-12-30)**
- **In the repo, not in the engine:** a row MLP (`train_row_mlp.py`) and two GNNs (`train_row_gnn.py`), all trained on
  the dataset of 35,280 systems to copy the greedy Kaporin search.
- **Best network in the repo ("pair GNN"):** 84% of the row pairs in the teacher's order. The best experimental version
  reaches 87% (one training run, validation worlds only, not in the repo).
- **Open problem with all network results: the test set contains only turning robots** (section 4.1). On a balanced set,
  the pair GNN needs as many iterations as the engine's rule ρ with 8 rows (3.01 against 3.00).
- **Not worth putting into the engine yet.** The best network with 8 rows needs 2.84 iterations. ρ needs 1.80 with 16
  rows and 1.04 with 32, and costs almost nothing.

**What we know**
- Choose **rows**, not general vectors: one eliminated row removes a stiff and a soft mode together (section 1).
- **At runtime use ρ top-16.** It was the fastest rule on most of the 9 rollout scenes, at 1 and 64 worlds.
- Networks copy the order much better if they are trained on row pairs, can compare rows exactly (sorting), are larger,
  and see more training systems. Other losses, hints and training tricks did not help (section 4).
- A better order saves few iterations. Most of the room is in turning; when driving straight even the teacher is only
  slightly better than ρ.

**Notation**
- A = J M⁻¹ Jᵀ + C. S = the joint/control rows, F = the n active contact rows. A_F = the Schur complement on F after
  eliminating S: A_F = J_F M̂ J_Fᵀ + C with M̂ = M⁻¹ − M⁻¹ J_Sᵀ A_SS⁻¹ J_S M⁻¹. c = C + regularization.
- s_ri = A_ri / √(A_rr A_ii), the **coupling** of rows r and i in the current Schur complement. |s| = 1: the rows are
  identical. **Near-copy:** s² > 0.9.
- ρ_r = (A_rr − c_r) / c_r, the stiffness ratio. "ρ top-k" = eliminate the k rows with the highest ρ, the engine's rule.
- **Teacher** = the greedy Kaporin search of section 1. **Gain** = the score it gives a row.
- **Pairs in order** = share of row pairs that a method puts in the teacher's order, among the teacher's picks with a
  gain above 0.01. **Top 8 found** = share of the teacher's first 8 picks that are in the method's top 8.
- **Iterations** = mean PCR iterations of the engine's float32 solver (cap 26) on recorded systems with the k best rows
  of a method eliminated. "a / b" = mean / 90th percentile. Section 3 states where float64 was used.

---

## 1. Greedy Kaporin row search (the teacher)

### What it is

The Kaporin number measures how far an SPD matrix B of size m is from a multiple of the identity, using all eigenvalues
instead of only the two extreme ones:

    log K(B) = m · log(trace(B) / m) − log det(B)

Take B = D^(-1/2) A_F D^(-1/2) with D = diag(A_F), the matrix PCR sees. Its diagonal is 1, so only −log det(B) is left.
Per eigenvalue this is Σ (λ − 1 − log λ), which **penalises both ends of the spectrum**: λ = 1 costs 0, λ = 5 costs 2.4,
λ = 1e-5 costs 10.5. No eigenvectors are needed.

Eliminating row r and recomputing the diagonal lowers log K by exactly

    gain(r) = − Σ_{i≠r} log(1 − s_ri²)

The search: **pick the row with the largest gain, eliminate it, update all couplings, repeat.** In words, pick the row
most strongly coupled to all remaining rows. Code: `greedy_kaporin` in `test_scripts/deflation/kaporin_teacher.py`.

### Why one row removes a stiff and a soft mode

Two contacts pushing the same body: A = [[1+c, 1], [1, 1+c]].
- Stiff mode (1, 1) with eigenvalue 2 + c, soft mode (1, −1) with eigenvalue c.
- Eliminate row 1. Row 2 is left with 1 + c − 1/(1+c) ≈ 2c.
- With the old diagonal 1 + c, PCR still sees ≈ 2c, a soft mode. With the recomputed diagonal it sees exactly 1. Both
  modes are gone.

So the number of rows needed is roughly the number of independent motions the contacts resist, not the number of
redundant contacts. The engine recomputes the diagonal (`deflation_jacobi = "schur"`).

### In the engine

`deflation_row_score = "kaporin"` (CUDA only, `src/ostrich/optim/deflation.py`). It builds A_F on all active contact
rows once per solve, then runs the whole search in one kernel launch.
- **Valid and safe.** This is ordinary row elimination, so a bad choice costs iterations, not accuracy. A row is
  accepted only if its current diagonal is ≥ (1 + 1e-3)·c, and the pivots go straight into the factor, so no fallback is
  needed.
- **Too slow to run.** Each pick needs all pairs of active rows, k·n² work in total. In rollouts on the RTX 3090, a step
  with 8 Kaporin rows took 1.1–1.9× as long as with ρ top-8. ρ top-16 was faster than Kaporin rows on all 9 scenes. Its
  use is as the teacher.
- In float32 it loses part of its advantage: 10.2 iterations on Jackal flat with 8 rows, 4.9 in float64. Cause not
  proven.

### A cheaper search (prototype, not in the engine)

Search only the 32 rows with the highest ρ, in one kernel. Float64, stairs scenes, 8 / 16 rows: 2.62 / 1.36 iterations,
against 2.59 / 1.27 when searching all rows and 3.41 / 1.62 for ρ top-k. Setup + solve in µs, RTX 3090, float32:

| rule | Jackal stairs, 1 world | Helhest stairs, 1 | TAROS stairs, 1 | Helhest stairs, 64 |
|---|---|---|---|---|
| ρ top-8 | 54 + 433 | 52 + 169 | 77 + 419 | 139 + 709 |
| Kaporin 8, all rows | 152 + 375 | 230 + 160 | 354 + 390 | 496 + 425 |
| Kaporin 8, 32-row shortlist | 114 + 408 | 115 + 159 | 173 + 386 | 236 + 415 |
| ρ-pivoted, 8 (τ = 1e-3) | 122 + 467 | 124 + 159 | 179 + 443 | 278 + 403 |
| **ρ top-16** | **54 + 314** | **54 + 147** | **90 + 264** | **169 + 358** |
| Kaporin 16, 32-row shortlist | 133 + 380 | 134 + 148 | 229 + 284 | 304 + 297 |

- The shortlist halves the setup, but **ρ top-16 is still faster in total in all four columns.**
- Reusing the rows over several Newton iterations does not pay off: only 9–42% of the rows chosen at the first iteration
  of a step are chosen again at the ninth. Chosen once per step, 8 Kaporin rows need 6.2 iterations instead of 2.8
  (float64).

---

## 2. The networks in the repo

### Output

**One score per active contact row, in one pass.** The k rows with the highest scores are eliminated. Predicting the
entries of general vectors, or eigenvectors, did clearly worse (section 3.2).

### Graph and messages

The graph has two kinds of nodes, contact rows and bodies. Information goes row → body → body → row, which is the
structure of A_F. With u_r = J_rᵀ / √(A_F)_rr and a message φ_i from every row i, a row receives exactly

    message(r) = Σ_{i≠r} s_ri² φ_i

that is, it hears the rows it is strongly coupled to. Computed over the bodies, this never forms A_F.
- **The body → body step is needed.** After eliminating the joints, rows on different bodies are coupled. They carry
  44–82% of the squared coupling on flat, surface and stairs, 13–26% on ridge.
- Squares do not change when a friction axis flips its sign.
- Body nodes carry no features of their own (decision of 2026-12-30). 3 rounds, 32 numbers per row.

### Inputs

15 dimensionless numbers per row: log ρ, log of the diagonal over the world mean, friction flag, second-tangent flag,
rotational share, log share of ‖b‖, and row count, count of stiff rows and largest ρ over three groups (same kind on the
body, body, world). No pose, terrain or robot label. The GNNs also get log ρ and the diagonal ratio from A_F, and the
pair GNN one more (next table).

| network | inputs | loss | weights | pairs in order | it. 8 rows | 16 rows |
|---|---|---|---|---|---|---|
| ρ top-k | – | – | – | 55% | 3.04 | 1.78 |
| MLP | 15 | teacher's picks | 1,601 | 67% | 3.11 | 1.73 |
| control: GNN without messages, same size | 17 | teacher's picks | 18,474 | 70% | 3.12 | 1.71 |
| GNN | 17 | teacher's picks | 18,465 | 79% | 3.09 | 1.73 |
| **pair GNN** | 17 + place by total coupling | row pairs | 18,497 | **84%** | **2.92** | **1.67** |
| teacher | – | – | – | 100% | 2.28 | 1.54 |

8,820 test systems, **turning worlds only**, 2 training runs each. Section 4.1 has balanced numbers for ρ, the pair GNN
and the teacher.

**Place by total coupling:** add up s_ri² over all other rows, sort the rows by this sum, and give each row its place as
ln(1 + place). The GNN already computes the sum for its messages.

### Loss

**Teacher's picks** (MLP, control, GNN): a ranking loss on the order t₁, t₂, … (Plackett–Luce). With z = the scores,

    L = − Σ_j w_j [ z_{t_j} − log Σ_{i ∈ R_j} exp(z_i) ],   w_j = gain of pick j, normalised

R_j = the rows still available at pick j: not yet chosen, and not a near-copy of a chosen row. Without the second
condition the network is punished for picking the other half of a pair.

**Row pairs** (pair GNN): of two rows, the one the teacher picks earlier should get the higher score,

    L = mean over pairs of log(1 + exp(z_later − z_earlier))

over all pairs of useful picks (gain > 0.01), plus the same over pairs of a useful pick and any other row. All pairs
count equally, near-copies included. This is close to what "pairs in order" measures.

### Training

AdamW, learning rate 3e-3 with cosine decay, batch 256, 30 epochs, 2 seeds. Labels: `kaporin_teacher.py`, float64. Every
4th world is held out. A second model is trained without TAROS, to test on an unseen robot.

### Cost

- MLP including its inputs, Warp in a CUDA graph: 40–46 µs at one world, 61–70 µs at 64 (`research_findings.md`). The ρ
  score takes about 2 µs.
- No inference time has been measured for a GNN. Its inputs need the joint/control factor and M̂. If a network needs
  every pair coupling, A_F has to be formed as well, as for the Kaporin search.

---

## 3. Offline results from before the networks (2026-12-17 to 22)

**Data (sections 3.1–3.3).** 21 scenes: Jackal, Helhest, TAROS × flat, stairs, surface, back (upside down), tip (rolled
by 110°), ridge (chassis on a narrow box), spike (a thin box between the wheels). One short rollout per scene. Hard
scenes = stairs, ridge, spike. Scripts and recordings are not in the repo.

**Method.** Unless stated otherwise: float64, PCR on A_F until the residual is 1e-3 of the reduced right-hand side, cap
60. These counts are lower than the engine's.

### 3.1 The engine's float32 solver against float64, same rows

212 systems from the hard scenes, the engine's `DeflatedPCRSolver` (cap 26):

| rows after joint/control | float32 mean / p90 | at cap | float64 mean / p90 |
|---|---|---|---|
| none (DPCR) | 9.7 / 26 | 12% | 9.3 / 22 |
| ρ top-8 | 5.4 / 14 | 7% | 3.8 / 8 |
| Kaporin, 8 | 4.8 / 12 | 7% | 2.7 / 5 |
| Kaporin, 16 | 3.7 / 7 | 7% | 1.6 / 3 |

**About 7% of the systems stay at the cap whatever rows are chosen**, 13 of the 14 on Jackal. In float64 the same rows
converge in a few iterations. Rounding is the likely cause, not proven.

### 3.2 What to predict

**Type of output.** 87 hard systems, the same number of columns k (median 15) in the first four rows. Learned quantities
were optimised directly for each system, an upper bound for a network.

| eliminated or deflated | iterations |
|---|---|
| 3 motions per body (`stiffness_from_bodies`) | 4.9 / 13 |
| free entries of Z₂ | 5.2 / 13 |
| top ρ rows | 2.0 / 3 |
| **greedy Kaporin rows** | **1.4 / 3** |
| learned weight per row on body motions | 4.7 / 12 |
| 8 rows only: top ρ | 4.4 / 11 |
| 8 rows only: greedy Kaporin | 3.0 / 8 |

- A soft mode needs an almost exact column: capturing 99% of a mode with λ = 1e-5 still leaves λ ≈ 1e-3. An eliminated
  row is exact.
- **Training directly on iterations did not work.** A loss on the residual after 4 unrolled PCR steps ranked finished
  candidates best, but it overfitted to its right-hand sides and picked bad rows (7.7 iterations).

**Rules for choosing rows** (212 hard and 279 easy systems):

| rule | hard, 8 rows | hard, 16 rows | easy, 8 rows |
|---|---|---|---|
| ρ top-k | 4.0 / 9 | 2.1 / 4 | 2.1 / 4 |
| ρ top-k, near-copies skipped | 3.5 / 6 | 2.8 / 6 | 2.5 / 6 |
| ρ-pivoted | 3.0 / 6 | 1.9 / 4 | 2.5 / 6 |
| gain, scored once, near-copies skipped | 3.7 / 8 | 2.8 / 5 | 2.4 / 6 |
| gain, updated after every 4 rows, near-copies skipped | 3.4 / 7 | 1.8 / 3 | 2.5 / 6 |
| **greedy Kaporin** | **2.8 / 5** | **1.5 / 3** | 2.1 / 5 |

### 3.3 Pilot network

8 rows, trained on Jackal and Helhest in normal driving only, tested on unseen poses and on TAROS. Two seeds;
differences of about 0.2 are noise.

| method | ridge + spike, seen robots | TAROS, hard | TAROS, easy | back + tip, seen robots |
|---|---|---|---|---|
| ρ top-8 | 2.7 / 5 | 6.1 / 12 | 2.5 / 4 | 1.7 / 3 |
| greedy Kaporin (teacher) | 2.1 / 3 | 3.7 / 7 | 2.2 / 4 | 1.4 / 3 |
| MLP, one pass | 2.8 / 5 | 4.9 / 9 | 2.6 / 5 | 2.1 / 6 |
| GNN, one pass | 2.8 / 5 | 4.2 / 8 | 2.0 / 5 | 2.1 / 5 |
| MLP, two passes of 4 | 2.4 / 4 | 4.1 / 8 | 2.2 / 4 | 1.5 / 3 |
| **GNN, two passes of 4** | **2.4 / 4** | **3.7 / 8** | **2.0 / 5** | **1.5 / 3** |

- **Two passes** (pick 4, eliminate, compute the inputs again, pick 4) gained up to 0.8 iterations, message passing at
  most 0.4. Not repeated on the new dataset: put aside on 2026-12-30 in favour of better one-pass networks.
- It did not beat ρ-pivoting in iterations (2.2 / 4, 3.9 / 8, 2.2 / 4, 1.5 / 3).

### 3.4 Go/no-go test on the new dataset (2026-12-22)

672 DPCR-driven systems, the engine's float32 solver, 1% noise on the right-hand side. "Oracle" = the best rows found by
a local search on each system's true iteration count (`test_scripts/deflation/row_selection_oracle.py`). Hard = plain
DPCR needs at least 8 iterations.

| rows | all, mean | hard, mean / p90 | slowest of 64 worlds |
|---|---|---|---|
| ρ top-8 | 2.98 | 4.48 / 12 | 9.4 |
| Kaporin, 8 | 2.35 | 3.04 / 5 | 6.6 |
| **oracle, 8** | **2.14** | **2.72 / 5** | 7.1 |
| **ρ top-16** | **1.63** | **2.16 / 4** | 4.8 |
| Kaporin, 16 | 1.52 | 1.72 / 3 | **3.4** |
| oracle, 16 | 1.37 | 1.62 / 2 | 4.0 |

- **8 rows: no-go.** The oracle needs 0.50 more iterations than ρ top-16 (95% interval 0.36–0.64). The networks were
  trained anyway, to learn whether the order can be copied.
- **16 rows: little room.** The oracle saves 0.27 iterations (0.13–0.41), on hard systems 0.54 (0.26–0.82).
- Limits: a local search, so slightly better rows may exist; the harder Jacobi-driven systems were not tested.

---

## 4. Improving the GNN: what helped and what did not (2026-12-30)

More than 100 trained networks in three steps: the first GNN against the MLP, new inputs, then new losses, training,
sizes and structures. RTX 3090 (cuda:0). Goal: move the order closer to the teacher's, without more passes.

**Rule from the second half on: no input may use the teacher's gain**, because that runs part of the teacher's search
and hands the network the result. The gain may still be a training target. Results that break the rule are marked.

### Overview

Change in "pairs in order" on validation worlds, each against the same network without the change. Two runs of the same
network differed by up to 0.7 points with the loss on row pairs (up to 2 with the old loss), so changes below about 1
point mean little.

| helped | points |
|---|---|
| messages between rows (GNN against a network of the same size without them, turning test worlds) | +9 |
| extra training systems made from recorded ones (part of it may be the longer training) | +1 to +2 |
| place by total coupling as an input | +2 to +3 |
| loss on row pairs | +2 to +3 |
| learned sorting and learned coupling curve, together | +2 |
| twice the width (64) | +1 to +2 |
| more rounds (5–6 instead of 3) | +1 |
| elimination in the network's own order | +1 |
| 3× longer training | +1 |

| did not help | points |
|---|---|
| random numbers or the row's index as an input | 0 to +1 |
| averaging the weights over training, normalised layers | 0 |
| loss that stresses hard pairs, early picks or the border of the top 8; mixing in the old loss | −1 to 0 |
| the teacher's gains as extra training targets | −0.5 |
| applying the loss after every round | −0.6 |
| comparing every two rows directly in the last layer | +0.3 |
| four times the width (128) instead of twice | 0 |
| skipping near-copies of picked rows with a fixed rule | better with 8 rows, worse with 16 |

### 4.1 The test set contains only turning robots

In the dataset, worlds with an even number drive straight and odd ones turn (`variation` in `record_row_dataset.py`).
Both training scripts hold out worlds 3, 7, 11, 15, 19 and 23, which all turn. **Every network result in section 2 and
in `research_findings.md` therefore holds for turning only.** Two thirds of the training worlds drive straight, none of
the test worlds do.

Iterations on balanced validation worlds (2, 5, 10, 13, 18, 21). The networks were trained again on worlds 1, 4, 6 and 7
of every 8, one run each, with small differences to the repo script (warm-up, gradient clipping):

| | 8 rows: straight | turning | both | 16 rows: straight | turning | both |
|---|---|---|---|---|---|---|
| ρ top-k | 2.86 | 3.14 | 3.00 | 1.81 | 1.80 | 1.80 |
| pair GNN | 3.00 | 3.01 | 3.01 | 1.95 | 1.73 | 1.84 |
| best version (section 4.6) | 2.91 | **2.76** | **2.84** | 1.82 | **1.65** | **1.74** |
| teacher | 2.69 | 2.36 | 2.53 | 1.75 | 1.54 | 1.65 |

- **The networks help when turning and not when driving straight.** There even the best version is not better than ρ.
- **There is little to gain when driving straight:** the teacher saves 0.17 iterations over ρ with 8 rows and 0.06 with
  16, against 0.78 and 0.26 when turning.
- The MLP and the first GNN were not measured when driving straight.
- With 32 rows ρ needs 1.04 iterations, the best version 1.14 and the teacher 1.39 (it stops when no gain is left).

**Which worlds the other tables use**
- *Turning test:* worlds 3, 7, …, the held-out worlds of the repo scripts.
- *Straight validation:* worlds 2, 6, …, used to choose variants before the flaw was found.
- *Balanced validation:* as above.

Compare numbers only within one table.

### 4.2 Where the wrong pairs were, and how close one can get

Wrong pairs of the first GNN (turning test):

| pairs | share of all pairs | in order | share of the errors |
|---|---|---|---|
| one row is picked after a near-copy of it | 12% | **49%** | 27% |
| the two rows are near-copies of each other | 3% | 82% | 2% |
| no near-copies involved | 85% | 82% | 71% |

- **For rows picked after their near-copy the network was guessing.** It gives almost identical rows almost identical
  scores, and the old loss left these pairs out.
- **100% is not realistic.** Many gains are almost tied: with 0.1% noise on its gains the teacher keeps its own order on
  only 94% of the pairs, with 1% noise on 86%.

### 4.3 Inputs

Straight validation, width 32, 3 rounds, loss on row pairs. Without extra inputs: 79.0%.

| extra input | uses the gain | pairs in order |
|---|---|---|
| **place by total coupling (in the repo)** | no | **82.4%** |
| leverage scores: what is left of a row given all other rows, for four regularizations | no | 81.3% |
| place by ρ | no | 80.4% |
| sum and maximum of the squared couplings, number of near-copies | no | 80.2% |
| random number | no | 79.8% |
| index of the row | no | 79.0% |
| ρ and gain of the other rows of the same contact | yes | 79.8% |
| the gain itself | yes | 80.0% |
| place by gain | yes | 86.0% |
| gain, remainder and place after eliminating the rows in the order of their gain | yes | 87.3% |
| places by gain after removing the first 1, 2, 4 and 8 rows of that order | yes | 90.7% |
| all inputs together, width 64 | yes | 92.9% |

- **A place is worth much more than the value it comes from** (gain 80%, place by gain 86%). Ordering needs comparisons,
  and many values differ by less than 1%. A sort separates them, a smooth network hardly can.
- It is not a rounding effect: computed in float32 the place by gain works as well (86.0%), with 0.1% noise it still
  gives 84.1%, with 1% noise 81.1%.

**On the turning test**, trained on all robots, 2 runs each:

| network | uses the gain | pairs in order | it. 8 rows | 16 rows | TAROS, unseen: pairs in order |
|---|---|---|---|---|---|
| first GNN | no | 79% | 3.12 | 1.71 | 73% |
| + loss on row pairs | no | 82% | 2.98 | 1.69 | 72% |
| **+ place by total coupling = pair GNN** | no | **84%** | **2.95** | **1.67** | 73% |
| + place by gain instead | yes | 87% | 2.81 | 1.66 | 81% |
| + place by gain, before and after removing 1, 2, 4, 8 rows | yes | 92% | 2.68 | 1.64 | 90% |
| MLP with the same 5 places | yes | 90% | 2.87 | 1.70 | 88% |
| all inputs, width 64 | yes | 94% | 2.51 | 1.58 | 91% |
| teacher | – | 100% | 2.27 | 1.55 | 100% |

- **Why the gain was ruled out.** The top row of the first list is the teacher's first pick, and the top row of the
  second list its second. The 5 places need 5 gain evaluations; the teacher needs 8 to pick 8 rows, and its picks are
  better.
- What it does show: with the right information, a one-pass network can order rows very well, also on an unseen robot.
  So the missing part is information, not the one-pass form.
- **Without any learning:** sorting by the first gain gives 75% and 3.55 iterations with 8 rows. This is worse than ρ
  (3.05), because it picks copies.

### 4.4 Loss

First step, on the first GNN (straight validation, width 32):

| loss | pairs in order | top 8 found |
|---|---|---|
| teacher's picks, weighted by gain, near-copies left out (old) | 76.9% | 80.3% |
| the same, near-copies included | 77.1% | 81.7% |
| the same, all picks weighted equally | 72.4% | 83.3% |
| **row pairs (in the repo)** | **79.0%** | 80.9% |

Second step, on the pair GNN (straight validation, 82.6% and 82.7% without the change):

| change of the loss | pairs in order | top 8 found |
|---|---|---|
| pairs weighted by how wrong they are | 82.6% | 82.8% |
| pairs with an early pick weighted more | 82.4% | 82.5% |
| plus the old loss, weight 0.3 | 82.3% | 83.1% |
| plus the teacher's gains after 0, 1, 2, 4 and 8 picks as targets, weight 0.3 | 82.1% | 82.6% |
| the loss after every round, not only the last | 82.0% | 82.5% |
| plus pairs across the border of the teacher's first 8 | 81.8% | **84.0%** |

Losses that stress the top 8 find more of it, but order the rest worse, and did not save iterations.

### 4.5 Training and size

Pair GNN, straight validation. "Training systems" = pairs in order on the systems it was trained on.

| change | validation | training systems | weights | training time |
|---|---|---|---|---|
| none (width 32, 3 rounds, 30 epochs) | 82.6% | 85.0% | 18,497 | 12 s |
| **width 64** | **84.3%** | 88.0% | 71,809 | 18 s |
| width 128 | 84.4% | 89.1% | 282,881 | 27 s |
| 90 epochs | 83.9% | 88.4% | 18,497 | 35 s |
| **6 rounds** | **83.8%** | 87.4% | 34,241 | 19 s |
| 6 rounds with shared weights | 83.0% | 85.5% | 8,001 | 19 s |
| batch 64 instead of 256 | 83.4% | 86.7% | 18,497 | 45 s |
| normalised layers | 82.9% | 85.3% | 18,689 | 14 s |
| weights averaged over training | 82.6% | 84.9% | 18,497 | 12 s |

The small network was **too weak rather than overfitted**: it missed 15% of the pairs even on its own training systems.
From width 64 on the gap to the training systems grows, so more data becomes useful.

### 4.6 Structure and extra training systems

Balanced validation, one run each:

| version | pairs in order | it. 8 rows | 16 rows | weights | training time |
|---|---|---|---|---|---|
| ρ top-k | 55.8% | 3.00 | 1.80 | – | – |
| pair GNN | 83.0% | 3.01 | 1.84 | 18,497 | 13 s |
| width 64 | 84.2% | 2.96 | 1.79 | 71,809 | 18 s |
| width 64, direct comparison of every two rows | 84.5% | 2.95 | 1.82 | 73,305 | 34 s |
| width 64, 6 rounds | 85.3% | 2.94 | 1.75 | 134,017 | 31 s |
| width 64, elimination in the network's own order | 85.5% | 2.92 | 1.77 | 109,442 | 41 s |
| width 64, extra systems ×1 | 85.3% | 2.93 | 1.78 | 71,809 | 36 s |
| width 64, extra systems ×2 | 86.1% | 2.94 | 1.75 | 71,809 | 53 s |
| width 64, 6 rounds, extra systems ×2 | 86.9% | 2.85 | 1.74 | 134,017 | 89 s |
| width 64, learned sorting + coupling curve | 86.2% | 2.88 | 1.73 | 112,801 | 102 s |
| **the same with 5 rounds (best version)** | **87.0%** | **2.84** | **1.74** | 181,601 | 168 s |
| teacher | 100% | 2.53 | 1.65 | – | – |

**Learned sorting.** In every round the network computes 4 values of its own per row (a linear layer) and sorts the rows
by each.
- A row gets its 4 places as ln(1 + place), and separate messages from the rows above it in each sorting: Σ_i s_ri² g_ri
  φ_i with g_ri = 1 if the value of i is larger than that of r, else 0. It also gets the sums of s² above and below.
- Forward the comparison is exact, backward it has the gradient of a sigmoid (straight-through).

**Learned coupling curve.** The weight s² of a message is replaced by 4 learned functions Σ_p a_p s^(2p), with a_p > 0
and p = 1, 2, 4, 8, 32, 128, 512 (at width 32 only up to p = 32). So the network decides how much more a near-copy
counts than a weak coupling. The gain is such a function too, so the network may learn something similar by itself.

- At width 32 (straight validation, 82.6% without): sorting alone 83.4%, curve alone 83.8%, only the places 82.2%, only
  the separate messages 82.3%. The parts help little alone.
- **Price:** both need the couplings of all row pairs, so A_F has to be formed. The networks in the repo avoid that.

**Elimination in the network's own order.** After the last round the rows are eliminated in the order of the current
scores (one Cholesky factorisation of A_F, no gain computed). Each row learns how much of it is left and its new
couplings, then gets a second score.

**Extra training systems.** Copies of recorded training systems, labelled again by the teacher: in each a random share
(0–40%) of the contacts removed, and the mass and inertia of every body scaled by 0.5–2. Making 17,000 systems takes
about 5 s on the GPU.
- They also mean 2 or 3 times as many training steps. 3× longer training alone gave +1.3 points at width 32, so part of
  the gain may come from that.

### 4.7 Earlier in the session: the first GNN

Full numbers in `research_findings.md`, "First GNN for the row selection".
- **A better order did not save iterations at first:** 79% against 67% of the pairs (MLP), but the same iterations with
  8, 16 and 32 rows. The top 8 found stayed at 86–87%. Only the later versions, which find more of the top 8, save
  iterations.
- **Skipping near-copies** of rows already picked (s² > 0.9, plain / skipped, turning test): 3.09 / 2.76 iterations with
  8 rows, but 1.72 / 2.09 with 16. The teacher gets worse with both. A near-copy can still be a good pick later, so a
  fixed rule is not enough.
- The recorded float32 inertia is not exactly symmetric (1e-7), which the joint elimination amplifies to up to 1e-4 on
  TAROS. The GNN script symmetrises it; the teacher's labels do not (harmless).

### 4.8 Not tested, and limits

- **The two best ideas together** (learned sorting + coupling curve, with extra systems) were not trained; the run was
  stopped before its first result.
- **No version of sections 4.5 and 4.6 was run on test worlds**, on a robot left out of training, or timed.
- **Unseen robot:** no tested version without the gain improved the order there (72–73% on TAROS). The extra systems
  with changed masses were meant to help and still have to be tested on it.
- Mostly one training run per version. The validation worlds were used many times, so the best numbers are slightly
  optimistic.
- Recorded systems, not rollouts.
- Every system of the surface scenes still has 8 active contacts with no body and a zero Jacobian. They send no
  messages, but distort the inputs summed over a body and the world. Left in on purpose for now.
- The scripts of these experiments are not in the repo, except the pair GNN.

### 4.9 Ideas from the literature

Found by web search, summaries only.
- Networks that imitate algorithms struggle to compare close values ([2307.08874](https://arxiv.org/abs/2307.08874)).
  This fits our result that sorted places help.
- Differentiable sorting: [SoftSort](https://arxiv.org/abs/2006.16038). Basis of the learned sorting.
- Intermediate steps of the algorithm as extra targets ("hints"): [CLRS benchmark](https://arxiv.org/abs/2205.15659).
  Did not help here.
- Random inputs to tell equal nodes apart: [2210.10759](https://arxiv.org/abs/2210.10759). Did not help here.
- [Ridge leverage scores](https://arxiv.org/abs/1511.07263) for choosing columns of a matrix. Small gain as an input.
- A GNN that proposes an elimination order, with a Cholesky factorisation inside the training loop:
  [Factorization-in-Loop](https://arxiv.org/abs/2511.09093). It minimises fill-in, not iterations.

---

## 5. Next steps

1. **Fix the test set first.** Straight and turning worlds on both sides, for example test on worlds 0 and 3 of every 8
   and validate on 2 and
   5. Worlds 0, 8 and 16 have not been used to judge anything yet. Then retrain the MLP and the GNNs.
2. **Decide whether a network is worth it at all.** ρ top-32 needs fewer iterations than every network and has never
   been run in the engine. Compare Jacobi PCR, ρ 16 and ρ 32 in a rollout before building more.
3. If yes: train learned sorting + coupling curve + extra systems together, and test on unseen robots.
4. **Weight the training towards turning and hard systems**, where the teacher is clearly better than ρ.

Ideas that are still open:
- **A teacher that sees the right-hand side b.** The iterations also depend on b, but the Kaporin order does not, so
  with today's labels the input log |b| share cannot help. It needs labels from a search on the true iteration count
  (section 3.4), averaged over small changes of b, because without the noise such labels contain luck (1.59 against 2.14
  iterations). Input: the reduced b_F − A_FS A_SS⁻¹ b_S.
- **16 Kaporin rows with the 32-row shortlist** in the engine at 64 worlds, where the slowest world decides.
- **The 7% of systems that stay at the cap** with every rule (section 3.1).
- **Larger robots or piles of contacts**, where 8 to 32 rows are a small share of all rows.
- The literature was not searched for the greedy Kaporin row rule itself, so no novelty claim should be made yet.
