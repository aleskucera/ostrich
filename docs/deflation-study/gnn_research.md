# GNN research: choosing Z₂ for DPCR

Can a small GNN supply the deflation columns Z₂ that follow the joint/control block Z₁, so that they remove the
hardest stiff and soft modes together, also when the terrain touches the chassis? Written 2026-12-17, updated
2026-12-22. This replaces the network output and the loss proposed in `research_findings.md`, "Idea: learned
coarse vectors Z₂ from a GNN".

**Status (2026-12-22): no-go for a network that picks 8 rows.** Even the best 8 rows a search can find need more
iterations than ρ top-16, which costs almost nothing to set up (section 3.4). No network is in the engine or
trained on the new dataset. In the engine: the greedy Kaporin row search. In the repo: a dataset of 35,280 systems and
the go/no-go script. Full numbers: `research_findings.md`, last section.

**Summary**
- Z₂ should be **unit vectors on chosen contact rows**, with the Jacobi diagonal recomputed after the elimination.
  Such a row removes a stiff and a soft mode together. Predicting the entries of Z₂ did clearly worse.
- **Greedy Kaporin row search** is the best rule found for choosing the rows, and its row selection cannot break the
  factorization. In the engine it is 1.1–1.9× slower per step than ρ top-8 (8 rows). Its use is as the **training teacher**.
- **If a network is built, it should output one score per contact row** and learn the teacher's order with a ranking
  loss. In a pilot this generalised to unseen poses and to an unseen robot.
- **At runtime use ρ top-16.** It was faster than Kaporin rows in all 9 rollout scenes, at 1 and 64 worlds.
- **The only case left for smarter selection** is 16 rows with many worlds, where the slowest world decides.

**Notation**
- A = J M⁻¹ Jᵀ + C. S = the joint/control rows. A_F = the Schur complement on the n active
  contact rows after eliminating S. c = C + regularization.
- D = diag of the *current* Schur complement, so it changes with every eliminated row.
- s_ri = A_ri / √(A_rr A_ii), the normalised coupling of rows r and i, also taken from the
  current Schur complement. |s| = 1 means the two rows are identical.
- ρ_r = (A_rr − c_r) / c_r, the stiffness ratio (§4 `sec:z-rho`).
- "Iterations a / b" = mean / 90th percentile. Hard scenes = stairs, ridge, spike.

---

## 1. Greedy Kaporin row search

### What it is

The Kaporin number measures how far an SPD matrix B of size m is from a multiple of the
identity, using all eigenvalues instead of only the two extreme ones:

    log K(B) = m · log(trace(B) / m) − log det(B)

Take B = D^(-1/2) A_F D^(-1/2), the matrix PCR sees. Its diagonal is 1, so the trace term is
zero and only −log det(B) is left. Written per eigenvalue this is Σ (λ − 1 − log λ), which
**penalises both ends of the spectrum**: λ = 1 costs 0, λ = 5 costs 2.4, λ = 1e-5 costs
10.5. No eigenvectors are needed.

Eliminating row r and recomputing the diagonal lowers log K by exactly

    gain(r) = − Σ_{i≠r} log(1 − s_ri²)

Reason: each remaining diagonal entry shrinks by the factor (1 − s_ri²), and the A_rr that
leaves the diagonal product cancels the A_rr that leaves the determinant. The search is
then: **pick the row with the largest gain, eliminate it, update, repeat k times.** In words,
pick the row most strongly coupled to all remaining rows. It is the sequential version of the
strength rule (§4 `sec:z-strength`), which uses max_i |s_ri| and never updates.

### Why one row removes a stiff and a soft mode

Two contacts pushing the same body: A = [[1+c, 1], [1, 1+c]].
- Stiff mode (1, 1) with eigenvalue 2 + c, soft mode (1, −1) with eigenvalue c.
- Eliminate row 1. Row 2 is left with 1 + c − 1/(1+c) ≈ 2c.
- With the old diagonal 1 + c, PCR still sees ≈ 2c, a soft mode. With the recomputed diagonal
  it sees exactly 1. Both modes are gone.

So the number of rows needed is roughly the number of independent motions the contacts
resist, not the number of redundant contacts. The statement "each soft mode needs its own
dimension" in `research_findings.md` holds only if the diagonal is not recomputed. The engine
already recomputes it (`deflation_jacobi = "schur"`).

### How it was programmed

Offline version (float64):

```python
def greedy_kaporin(A, k):                  # A = A_F, the joint/control rows already eliminated
    S, free, rows = A.copy(), np.ones(len(A), bool), []
    for _ in range(k):
        d = np.where(free, np.diag(S), 1.0)
        s2 = S**2 / np.outer(d, d) * np.outer(free, free)   # squared couplings
        np.fill_diagonal(s2, 0.0)
        gain = -np.log1p(-s2).sum(axis=1)
        r = int(np.argmax(np.where(free, gain, -1.0)))
        S -= np.outer(S[:, r], S[r]) / S[r, r]              # eliminate row r
        free[r] = False
        rows.append(r)
    return rows
```

This listing picks the same rows in the same order as the experiment script (28 of 28
systems), and the gains add up to the drop in log K to 1e-10.

**In the engine** (`deflation_row_score = "kaporin"`, CUDA only, `src/ostrich/optim/deflation.py`): build A_F on all
active contact rows once per solve, then run all rounds in one kernel launch per solve, one thread block per world.
- A row is accepted only if its current diagonal is ≥ (1 + 1e-3)·c. The search therefore stops by itself when nothing is
  coupled any more (6.3–7.9 of 8 rows used on average, depending on the scene).
- The search writes its own pivots into L. Nothing is factorized again, so the fallback of ρ top-k is not needed.
- log K after the picks matches the float64 search within 0.03%; near-ties are broken differently.

An earlier prototype with 3 launches per round, as for a ρ-pivot, gave the timings on the GTX 1650 below. In float32 it
needed as many iterations as in float64 with the same evaluation (2.83 / 6 against 2.76 / 5 on hard scenes, 2.15 / 5
against 2.12 / 5 on easy ones).

### Is joint/control + greedy Kaporin rows a valid DPCR method?

**Yes, mathematically.**
- The columns are unit vectors, so this is ordinary row deflation. A bad choice of rows costs
  iterations, not accuracy.
- The rule uses only A_F. No robot, wheel or terrain assumption enters.
- E stays well conditioned: a near-copy of a chosen row loses its coupling after the update
  and is not picked. 90th percentile of the condition number of the scaled E with 8 rows, hard
  scenes: 4e4, against 2e5 for ρ-pivoting and 3e5 for ρ top-8.

**No, not as the method to run, because of its setup cost.** Each round needs all pairs of active rows: k·n² work in
total, where ρ-pivoting needs k·n, plus n² stored values. In rollouts on the RTX 3090, 8 Kaporin rows made a step
1.1–1.9× slower than ρ top-8.

Setup above plain joint/control DPCR, in µs per linear solve, on a **GTX 1650 laptop GPU**
(medians of 7 repeats, recorded systems, 3-launch prototype):

| scene | worlds | ρ top-8 | ρ-pivoted, 8 | **Kaporin, 8** | ρ-pivoted, 16 | **Kaporin, 16** |
|---|---|---|---|---|---|---|
| Jackal stairs | 1 | 34 | 125 | **314** | 216 | **577** |
| Helhest stairs | 1 | 42 | 148 | **497** | 251 | **906** |
| TAROS stairs | 1 | 58 | 298 | **756** | 565 | **1415** |
| Jackal spike | 1 | 40 | 148 | **390** | 278 | **756** |
| Jackal stairs | 64 | 379 | 1301 | **2931** | 2225 | **4758** |
| Helhest stairs | 64 | 389 | 1237 | **3403** | 2121 | **5751** |
| TAROS stairs | 64 | 931 | 4728 | **7589** | 7259 | **11507** |
| Jackal spike | 64 | 418 | 1226 | **2673** | 2124 | **4366** |

Setup + solve at one world, µs, with the engine's PCR (cap 26, tol = atol = 1e-3, mean of 8
systems per scene):

| scene | Jacobi PCR | DPCR | + ρ top-8 | + ρ-pivoted, 8 | + Kaporin, 8 |
|---|---|---|---|---|---|
| Jackal stairs | 626 | 621 | **542** | 649 | 822 |
| Helhest stairs | 500 | 541 | **393** | 448 | 803 |
| TAROS stairs | 944 | 1048 | **788** | 1107 | 1386 |
| Jackal spike | 1003 | 1090 | **788** | 1076 | 1339 |

- One PCR iteration costs about 40–70 µs at one world on this GPU. Eight Kaporin rows cost 280–700 µs more than ρ top-8,
  so they would have to save about 6–10 iterations. They save about 0.6 (section 3.1).
- With 64 worlds the slowest world sets the count, so better rows matter more. On Helhest stairs ρ-pivoting (3450 µs)
  beat ρ top-8 (3988 µs), but Kaporin (5622 µs) was slower than both. The other 64-world scenes ran to the cap of 26 with
  every rule, so their times do not compare the rules.

**Cheaper variants**
- Replace −log(1 − s²) by s². The gain becomes u_rᵀ (Σ_i u_i u_iᵀ) u_r, with u the row
  written in the robot's 9–18 degrees of freedom, so no pairs are needed. Offline, 8 rows:
  2.96 / 6 on hard scenes, the same as ρ-pivoting (3.00 / 6). Not timed.
- Blocks of 4 rows per round: 3.4 / 7, against 2.8 / 5 for one at a time.
- Searching only a ρ shortlist, and reusing the rows over several Newton iterations: next
  subsection.

### Faster version: ρ shortlist and one kernel

Prototype of 2026-12-18, not in the engine (the engine version searches all active rows). ρ finds the stiff rows, and the
greedy search only has to avoid the near-copies among them:

1. Take the 32 contact rows with the highest raw ρ (the score of ρ top-k, already in the engine).
2. Factor the joint/control rows and build the 32 × 32 matrix of A_F on the shortlist only.
3. Run all greedy rounds in **one launch**, one thread block per world, with the matrix in
   shared memory, instead of 3 launches per round. Each pick still updates this small matrix;
   that is what avoids near-copies.
4. Factor joint/control + chosen rows together, as for ρ top-k.

**The shortlist costs almost no quality.** Float64, stairs scenes of the three robots, mean /
p90 iterations:

| candidates | 8 rows | 16 rows |
|---|---|---|
| all active rows | 2.59 / 5 | 1.27 / 3 |
| 32 highest raw ρ | 2.62 / 5 | 1.36 / 3 |
| 24 highest raw ρ | 2.56 / 5 | 1.39 / 3 |
| 16 highest raw ρ | 2.74 / 5 | 1.68 / 4 |
| no search, ρ top-k | 3.41 / 7 | 1.62 / 4 |

**Setup + solve in µs, RTX 3090**, the engine's float32 PCR (cap 26). Setup is the whole
preconditioner update, so it is not comparable with the GTX 1650 setup table above. Mean of 24
recorded systems (1 world) or 6 batches (64 worlds):

| rule | Jackal stairs, 1 | Helhest stairs, 1 | TAROS stairs, 1 | Helhest stairs, 64 |
|---|---|---|---|---|
| ρ top-8 | 54 + 433 | 52 + 169 | 77 + 419 | 139 + 709 |
| ρ-pivoted, 8 (τ = 1e-3) | 122 + 467 | 124 + 159 | 179 + 443 | 278 + 403 |
| Kaporin, 8, all rows, one kernel | 152 + 375 | 230 + 160 | 354 + 390 | 496 + 425 |
| **Kaporin, 8, shortlist** | 114 + 408 | 115 + 159 | 173 + 386 | 236 + 415 |
| **ρ top-16** | **54 + 314** | **54 + 147** | **90 + 264** | **169 + 358** |
| ρ-pivoted, 16 (τ = 1e-3) | 188 + 327 | 189 + 150 | 286 + 263 | 438 + 291 |
| Kaporin, 16, shortlist | 133 + 380 | 134 + 148 | 229 + 284 | 304 + 297 |

- The shortlist halves the setup on Helhest and TAROS stairs, and makes Kaporin about as cheap
  to set up as ρ-pivoting with 8 rows and cheaper with 16.
- **ρ top-16 is still faster in total in all four columns** (confirmed in rollouts, see the conclusion). Going from 8 to 16 ρ rows adds
  2–13 µs of setup at one world; choosing 8 rows well adds about 60–95 µs.
- Jackal and TAROS stairs with 64 worlds are left out: they ran to the cap with practically
  every rule.

**Reusing the rows over Newton iterations does not pay off.** Keeping the rows and only
refactoring is cheap (about 30 µs on Jackal and Helhest, 55 µs on TAROS, one world), but the
rows go stale: only 9–42% of the rows chosen at the first iteration of a step are chosen again
at the ninth. A likely reason is that c changes between iterations (by more than 10× on 2–55%
of the rows, depending on the scene). Float64, stairs, search over all rows:

| rows chosen | iterations |
|---|---|
| Kaporin 8, every iteration | 2.80 / 6 |
| Kaporin 8, every 4th iteration | 3.38 / 7 |
| Kaporin 8, once per step | 6.18 / 12 |
| ρ top-8, every iteration | 3.46 / 7 |
| ρ top-16, every iteration | 1.86 / 4 |

(This table uses a different sample of systems than the shortlist table.)

**Open points**
- The shortlist version was only timed on recorded stairs systems. It refactors all rows at the end, and that failed for 2
  worlds in 6 batches with 16 rows on Jackal stairs. An engine version should extend the first factor, as the full search
  does now; then it needs no fallback and saves at most about 20–50 µs at one world.
- In float32 the Kaporin rows lose part of their advantage: 8 rows on Jackal flat need 10.2 iterations in the engine, 4.9
  in float64. Cause not proven (`research_findings.md`, last section).

### Conclusion

Use the search offline, as a reference for other rules and as the teacher of a network. At runtime prefer **ρ top-16**
(`deflation_strength_rows = 16`, `deflation_row_score = "rho"`). In rollouts of the 9 wheeled scenes it was faster than
Kaporin rows everywhere, and faster than ρ top-8 on 6 of 9 scenes at both 1 and 64 worlds. On Jackal with 64 worlds it is 5–7%
slower than ρ top-8 and causes more fallbacks. Ridge and spike were tested on recorded systems only (section 3.4).

---

## 2. Recommended GNN approach

How to build the network if the idea is taken up again. See "Is it worth building?" first.

### Prediction target

**One score per active contact row.** Z₂ = unit vectors on the rows with the highest scores;
the engine then factors, projects and recomputes the diagonal as for ρ rows.

Not recommended, each tested in section 3.2:
- **The entries of Z₂.** A soft mode needs an almost exact column: capturing 99% of a mode
  with λ = 1e-5 still leaves λ ≈ 1e-3. A unit vector is exact by construction.
- **Eigenvectors**, also with a loss on span(Z₂). Works for stiff modes, misleading for soft
  ones for the same reason.
- **Weights on body motions**, Z₂ = diag(w) J T. Cannot represent "one contact up, its
  neighbour down" when both contacts have nearly the same row of J.

A GNN also gives nearly identical contacts nearly identical outputs, so it cannot produce the
entries (1, −1) of a soft mode. Row selection avoids this: pick one of the two, drop the other.

### Architecture

**Graph: bipartite, contact rows ↔ motions.** Row nodes are the active contact rows. In the
original A the other side is the bodies. After the joint/control elimination the bodies are no
longer independent, so the other side becomes the robot's remaining motions (9 for Helhest, 10
for Jackal, 18 for TAROS). It is still the structure of J M̂ Jᵀ, with M̂ the inverse mass matrix
after the elimination.

**Message: squared couplings.** With u_r the normalised row in motion space (s_ri = u_r · u_i,
ignoring c):

    message(r) = Σ_i s_ri² φ(h_i)  =  u_rᵀ [ Σ_i φ(h_i) u_i u_iᵀ ] u_r

- The right-hand side is row → motions → row and never forms A.
- Squares do not change when a friction axis flips its sign, or with the choice of world or
  body frame.
- The two forms cost about the same when n ≈ (number of motions)², i.e. about 80–320 rows.
  At today's 60–200 rows the pairwise form is fine. The bipartite form pays off for more
  contacts.

**Inputs per row**, all dimensionless: log₁₀ ρ, a flag normal / friction, and the coupling
summaries Σ s², gain, max s². No pose, terrain, wheel or robot label, so that the network
cannot tie itself to one robot or to driving upright.

**Also give it the right-hand side b** (idea of 2026-12-22, not tested; the pilot did not have it). ρ and Kaporin look only
at A, but the iteration count also depends on b: a bad mode that b hardly contains does not need a row. The engine knows b
before it chooses the rows (`base_engine.py`, `_solve`: `compute_linear_system`, then `preconditioner.update`), and PCR starts
from x = 0, so b is the starting residual. The dataset stores b for every system.
- **Use the reduced b**, which is what PCR solves for: b_F − A_FS A_SS⁻¹ b_S, scaled per row, β_r = b_r / √A_rr. Update it with
  A_F after each pass.
- **Per row:** |β_r| / ‖β‖. **Global:** log₁₀ of ‖b_F‖ over the stopping threshold max(tol·‖b‖, atol). A small value means that
  few or no rows are needed.
- **Per pair:** s_ri β_r β_i. Flipping a friction axis changes the sign of both s_ri and β, so β alone must enter as |β_r|, but
  this product does not change. Its sum also has the cheap form Σ_i s_ri β_r β_i φ(h_i) = β_r u_rᵀ [ Σ_i φ(h_i) β_i u_i ].
- **It needs a teacher that sees b.** The order of the greedy Kaporin search does not depend on b, so with those labels the
  network has nothing to learn from it. Use rows found by search on the true iteration count (section 3.4).
- **Adjoint:** its right-hand side is different. With `adjoint.reuse_deflation_factor` it reuses the rows chosen for the forward
  b, which can cost iterations but not correctness.

**Layers** (as in the pilot): encoder MLP, 3 message-passing rounds with a residual update and
the mean over all rows as global context, readout MLP to one score. Hidden size 32.

**Selection in passes.** Pick 4 rows, eliminate them, recompute the inputs from the updated
A_F, pick 4 more with the same network. Within a pass, skip a row with s² > 0.9 to one already
picked. The second pass mattered more than message passing (section 3.3).

**Baseline to keep:** the same network with zero message-passing rounds (an MLP on the same
inputs). In the pilot it was almost as good.

### Loss

Ranking loss on the teacher's order t₁, t₂, …, t_T (Plackett–Luce, a sequence of softmax
choices), with z = the scores:

    L = − (1/T) Σ_j [ z_{t_j} − log Σ_{i ∈ R_j} exp(z_i) ]

R_j = the rows still available at step j: not yet chosen, and not a near-copy (s² > 0.9) of a
chosen row. Without the second condition the network is punished for picking the other half
of a pair, which is equally good.

- No eigenvectors, and no gradient through PCR or a Cholesky factorization.
- It cannot collapse to "change nothing", as the first learned preconditioner did
  (`docs/learned_preconditioner_feasibility.md`): some row must always rank first.

### Training process

1. **Record systems**: done. `test_scripts/deflation/record_row_dataset.py`, 35,280 raw systems of Jackal, Helhest and TAROS
   on flat, surface, stairs, back, tip, ridge and spike (Newton iterations 2, 6 and 15), in
   `data/baselines/row_selection/` (git-ignored). Each system is tagged with the solver that drove the rollout: Kaporin 8, ρ 16
   or the default Jacobi PCR.
2. **Label offline** in float64: eliminate the joint/control rows, run the greedy Kaporin search, store the order of the
   first k rows and their gains. Weight the loss by the gain, since left/right contacts often tie.
   If b is an input, label with the search on the true iterations instead (engine's float32 solver), averaged over a few small
   changes (about 1%) of the same b. Otherwise the labels contain luck: with 1% noise on b the best 8 rows found went from 1.59
   to 2.14 iterations.
3. **Make one training example per pass**: the original A_F with rows 1–4 as labels, and A_F
   after eliminating rows 1–4 with rows 5–8 as labels.
4. **Train**: AdamW, learning rate 3e-3 with cosine decay, batch 128, 50 epochs. At most a few
   minutes per network on the laptop GPU.
5. **Hold out a whole robot and whole poses**, not random systems, because neighbouring Newton iterations are nearly
   identical. Report results per driving solver: a deployed network drives a DPCR solver, and the Jacobi-driven systems are
   harder.
6. **Judge by** PCR iterations (mean, p90, share at the cap) with the engine's float32 solver,
   then by ms per step. Not by the loss.

To try after the pilot: second-pass examples that start from the network's own first picks
instead of the teacher's, so that it learns to correct its mistakes, and 16 rows.

### Is it worth building?

**Not with 8 rows, and probably not with 16 at one world.**
- **The go/no-go test failed for 8 rows** (section 3.4): the best 8 rows found need 0.5 more iterations than ρ top-16.
- **Little room with 16 rows.** The best 16 rows save 0.27 iterations over ρ top-16, 0.54 on hard systems, and the teacher
  itself already saves 0.44 on hard ones. One iteration costs 40–70 µs at one world (GTX 1650).
- **The inputs are not free.** Estimated from the measured parts (building G plus two gain rounds, GTX 1650): 120–260 µs at one
  world, without the network itself. At 64 worlds the estimate is equal to or above 8 ρ-pivots in all four scenes.
- **Where it could still win:** many worlds, where the slowest one decides, and larger robots or piles of contacts.

Suggested order, if the idea is taken up again:
1. Kaporin with 16 rows and the shortlist in the engine, 64 worlds, against ρ top-16. If the teacher does not win there, a network
   will not either. ρ-pivoting with a fixed 16 rows (τ ≈ 0) needs no new code and belongs in the same comparison.
2. Explain the systems that stay at the cap with every rule (section 3.1). They set the time with many worlds, and no choice of
   rows fixes them.
3. Repeat the go/no-go test on the Jacobi-driven systems and on a larger robot (the Jackal train).
4. Only then train a network. Start with the MLP.

---

## 3. Offline results

**Data (sections 3.1–3.3, before the new dataset).** 21 scenes: Jackal, Helhest, TAROS × flat, stairs, surface, back (upside down), tip
(rolled by 110°), ridge (chassis on a narrow box), spike (a thin box between the wheels). One
rollout of 1.2 s per scene, 600–960 recorded systems each.

**Method.** Unless stated otherwise: float64, joint/control rows eliminated exactly, PCR on
A_F until the residual is 1e-3 of the reduced right-hand side, cap 60. **These counts are lower
than the engine's**; section 3.1 is the link between the two.

### 3.1 The engine's float32 solver against float64, same rows

212 systems from the hard scenes, one at a time, the engine's `DeflatedPCRSolver` (cap 26).
The float64 column uses the same rows and the same stopping threshold.

| rows after joint/control | float32 mean / p90 | at cap | float64 mean / p90 | ≥ 26 |
|---|---|---|---|---|
| Jacobi PCR, no deflation | 15.4 / 26 | 41% | – | – |
| none (DPCR) | 9.7 / 26 | 12% | 9.3 / 22 | 7% |
| ρ top-8 | 5.4 / 14 | 7% | 3.8 / 8 | 0% |
| ρ-pivoted, 8 | 5.2 / 17 | 8% | 2.8 / 5 | 0% |
| **Kaporin, 8** | **4.8 / 12** | 7% | **2.7 / 5** | 0% |
| ρ-pivoted, 16 | 3.9 / 12 | 7% | 1.9 / 3 | 0% |
| **Kaporin, 16** | **3.7 / 7** | 7% | **1.6 / 3** | 0% |

- **About 7% of the systems stay at the cap whatever rows are chosen** (14 of 212 with 16
  Kaporin rows; 13 on Jackal, 1 on TAROS). In float64 the same rows converge in a few
  iterations.
- Likely cause: rounding. In these systems ε·‖|A_F||x|‖/‖b‖ is about 600 times larger than in
  the others (median 4e-5 against 6e-8), and the residual ends at about 3e-3. That estimate
  alone is below the tolerance, so the cause is not proven.
- Without those 14: ρ top-8 4.1 / 9, ρ-pivoted 3.9 / 8, Kaporin 3.5 / 8 with 8 rows; 2.5 / 6
  and 2.1 / 4 with 16. The order of the rules holds, the gaps are smaller than in float64.

### 3.2 What to predict, and which loss

**Type of output.** 87 hard systems, same number of columns k in the first five rows (median
15). Learned quantities were optimised directly for each system, an upper bound for a network.

| Z₂ | iterations |
|---|---|
| none | 10.3 / 23 |
| 3 motions per body (`stiffness_from_bodies`) | 4.9 / 13 |
| free entries of Z₂ | 5.2 / 13 |
| top ρ rows | 2.0 / 3 |
| **greedy Kaporin rows** | **1.4 / 3** |
| learned weight per row, diag(w) J T | 4.7 / 12 |
| learned weight and preconditioner per row, Kaporin loss | 3.4 / 6 |
| 8 rows only: top ρ | 4.4 / 11 |
| 8 rows only: greedy Kaporin | 3.0 / 8 |

**Loss.** 218 hard systems, about 40 candidate Z₂ each. Does the loss order them like the real
iteration count?

| loss | rank correlation | iterations of the candidate it picks (best possible 1.8) |
|---|---|---|
| span of the outlier eigenvectors | 0.43 | 3.4 |
| trace, soft end only | 0.52 | 4.5 |
| trace, stiff end only | 0.07 | 6.2 |
| trace, both ends | 0.61 | 4.1 |
| log condition number | 0.48 | 4.1 |
| Kaporin number | 0.48 | 4.2 |
| residual after 4 unrolled PCR steps | 0.77 | 2.3 |

- Unrolled PCR ranks finished candidates best, but as a training signal it did not work: it
  overfitted to the right-hand sides it was given (6.2–7.1 iterations from a start of 4.9), and
  rows picked with it were bad (7.7).
- The Kaporin number ranks arbitrary Z₂ only moderately. It is good **for choosing rows with a
  recomputed diagonal**, which is how it is used here.

**Rules for choosing 8 and 16 rows** (212 hard and 279 easy systems):

| rule | hard, 8 rows | hard, 16 rows | easy, 8 rows |
|---|---|---|---|
| none | 10.1 / 25 | 10.1 / 25 | 4.5 / 8 |
| ρ top-k | 4.0 / 9 | 2.1 / 4 | 2.1 / 4 |
| ρ top-k, near-copies skipped | 3.5 / 6 | 2.8 / 6 | 2.5 / 6 |
| ρ-pivoted | 3.0 / 6 | 1.9 / 4 | 2.5 / 6 |
| coupling gain, one round, near-copies skipped | 3.7 / 8 | 2.8 / 5 | 2.4 / 6 |
| coupling gain, blocks of 4, near-copies skipped | 3.4 / 7 | 1.8 / 3 | 2.5 / 6 |
| **greedy Kaporin** | **2.8 / 5** | **1.5 / 3** | 2.1 / 5 |

A local search that swaps rows using the true right-hand side reaches 2.2 / 4 with 8 rows on
hard scenes. Little room is left above the greedy choice.

### 3.3 Pilot network

8 rows. Trained on **Jackal and Helhest in normal driving only** (flat, stairs, surface).
TAROS and the unusual poses were never seen. The network gets the pairwise s² as message
weights (the left-hand form in section 2). Two seeds averaged; differences of about 0.2 are
noise.

| method | ridge + spike, seen robots | TAROS, hard | TAROS, easy | back + tip, seen robots |
|---|---|---|---|---|
| ρ top-8 | 2.7 / 5 | 6.1 / 12 | 2.5 / 4 | 1.7 / 3 |
| ρ-pivoted | 2.2 / 4 | 3.9 / 8 | 2.2 / 4 | 1.5 / 3 |
| greedy Kaporin (teacher) | 2.1 / 3 | 3.7 / 7 | 2.2 / 4 | 1.4 / 3 |
| MLP, one pass | 2.8 / 5 | 4.9 / 9 | 2.6 / 5 | 2.1 / 6 |
| GNN, one pass | 2.8 / 5 | 4.2 / 8 | 2.0 / 5 | 2.1 / 5 |
| MLP, two passes of 4 | 2.4 / 4 | 4.1 / 8 | 2.2 / 4 | 1.5 / 3 |
| **GNN, two passes of 4** | **2.4 / 4** | **3.7 / 8** | **2.0 / 5** | **1.5 / 3** |

Trained on all poses of the two robots (3444 systems), two passes:

| method | ridge + spike, seen robots | TAROS, hard | TAROS, easy | back + tip, seen robots |
|---|---|---|---|---|
| MLP | 2.3 / 4 | 3.9 / 8 | 2.0 / 4 | 1.5 / 3 |
| GNN | 2.3 / 4 | 3.9 / 8 | 2.1 / 5 | 1.5 / 3 |

For this second table ridge, spike, back and tip come from the same rollouts as the training
systems, so only the TAROS columns test generalisation.

**Findings**
1. **It generalises.** Trained on normal driving alone, the two-pass GNN is close to the
   teacher on chassis contact, rollover and the unseen robot.
2. **Updating between passes matters more than message passing.** One to two passes gains up to
   0.8 iterations; MLP to GNN gains at most 0.4 with two passes, and nothing when trained on
   all poses.
3. **It does not beat ρ-pivoting in iterations.** Any advantage has to come from setup time,
   which has not been measured for a network.

### 3.4 Go/no-go test on the new dataset (2026-12-22)

672 DPCR-driven systems, 32 per robot and scene, the engine's float32 solver, 1% noise on the right-hand side.
"Oracle" = the best rows found by a local search on each system's true iteration count
(`test_scripts/deflation/row_selection_oracle.py`). Hard = plain DPCR needs at least 8 iterations.

| rows | all, mean | hard, mean / p90 | slowest of 64 worlds |
|---|---|---|---|
| ρ top-8 | 2.98 | 4.48 / 12 | 9.4 |
| Kaporin, 8 | 2.35 | 3.04 / 5 | 6.6 |
| **oracle, 8** | **2.14** | **2.72 / 5** | 7.1 |
| **ρ top-16** | **1.63** | **2.16 / 4** | 4.8 |
| Kaporin, 16 | 1.52 | 1.72 / 3 | **3.4** |
| oracle, 16 | 1.37 | 1.62 / 2 | 4.0 |

- **8 rows: no-go.** The oracle needs 0.50 more iterations than ρ top-16 (95% interval 0.36–0.64).
- **16 rows: little room.** The oracle saves 0.27 iterations (0.13–0.41), on hard systems 0.54 (0.26–0.82).
- Limits: a local search, so slightly better rows may exist; "slowest of 64" is resampled, not a rollout; the harder
  Jacobi-driven systems were not tested.

### 3.5 Limits of sections 3.1–3.3

- One short rollout per scene; neighbouring systems are similar.
- The network was evaluated in float64 only, not with the engine's solver.
- Timings are from a laptop GPU and from recorded systems, not from a running simulation.
- Section 3.1 covers only the hard scenes.
- The definition and use of the Kaporin number are from memory, and the literature was not
  searched for this row rule, so no novelty claim should be made yet.
- The scripts, recordings and trained networks of these sections are not in the repo.
