# To do

Open issues found on 2026-11-27, when the in-engine figures (Figures 4, 5
and 7 of `latex-theory/`) were compared with the offline results and the
text.

## 1. The speed claim of §7.1 does not hold in the engine (partly resolved)

§7.1 ("Evidence so far") says DPCR lowers the GPU time per solve at W = 1
from about 0.63 to 0.35 ms (obstacle) and from 0.84 to 0.51 ms (terrain),
taken from the offline Figure 3 (`fig:deflation-z-sources-time`). The first
in-engine run (2026-11-27, GTX 1650, commit d41c7f3) found DPCR slower than
Jacobi PCR in 5 of 6 cases, because the setup took 0.2–15 ms (Jacobi about
0.01 ms).

Since then the factorization was rewritten: `tile_cholesky` (91dae11) and
`factor_mode = "global_blocked"` for k without a fitting tile (MARV,
49b1f82). Rerun 2026-12-01, RTX 3090, W = 1 (data:
`latex-theory/presentation_figures/data.json`, key `time`). ms per Newton
iteration, setup + PCR solve; per step = whole engine step:

| scene | Jacobi PCR | DPCR (tri.) | DPCR + 8 rows (tri.) | per step: Jacobi / best DPCR |
|---|---|---|---|---|
| terrain | 0.005 + 0.46 | 0.031 + 0.49 | 0.059 + 0.21 | 8.6 / 5.2 |
| chain | 0.005 + 0.48 | 0.055 + 0.48 | 0.070 + 0.52 | 8.1 / 1.2 (2 Newton its vs 15) |
| marv | 0.005 + 0.57 | 0.79 + 1.30 (expl.) | n/a (no triangular) | 10.4 / 34.7 |

Resolved: the setup no longer dominates on terrain and chain (0.03–0.09
ms), DPCR + 8 rows beats Jacobi on terrain per iteration and per step, and
the run had no "Contact buffer overflowed" warnings.

Still open:
- MARV (k = 312) is still about 3x slower: setup 0.79 ms and a slower solve.
- The PCR solve has a fixed cost per solve that hides the saved
  iterations: plain DPCR's solve on terrain is 0.49 ms vs 0.46 for Jacobi
  despite fewer iterations, and on the chain 1 iteration costs as much as
  Jacobi's 16. Check whether it runs to the cap inside the CUDA graph
  instead of stopping early.
- W = 64 was not rerun after the new factorization; the steep growth with
  W of the first run (terrain 1.65 vs 5.03 ms, marv 2.61 vs 17.7) is
  unverified.
- Decide whether the setup can be done less often (once per time step, or
  reused as in `adjoint.reuse_deflation_factor`). Offline, reusing the row
  selection within a step failed on stairs (see `research_findings.md`).
- Rewrite the evidence and weaknesses of §7.1 from the engine numbers, not
  the offline estimate; report per step as well as per Newton iteration
  (the chain gains most through fewer Newton iterations).

## 2. On the chain, the engine's DPCR is a direct solve

The chain has no contacts, so "joint/control" covers every row (k = 72)
and the engine's DPCR solves the whole system directly. That is why it
reports 1 iteration in Figure 4 (PCR always runs at least one) and why its
gradient in Figure 7 matches the exact adjoint. Figure 6
(`fig:adjoint-chain-fd`) eliminates only the joint rows and iterates on the
control rows (the `joints_*` variant of `adjoint_articulated.py`), which is
the non-degenerate case. Figure 7's caption calls it the engine counterpart
of Figure 6, but on the chain the two compare different solvers.

To do:
- Add a joints-only option to the engine's deflation (e.g.
  `deflation="joint"`), so that the control rows stay in F, and rerun the
  chain in `engine_iterations.py`, `engine_time.py` and
  `engine_adjoint.py` with it.
- Until then, say in the text (and in the captions of Figures 4 and 7)
  that on the chain DPCR is a direct solve.

## 3. Offline and engine DPCR use different preconditioners

The offline DPCR of Figure 2 (`fig:deflation-z-sources`) and of §3.2 keeps
P = diag(A). The engine's DPCR uses P = diag(A_F)
(`LinearSolverConfig.deflation_jacobi = "schur"`, the default). So Figure 4
(`fig:engine-iterations`) is not a like-for-like counterpart of Figure 2.
The two preconditioners differ in the forward solve: §7.2 reports that
diag(A_F) keeps the obstacle median at 7 iterations but raises its 90th
percentile from 7 to 14. The shortened caption of Figure 4 no longer
mentions diag(A_F).

To do:
- Rerun the engine figures with `deflation_jacobi="full"` as well (or
  instead), so that the forward comparison with Figure 2 uses the same
  preconditioner.
- Decide which preconditioner the engine should default to: diag(A_F) is
  needed for the adjoint (§7.2), but may cost forward iterations.
- State the preconditioner in the captions of Figures 4, 5 and 7.

Partial evidence (2026-12-10, wheeled DPCR runs
`data/baselines/wheeled_dpcr8_{schur,full}`, 3 robots x 3 maps): the two
diagonals perform about the same, except Jackal on stairs, where diag(A)
hits the cap twice as often (11% vs 6%).

## 4. Strength and ρ rows can make A_SS singular (fixes in the engine, not the fastest option)

Found 2026-12-01 on the tracked MARV (`engine_scenes.py`, 48 track capsules
on FIXED track joints, k = 312 + 8). "DPCR + 8 rows" failed: the float32
Cholesky of E = A_SS hit a non-positive pivot, L became inf/NaN, and the
solves (and with default contact compliance also the state) went NaN.

Cause (diagnosed with the failing system, see below): after eliminating the
joint/control rows, the whole tracked MARV acts as one rigid body (each
capsule is held by a 6-row FIXED joint, the flippers by stiff velocity
control). Contact rows on one rigid body span at most 6 directions, so 8
strength rows contain 8 − 6 = 2 dependent combinations, held apart only by
their compliance (~1e-6, sticking friction). The scaled Schur block of the 8
rows had eigenvalues −1.4e-6 and 4.2e-5; E assembled in float32 was not SPD
even when analysed in float64. The picked rows do not couple in A at all
(s = 0); the dependence only appears in the Schur complement A_F. Earlier
picks on the same scene were pairs of the two end contacts of one capsule
(identical friction row along its axis, s = 0.999999), which fail the same
way.

What did not work:
- Contact compliance 1e-9 -> 1e-4: the failing rows are friction rows.
- Ignoring couplings s > 1 − 1e-4 in the strength score: still 10 failures
  on MARV (the dependence is not pairwise), and it changed the terrain picks
  (Helhest has pairs up to s = 0.999994 that factor fine).

Hotfix (src/ostrich/optim/deflation.py, `RowDeflation.update`): if the
factor fails for a world, that world drops its strength rows and is
refactored with the joint/control rows only (= plain DPCR), via
`wp.capture_if`, so it costs nothing when no factor fails. Terrain: 0
fallbacks (bit-identical); tracked MARV: 25 fallbacks in 50 steps, no NaN.
`strength_dropped` records which worlds fell back. No unit test forces the
fallback of the strength or ρ rows yet.

Also seen: where it does not fail, "+ 8 rows" is worse than plain DPCR on
the tracked MARV (median relative residual 1e-2 vs 2e-4; p90 0.36 vs 0.02):
nearly dependent strength rows that pass the factorization still make E
badly conditioned.

Update 2026-12-22 (`research_findings.md`, "In-engine row selection by ρ" and
the last section). Two selection rules in the engine work on the Schur
complement, accept no row whose pivot is close to c, and need no fallback:
- `deflation = "rho_pivoted"` (2026-12-10): pivots ≥ (1 + τ)·c_p. No failed
  factor on the 9 wheeled scenes at W = 1, but more iterations and a higher
  setup cost than ρ top-8.
- `deflation_row_score = "kaporin"` (2026-12-22, CUDA only): no failed factor
  caused by the row selection on the 9 scenes at W = 1 and 64, but 1.1–1.9x
  slower per step than ρ top-8.

The fastest rules, ρ top-8 and top-16, still rely on the fallback. On Jackal at
W = 64 it was used 7,772 times (flat) and 3,126 times (stairs) with 8 rows, and
14,030 and 6,361 times with 16.

To do:
- Make ρ top-k itself safe at little cost, e.g. skip a row whose pivot is
  close to c during the factorization instead of dropping all k rows, or cap
  the contact rows per rigid cluster.
- Try `rho_pivoted` and `kaporin` on the tracked MARV, where the problem was
  found (no such run is recorded).
- Consider reducing duplicate contacts at the source (two end contacts of a
  capsule line contact give the same friction row along the axis).
- Add a test that forces the fallback (two duplicate contact rows).
- In the write-up (§4.2): the strength rule's 2x2 argument holds in exact
  arithmetic; in float32 it needs a guard against (near-)dependent rows.

## 5. Is the adjoint error bound (§7.2, Proposition 1) new?

Added 2026-12-07. Proposition 1 (`prop:adjoint-bound`) bounds the gradient
error after m CG/CR iterations and shows that deflation never worsens the
bound. The proof uses standard tools (energy identity of the Schur
complement, deflation, Chebyshev bound), so the result may already exist,
possibly in other notation. Only a quick web search was done (2026-12-07);
none of the papers below has been read for this question. Until this is
settled, do not call the result new.

What to look for, by part:
- (a) ‖δw_dyn‖²_M = ‖δw_con‖²_A − ‖δw_con‖²_C: the error of the primal
  unknown, recovered by back-substitution from an inexact Schur complement
  solve. The most likely part to be known.
- (b) the starting error fᵀ(M̂⁻¹ − K⁻¹)f after eliminating a block of rows.
- (c), (d) the combination: a bound on the recovered primal unknown (here
  the gradient) under a fixed iteration budget, with and without deflation.

To do:
- Read Jiránek & Rozložník, "Maximum attainable accuracy of inexact saddle
  point solvers", SIAM J. Matrix Anal. Appl. 29(4), 2008, pp. 1297–1321
  (symmetric case), and "Limiting accuracy of segregated solution methods
  for nonsymmetric saddle point problems", J. Comput. Appl. Math., 2008
  (https://www.sciencedirect.com/science/article/pii/S0377042707001720).
  They analyse the back-substitution step of the Schur complement method,
  our w_dyn = d − M⁻¹Jᵀw_con. Check whether they also cover a nonzero
  C block and errors from early stopping, not only rounding.
- Check the survey Benzi, Golub & Liesen, "Numerical solution of saddle
  point problems", Acta Numerica 2005 (Schur complement reduction), and
  follow its references on inexact Uzawa methods.
- Deflation side: Tang, Nabben, Vuik & Erlangga 2009 (`tang2009comparison`)
  and Nabben & Vuik on deflation vs. coarse grid correction, for (d) and for
  deflation seen as a Schur complement.
- Adjoint side: "Inexact Adjoint Gradients and Directional Tolerances for
  Full-Potential Airfoil Optimization" (arXiv:2605.17599), Ehrhardt &
  Roberts (`ehrhardt2023analyzing`), and papers that cite them, for bounds
  on the gradient in terms of an inexact adjoint solve.
- Record the result in `research_findings.md`, then update the last item of
  "Limits of the bound" and "Scope and prior art" in §7.2: cite the source
  if the result is known, or say what is new.

## 6. k sweep: how many extra rows, and can a small decision tree choose k?

Background (`research_findings.md`, "In-engine row selection by ρ",
2026-12-10): on the wheeled baselines ρ top-8 is at least as good as
strength top-8, and the ρ-pivoted rule at τ = 1e2 needs more iterations
because it picks only 1–5 rows. More stiff rows, even redundant ones, seem
to reduce iterations, but the iterations-vs-k curve was never measured.

Offline experiment on the stored systems (`data/baselines/wheeled*/`):
- For each sampled NR system, sweep k ∈ {0, 2, 4, 8, 12, 16} with ρ top-k
  (and fixed-count pivoting for comparison), Jacobi on diag(A_F), cap 26,
  tol/atol 1e-3, float32; record PCR iterations and A_SS failures.
- Oracle k per system: argmin of setup(k) + iterations(k) × cost per
  iteration, with setup(k) and the per-iteration cost from the engine
  timings (`engine_dpcr.py time`).
- Train a depth-3 decision tree to predict the oracle k (or k bucket) from
  cheap pre-selection features: ρ histogram of the contact rows (counts
  above 1, 10, 1e2, 1e3), max ρ, number of bodies with stiff contact rows,
  ‖b‖/atol, previous NR iteration's PCR iterations and k, NR iteration
  index. Validate leave-one-robot-out.
- Baselines the tree must beat: the best constant k (overall and per
  robot), the rule k = min(#{ρ > τ}, k_max), and the pivoted rule's own
  count.

Things to keep in mind:
- In the engine, unused slots still go through the k_max factorization, so
  a smaller k saves setup time only with several compiled k sizes and a
  graph-conditional branch (`wp.capture_if`). Gain is bounded by the setup
  share (~0.05 of ~0.25 ms per Newton iteration on terrain).
- Even without a tree, the curves decide the default k and whether
  "more stiff rows help" saturates.
- Record results in `research_findings.md`.

## 7. Time the direct Cholesky baseline on all 9 wheeled scenes (done at W = 1, RTX 3090)

The baseline DPCR has to beat: solve the whole A by Cholesky, no Krylov
iterations. Implemented 2026-12-13 (f292492), timed 2026-12-14 (eb91220):
- `linear.solver = "cholesky"` (`src/ostrich/optim/direct_cholesky.py`):
  active rows moved to the front per world, dense active block assembled
  (identity on the padding), blocked Cholesky in B x B tiles from global
  memory over the world's active blocks only, blocked forward/back
  substitution, `cholesky_refine_steps` (default 1) of iterative refinement.
  The factor runs in the preconditioner phase. Graph capturable; also used
  by the adjoint. Tests: `tests/test_cholesky_solver.py` (16 pass).
- `cholesky_precision` defaults to **float64**: float32 Cholesky of the
  whole A breaks down on the wheeled systems (Jackal stairs: cond(A) 1.8e11,
  cond(D A D) 3e7 > 1/eps; LAPACK spotrf fails too, with or without Jacobi
  scaling). The exact solution rounded to float32 is fine (rel. residual
  1.7e-4), so only the factorization needs float64. DPCR avoids this
  because it factors only A_SS.
- Float64 entries are assembled from the float32 J, M⁻¹, C. Block size:
  the kernels ask for ~6 B x B tiles of shared memory (Warp only warns and
  returns garbage if that does not fit), so B = 40 for float64, 64 for
  float32 on an RTX 3090.
- Accuracy on Jackal stairs (0.6 s, 60 sampled systems, vs float64 solve):
  rel. error median 1.9e-3 with 0 refinement steps, 2.1e-5 with 1.

**To run:** `PYTHONPATH=. .venv/bin/python test_scripts/deflation/time_wheeled.py`
(all 9 scenes, 6 variants: Jacobi PCR, DPCR + 8 strength rows, DPCR + 8 ρ
rows, ρ-pivoted, Cholesky refine 0 / 1). Results are merged per scene into
`data/baselines/wheeled_timing.json`; `--robot` / `--map` run a subset.
Takes ~17 min, so run it in the background. The rollouts are CUDA graphs and
the model is built once per scene.

**Result** (all 9 scenes; ms per step, CUDA graph, RTX 3090, W = 1; fastest
in bold; Newton = mean iterations per step, Cholesky r0; factor = Cholesky r0
setup per Newton iteration). Full tables and discussion: `research_findings.md`,
"Direct Cholesky of the whole A as the baseline DPCR has to beat".

| scene | Jacobi PCR | DPCR + 8 strength | DPCR + 8 ρ | ρ-pivoted | Cholesky r0 | Cholesky r1 | Newton | factor (ms) |
|---|---|---|---|---|---|---|---|---|
| helhest flat | **5.1** | 6.4 | 6.3 | 9.8 | 6.4 | 7.4 | 14.8 | 0.19 |
| helhest surface | 18.3 | 15.9 | **15.4** | 19.2 | 25.7 | 27.7 | 16.0 | 0.66 |
| helhest stairs | 9.5 | 6.6 | **6.0** | 9.9 | 10.7 | 12.6 | 15.5 | 0.37 |
| taros6 flat | **4.3** | 9.4 | 9.6 | 14.0 | 16.2 | 19.2 | 16.0 | 0.69 |
| taros6 surface | 18.3 | 11.6 | **11.4** | 15.2 | 40.2 | 46.1 | 16.0 | 1.77 |
| taros6 stairs | 14.8 | 8.4 | **8.3** | 12.1 | 25.0 | 29.3 | 15.9 | 1.12 |
| jackal flat | 6.0 | 4.7 | 3.1 | 7.1 | **2.75** | 2.9 | 8.7 | 0.20 |
| jackal surface | 16.1 | 8.3 | **7.5** | 11.9 | 18.0 | 20.8 | 16.0 | 0.65 |
| jackal stairs | 7.8 | 6.5 | **6.4** | 9.4 | 9.9 | 12.0 | 13.8 | 0.38 |

DPCR + 8 ρ rows beats the float64 Cholesky by 1.6–3.5x on 7 scenes, ties on
helhest flat and is slightly behind on jackal flat (about 10%, close to the
noise). The factorization makes the difference.

**Still open:**
- A GPU with fast fp64 (A100/H100, 1/2 of the fp32 rate instead of 1/64):
  could change the conclusion.
- The factor time with `cholesky_precision="float32"` on the 3090: numerically
  unusable here, but it shows how much of the cost is the fp64 rate.
- W = 64: with one world, one SM does the whole factorization.
- Why Newton stays at or near its cap even with direct solves (finding 2).

## 8. Large scene: a train of 5 Jackal modules (median n > 500)

Wanted: one scene with median n > 500, a joint/control block below 320 rows
and no engine or friction-model change. The 9 wheeled scenes reach a median n
of at most 221 (TAROS surface). Prototyped 2026-12-16; since 2026-12-17 the
robot is a demo, `examples/jackal_train/` (1 to 7 modules, `num_jackals=5`;
build it here with `create_jackal_train_model`). The table below is from the
prototype, which drove every module at the same wheel speed. The demo steers
each module towards the one ahead (otherwise the train jackknifes), lets
neighbouring modules collide, and uses the Newton settings of `jackal.yaml`
(12 iterations, line search); its median n at 5 modules is 550–573.

**Robot.** Five Jackal modules (`JackalConfig`: chassis + 4 driven wheels
each, 20 wheels in total), module spacing 0.55 m, neighbours joined by a
passive ball joint halfway between them at wheel-axle height. One
articulation, root free joint on the front module. Inspired by the Genbu robots (Kimura
and Hirose, IROS 2002: modules with active wheels, passive joints), not a
copy of them. The hitches couple the modules, so A does not split into
independent blocks as it would with five separate robots.

**Prototype run.** Surface map, front module at (1.5, 0), 1 m/s wheel speed
with the Jackal ramp, dt 0.02, 100 steps, W = 1; engine settings of the other
9 scenes (contact reduction `cluster`) except `contacts.max_per_world` 512
instead of 256. It drives about 1.6 m in 2 s.

| modules | median n | p10–p90 | joint + control rows | DPCR factor k |
|---|---|---|---|---|
| 4 | 453 | 262–482 | 105 | 113 |
| **5** | **570** | 345–606 | **132** | **140** |
| 6 | 642–672 | 430–708 | 159 | 167: `triangular` mode does not fit |

**To do:**
- Add it to `dump_wheeled_systems.py` / `time_wheeled.py` as a tenth scene
  (with the demo's steering, which reads the state every step), with varied
  worlds (`world_variation`) like the others. The spawn height is
  the highest mesh vertex under the whole train, so it drops at the start;
  check how much of the low end of n comes from that.
- Size the contact buffers for it (prototype: `rigid_contact_max` 2048 and
  160k reducer slots per world) and check W = 4, 16, 64 with the overflow
  guard before any timing.
- Then time Jacobi PCR, DPCR + 8 ρ rows and Cholesky refine 0 with
  `time_multiworld.py` and add the results to `research_findings.md`.
- Done 2026-12-17 at W = 1: scaling curve over 1 to 7 modules
  (`time_jackal_train.py`; `research_findings.md`, "Scaling with robot size").
