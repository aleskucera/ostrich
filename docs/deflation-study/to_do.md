# To do

Open issues found on 2026-11-27, when the in-engine figures (Figures 4, 5
and 7 of `latex-theory/`) were compared with the offline results and the
text.

## 1. The speed claim of §7.1 does not hold in the engine

§7.1 ("Evidence so far") says DPCR lowers the GPU time per solve at W = 1
from about 0.63 to 0.35 ms (obstacle) and from 0.84 to 0.51 ms (terrain),
taken from the offline Figure 3 (`fig:deflation-z-sources-time`). In the
engine (Figure 5, `fig:engine-time`), DPCR is slower per Newton iteration
than Jacobi PCR in 5 of 6 cases. Preconditioner setup + PCR solve, ms:

| scene | W | Jacobi PCR | DPCR | DPCR + 8 rows |
|---|---|---|---|---|
| terrain | 1 | 0.60 | 0.73 | 0.56 |
| chain | 1 | 0.61 | 0.91 | 1.06 |
| marv | 1 | 0.63 | 1.82 | 2.08 |
| terrain | 64 | 1.65 | 2.94 | 5.03 |
| chain | 64 | 1.85 | 4.48 | 6.86 |
| marv | 64 | 2.61 | 13.5 | 17.7 |

The setup is what is slow (0.2–15 ms; Jacobi about 0.01 ms). Offline,
Figure 3 treated the joint/control setup as nearly free. The solve itself
also gains less than the iteration counts suggest: on the chain, DPCR needs
1 iteration against 16, but its solve is only 2–3× faster.

To do:
- Profile the setup phase in `src/ostrich/optim/deflation.py` (row
  selection, A Z, Cholesky and E⁻¹ of A_SS, diag(A_F)) and find which part
  dominates and why it grows so steeply with W and with k (marv k = 120).
- Check whether the PCR solve has a fixed cost per solve that hides the
  saved iterations (e.g. it runs to the cap inside the CUDA graph instead
  of stopping early).
- Decide whether the setup can be done less often (once per time step
  instead of per Newton iteration, or reused as in
  `adjoint.reuse_deflation_factor`).
- Then rewrite the evidence and weaknesses of §7.1 from the engine numbers,
  not the offline estimate.

Data: `figure_scripts/engine_time.py` → `test_scripts/deflation/engine_dpcr.py`
(`forward_time`), GTX 1650 on AC power, commit d41c7f3. The run printed
four "Contact buffer overflowed" warnings (3340–3386 > 3328 contacts); the
contact buffer should be enlarged before the numbers are final.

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

## 4. Strength rows can make A_SS singular (hotfix in place, fix properly)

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
fallback yet.

Also seen: where it does not fail, "+ 8 rows" is worse than plain DPCR on
the tracked MARV (median relative residual 1e-2 vs 2e-4; p90 0.36 vs 0.02):
nearly dependent strength rows that pass the factorization still make E
badly conditioned.

To do:
- Fix it in the source instead of falling back: e.g. a selection rule that
  works on the Schur complement (pivoted / rank-revealing Cholesky of A_SS
  that skips a strength row whose pivot is below tol · E_jj, keeping it in F),
  or a cap on contact rows per rigid cluster. The pivot test is also the
  natural fix for the bad conditioning above.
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
