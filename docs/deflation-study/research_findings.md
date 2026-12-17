# Research findings

Prior work found while writing up the deflation study. Short notes, with
how each item relates to our setup and where it could go in
`latex-theory/`.

## AGX Dynamics (Algoryx): split direct/iterative solver

Researched 2026-10-25 from the AGX user manual and the Momentum docs. The
full papers have not been read yet.

**What AGX does**
- The default solver is a "split" solver that runs three passes per step:
  1. Direct: ordinary constraints (hinges, prismatics, …) and all contact
     *normal* forces.
  2. Iterative: *friction*, with the normal forces from pass 1 fixed. The
     docs describe Projected Gauss–Seidel (implied, not stated outright).
  3. Direct again: constraints and normals, with the friction forces from
     pass 2 fixed.
  The Momentum docs describe the order slightly differently ("all joints
  are first solved directly, and then in a last pass, the normal and
  frictional contacts are solved"), so the details vary with page and
  version.
- The docs claim residuals at least 100× smaller than the purely
  iterative solver, and stable mass ratios up to about 1:100,000.
- Direct solver: a block-pivot QP/LCP method ("similar to Newton–Raphson
  without damping or line search"). It runs on their own sparse
  symmetric-indefinite factorization (SABRE, BLAS-3). It is robust for
  high mass ratios and many joints, and slow for piles and
  volume-filling scenes.
- The solve type (direct, iterative, or both) can be set per joint and per
  contact material. The docs call "direct for everything, including
  contacts" the most stable and accurate setting, and recommend iterative
  for large stacking scenes.
- Foundations: Lacoursière's SPOOK stepper (Lacoursière & Linde), with
  regularized, compliant constraints plus a "stable direct-iterative
  splitting scheme". The regularization plays the role of our C in
  A = J M⁻¹ Jᵀ + C.

**How it relates to our setup**

| | AGX split solver | Our joint/control deflation (DPCR) |
|---|---|---|
| Solved exactly | joints + contact normals | the 18 joint/control rows |
| Solved iteratively | friction (PGS) | all contact rows, normals included (PCR) |
| Coupling | block Gauss–Seidel-style passes between separate solvers, each with the other's forces fixed | Galerkin projection inside one Krylov solve; PCR runs on the exact Schur complement of the joint block |
| Exact part exact for the coupled system? | only once the passes agree | yes, at every iterate (Zᵀr = 0) |
| Complementarity | inside the solvers (pivoting, projection) | in the outer Newton loop; each linear system is SPD |
| Direct alternative | sparse factorization of the full system | body-space Woodbury, a 24×24 Cholesky (step 2c) |

- **Same structural insight:** solve stiff, always-active articulation rows
  directly and contact rows iteratively. AGX (and Tomcin et al. 2014:
  "iterative for contacts, direct for articulation") reached it on
  engineering grounds. Our step 1c reached it from linear algebra:
  joint/control was the best cheap Z (19 → 7 iterations on obstacle,
  29 → 12 on surface).
- **Different coupling:** AGX alternates between solvers, i.e. a
  multiplicative block splitting. We fold the direct part into the Krylov
  method as a projection. This is a third option next to the projection
  (deflation) and additive two-level forms in chapter 3.
- **Different split of the contact rows:** AGX puts the normals in the
  direct part. In our data the friction rows have the extreme compliances
  (c from 1e-6 to 3e6), and these limit the accuracy of the body-space
  solve. A Z that also covers the normal rows is close to our
  "joint/control + k_c contact rows" variant (`deflation_rowsel.py`).
- **Same pull towards direct solves:** AGX defaults to direct for
  robustness. This is consistent with our steps 2c and 2d, where a direct
  body-space solve beats every PCR variant at Helhest scale and gives an
  accurate adjoint.

**Possible use in the write-up:** a related-work paragraph in §3 (hybrid
methods) or §4 (next to the joint/control Z source).

**Related papers to read before citing**
- C. Lacoursière, *Ghosts and Machines: Regularized Variational Methods for
  Interactive Simulations of Multibodies with Dry Frictional Contacts*,
  PhD thesis, Umeå University, 2007. The source of SPOOK.
- Peiret et al., "Schur Complement-based Substructuring of Stiff Multibody
  Systems with Contact", ACM TOG 2019. It combines a direct subsystem solve
  with an iterative interface solve, which is closest to our
  static-condensation reading of joint/control deflation.
- Tomcin et al., Eurographics 2014, on hard articulation constraints with
  contacts (direct for articulation, iterative for contacts).

**Sources**
- AGX user manual, overall structure:
  https://www.algoryx.se/documentation/complete/agx/tags/latest/doc/UserManual/source/overall_structure.html
- AGX, creating stable simulations:
  https://www.algoryx.se/documentation/complete/agx/tags/latest/doc/UserManual/source/creating_stable_simulations.html
- Momentum, stable simulations:
  https://www.algoryx.se/documentation/complete/Momentum/source/Stable%20Simulations.html
- Lacoursière, SPOOK / split solver report:
  https://webapps.cs.umu.se/uminf/reports/2011/009/part1.pdf
- Peiret et al. 2019: https://doi.org/10.1145/3355621

**Is the AGX system matrix SPD? (2026-12-07)** AGX is closed source, so this
rests on the SPOOK report (read in part: §3, §13–16, appendices II–III), the
manual and papers by AGX authors/users, not on AGX code.
- *Constraint-space (Schur) matrix: yes.* A = G M⁻¹ Gᵀ + T, T the diagonal
  regularization, is "symmetric and positive definite" (SPOOK report,
  eq. 109). Same structure as our A = J M⁻¹ Jᵀ + C. PGS works on it
  matrix-free.
- *Matrix the direct solver factorizes: symmetric, but indefinite.* It is the
  un-reduced saddle-point matrix H = [M Gᵀ; G −T], factorized as LDLᵀ
  (manual: "sparse symmetric indefinite factorization"; Nordberg & Servin,
  arXiv:1611.03741, §4.2.2). With M, T > 0 its Schur complement is the SPD
  matrix above. The sign-flipped form [M −Gᵀ; G T] is positive definite but
  not symmetric.
- *Full Coulomb friction problem: no.* The bound μν couples friction to the
  normal force one way only, so the matrix W + Ũ is not symmetric and not
  even P0 (report, eqs. 84–88). In the split solver each subproblem avoids
  this: the direct pass has no friction unknowns (friction is on the
  right-hand side, eq. 96), and PGS projects onto the cone. We avoid it by
  freezing the friction weight w within a Newton iteration.
- *The split does not imply SPD.* The reason given for it is the large mass
  ratios of heavy machines, which need a direct solve for the joints.
- PGS for friction is now confirmed (report §16; arXiv:2501.05300 §2.2), not
  only implied. The report iterates on normals and tangents in the PGS pass;
  the manual describes friction with the normals as input.
- Not read: Lacoursière, Linde, Sabelström, "Direct Sparse Factorization of
  Blocked Saddle Point Matrices", PARA 2010 (paywalled), the factorization
  paper cited for AGX.
- Closer prior work than AGX: Newton's SCC solver, next entry.

## Newton: direct elimination of joint rows (Kamino SCC, LOX, STEEL)

Researched 2026-12-07 from a local clone (`~/newton`, commit 5b5c735b). Code
read, not run. Our vendored Newton (May 2026) contains none of this. Paths
below are relative to `newton/_src/solvers/`.

**SCC, Schur mode (closest to our DPCR)**
- `SolverKamino` in maximal coordinates, like ostrich. SCC = "Split Constraint
  Coupling", formerly "DVI"; opt-in, the default backend is PADMM. DVI was
  added 2026-07-23 (PR #3570), the Schur option 2026-09-09 (PR #4125,
  "experimental"). Main author: nvtw.
- Directly solved rows b: all kinematic joint rows **and** the joint "dynamics"
  rows (armature, damping, implicit PD drives), `kamino/_src/core/conversions.py`
  (`num_bilateral_cts`). The latter have the inverse joint inertia on the
  diagonal of D, like the compliance of our control rows. So b corresponds to
  our joint/control set.
- Iterated rows u: limits, contacts, joint friction and effort limits.
- Schur mode (`kamino/_src/solvers/scc/solver.py`,
  `_solve_with_bilateral_schur_complement`): Cholesky of D_bb per world, form
  S = D_uu − D_ub D_bb⁻¹ D_bu, iterate on S, one final solve for λ_b.
- Iteration on S: projected Gauss–Seidel (default), or APGD, an accelerated
  projected gradient method that applies S as an operator through the factor
  of D_bb, as DPCR does.
- Alternating mode (default unless the model has effort-limited PD drives):
  direct solve of b and projected sweeps on u in turn, close to AGX.
- The config docs say alternation converges "very slowly" when the rows are
  strongly coupled, which is why Schur mode exists. They name memory for the
  response matrices (rows b × rows u) as its cost.
- D_bb is nearly singular for closed loops in float32: they add a diagonal
  floor (7e-7 after scaling) and can detect and drop redundant joint rows.

**LOX (closest to our body-space hybrid)**
- Another experimental Kamino backend. It puts the joints into a body-space
  matrix M + h² ρ JᵀJ (ρ = augmented-Lagrangian penalty), factorizes it with
  dense Cholesky, and handles contacts by splitting iterations with projection
  (`kamino/_src/solvers/lox/system_kernels.py`). Same structure as our
  M̂ = M̃ + J_Sᵀ C_S⁻¹ J_S, but ρ is a solver parameter corrected by
  multipliers, not the physical compliance.

**STEEL**
- Reduced coordinates, so ordinary joints have no rows. Optional
  `enable_bilateral_preelimination` eliminates up to 8 loop-closure and mimic
  rows per articulation with a Schur complement, then PGS.

**System matrix fixed within a time step (PADMM, checked 2026-12-13)**
- Kamino is a GPU simulator (Warp, batched worlds). It does not change its
  system matrix within a physics time step. Read in our vendored Newton,
  `third_party/newton/newton/_src/solvers/kamino/_src/`:
  - Limit detection and collision detection run once per step, before the
    solve, and fix the active constraints (`solver_kamino_impl.py`,
    `_update_limits`, `_update_constraint_info`).
  - PADMM adds the proximal term D + (η+ρ)I and computes the Delassus matrix
    once, before its iteration loop (`solvers/padmm/solver.py`, `solve` →
    `_update_regularization`). Nothing in the loop changes it.
  - Friction is coupled to the normal force only through the de Saxcé
    correction, computed from the previous iterate's dual variables
    (`_update_desaxce_correction`). It changes the right-hand side, not which
    rows exist.
- Unlike ostrich, where the friction rows are gated on λ_n from the previous
  Newton iterate, so the active rows of A can change between Newton
  iterations in one step.

**What is not there**
- No gradients: the solver guide lists Kamino and STEEL as not differentiable.
- No deflation (no match for "deflat" in `newton/_src`), and no Krylov method
  on the Schur complement. Kamino has a conjugate residual solver, for the
  full regularized Delassus system inside PADMM.

**Consequence for us:** solving the joint/control rows directly and iterating
on the Schur complement, on the GPU and in maximal coordinates, is prior art
(public since 2026-09-09). Not covered by it: the adjoint under an iteration
cap, the Krylov/deflation form with a general Z, and the comparison of Z
sources.

## Is the strength-of-connection row selection (§4.2) original?

Researched 2026-12-07: about ten web searches, the papers below, and text
searches of the Newton and installed MuJoCo Warp / MJX sources. "Not found"
means not found in that search, not proof of absence.

**Short answer:** the strength measure is not new in physics simulation, not
even on constraint-space matrices. Using it to pick individual contact rows
for an exact solve was not found elsewhere.

**Closest prior work**
- **MGPBD** (Li et al., SIGGRAPH 2025, arXiv:2505.13390). AMG-preconditioned
  CG on the global XPBD system, i.e. constraint space, J M⁻¹ Jᵀ + compliance,
  the same form as our A. Drops weak connections by
  |A_ij| < θ sqrt(|A_ii| |A_jj|), θ = 0.1: **the same measure as our
  eq:strength**. Differences: soft bodies and cloth, collisions handled
  outside the linear solve, and the strength forms aggregates for a coarse
  space; it does not pick rows to solve exactly.
- **Preclik, Iglberger & Rüde**, "Iterative Rigid Multibody Dynamics",
  Multibody Dynamics 2009 (ECCOMAS). Classical AMG on the **contact impulses
  of rigid bodies**: "strong dependency and strong influence" choose the
  coarse variables. They report that it "does not work out well": high setup
  cost, and convergence "impeded by the large null space". They also demand
  few strong dependencies within the coarse set, the opposite of our rule,
  which picks strongly coupled rows together.
- **HPI-MBD** (Wang et al., Mathematics 14(13):2265, 2026). Multibody systems
  with joints, no contacts. Ruge-Stüben strength on the body-space block, not
  on the constraints; constraints are clustered by graph partitioning. Read in
  part.
- **Peiret et al. 2019; Liu & Andrews, Eurographics 2022 (short paper)**.
  Automatic partitioning into directly solved subsystems, per time step, by
  graph degree, number of edges or mass ratio, not by matrix entries.

**Engines**
- AGX: solve type set per joint and per contact material (see above).
- Unity Physics: direct or iterative solver assigned by the user.
- Newton: split by constraint type; no strength-based selection found.
- MuJoCo: one solver for all constraints; no strength, multigrid or deflation
  found in the documentation parts read or in MuJoCo Warp / MJX.
- Not checked: PhysX, Bullet, Drake, Chrono, Havok (partly closed source).

**What seems to be ours:** scoring contact rows by their strongest connection
and adding the top k_c to the exactly solved joint/control block, as unit
vectors in a deflated Krylov method, for rigid-body contact.

**Caveats for the claim**
- The "both rows of a pair must be eliminated" argument (§4.2) needs P = diag(A). With P = diag(A_F), the
  engine's default, eliminating one row of an isolated pair is enough: the
  other row's reduced diagonal a_rr(1 − s²) is then scaled to 1.
- The rule fails or hurts on the tracked MARV (to_do.md, item 4), for a
  reason close to what Preclik et al. report (dependent contact rows).

**In the write-up:** MGPBD and Preclik et al. are cited in §4.2 and §7.1, and
the "both rows" claim there is now limited to P = diag(A).

## Idea: body-space / constraint-space hybrid for better adjoint gradients

Discussed 2026-11-02. Tested offline 2026-11-12: see **Results** at the end
of this entry, which correct parts of the reasoning below (the role of the
subtraction, the ρ split rule, and which rows cause the amplification).

**Motivation.** The ostrich adjoint (`base_engine.step_backward`) computes
d = M̃⁻¹f, solves A w = J d with capped PCR and forms w_u = d − M̃⁻¹Jᵀw.
The subtraction amplifies the relative error of w by about the stiffness
ratio of the stiff rows (1/(mc) in the scalar example of §5.3), regardless
of which solver produced w. A full body-space solve removes the subtraction
(§5.3: 0% of draws > 10% error, vs ~40% for PCR on obstacle). However, it
needs c_i > 0 for every row, and a dense K costs (6N_b)³ once body–body
contacts fill it in. The hybrid moves only the rows that cause the
cancellation into body space.

**Construction.** Split the active rows into stiff rows S and soft rows F.
- Eliminate λ_S in body space. This gives a stiffened mass matrix
  M̂ = M̃ + J_Sᵀ C_S⁻¹ J_S (6N_b × 6N_b, SPD).
- Eliminate Δu. This gives a soft-row system A_F = J_F M̂⁻¹ J_Fᵀ + C_F
  (n_F × n_F), solved with PCR (matrix-free, one M̂ solve per product) or
  Cholesky.
- By Woodbury, A_F = A_FF − A_FS A_SS⁻¹ A_SF. This is **exactly the Schur
  complement that joint/control deflation (unit-vector Z) iterates on.** In
  the forward solve the hybrid and DPCR are the same Krylov method on the
  same matrix. They differ only in how A_SS⁻¹ is applied: DPCR uses a
  Cholesky factor of E = A_SS (n_S × n_S), the hybrid uses one of M̂
  (6N_b × 6N_b). The difference that matters is the adjoint formula.
- Hybrid adjoint: d̂ = M̂⁻¹f, A_F w_F = J_F d̂, w_u = d̂ − M̂⁻¹J_Fᵀ w_F,
  w_S = C_S⁻¹ J_S w_u. Multiplied out, w_u = K⁻¹f, so it is exact in exact
  arithmetic.

**Split rule.** Use the per-row stiffness ratio
ρ_i = (J_i M̃⁻¹ J_iᵀ) / c_i: the inertia part over the compliance part of
diag(A), both already computed during assembly. Rows with ρ_i ≫ 1 go to
body space; the rest stay in constraint space. Structure matters too.
Joints form a tree, and ground contacts touch only one body, so both keep
M̂ tree-sparse, which allows an O(N_b) factorization without fill-in
(Baraff-style). Body–body contacts close loops, so they are the natural
constraint-space rows. In Helhest every row is of the first kind, and the
hybrid reduces to full body space. Its regime is manipulation, piles and
self-contact.

**Hypothesized effect on gradient quality.**
- An error in w_F reaches the gradient as δw_u = −M̂⁻¹J_Fᵀ δw_F, so
  (relative error of w_u) ≈ ρ̂ × (relative error of w_F), with
  ρ̂_i = J_i M̂⁻¹ J_iᵀ / c_i ≤ ρ_i.
- Two effects: (1) the stiff rows leave the subtraction, because their
  forces come from a multiplication w_S = C_S⁻¹J_S w_u; (2) the soft rows
  become safer, because M̂ is "heavier" in the directions the stiff rows
  hold. In the scalar example with one stiff and one soft row on the same
  body, ρ̂_F ≈ c_S/c_F, which is below 1 if the split is right.
- With ρ̂ ≲ 1, the gradient error ≈ the PCR error, without amplification.
  Removing the stiff rows also conditions A_F well: joint/control DPCR
  needed 7–9 iterations, under the cap of 16. So PCR should converge to
  its tolerance, and **PCR vs Cholesky on A_F should make little
  difference.** Today both factors are bad at once: large ρ and capped
  PCR.
- With both parts direct, the hybrid is just K⁻¹f in another order: its
  gradient ≈ "body-space native". Then it is about cost and feasibility,
  not about better gradients than full body space.

**Solver choice per part.**
- M̂: always Cholesky. It is applied inside every PCR iteration, so an
  inexact inner solve would make the operator vary between iterations and
  require a flexible Krylov method. The adjoint reuses the factor.
- A_F: Cholesky if n_F is small, especially if it holds rows with large ρ̂
  that must stay there. PCR if n_F is large (piles, dense grasps).

**Open problems / limits.**
- Rows with c = 0 (truly rigid) cannot enter body space and have ρ = ∞.
  The hybrid does not fix them. One possible direction: project w_u onto
  the null space of the rigid rows instead of subtracting (not worked out).
- Relevant to Kučera's `exp/smoothed-gradients` branch (ca21b64). It
  lowers the adjoint's contact compliance to 1e-6, and says 0 is "exact".
  This raises ρ of the normal rows, so it probably worsens today's
  cancellation and pushes those rows towards c = 0.
- Prior art for the split itself: minimal coordinates with a Delassus
  matrix for contacts (Featherstone-style engines, Carpentier et al.) is
  the rigid limit of this split; AGX (direct joints, iterative contacts);
  Peiret et al. 2019 (substructuring); Baraff 1996 (linear-time Lagrange
  multipliers for trees). Not found in the literature: choosing the split
  by ρ_i to remove the adjoint cancellation, in maximal coordinates with
  compliant constraints.

**Cheapest test (offline).** Extend `test_scripts/deflation/adjoint_accuracy.py`
with the hybrid adjoint: put the joint/control rows (or the rows with ρ_i
above a threshold) into M̂, solve A_F in float32 with capped PCR and with
Cholesky, and add both as rows of the §5.3 table. Prediction: errors close
to "body-space native", and nearly equal for PCR and Cholesky on A_F. If
PCR and Cholesky differ a lot, ρ̂ is not small and the split threshold
needs tuning. A stronger test is to rescale the masses and compliances of
the recorded systems (mass ratio × stiffness ratio grid) and look for
regimes where full body space, the hybrid and constraint space each win.

**Possible use:** the core of a paper on "choosing the linear solver in
differentiable contact simulation", with the hybrid as the middle regime
that targets gradient quality (deflation only targets solve speed).

**Results (offline, 2026-11-12).** Script:
`test_scripts/deflation/adjoint_hybrid.py` (~20 s, CPU). The setup is the
same as in §5.3 / `adjoint_accuracy.py`: 25 systems per scene (the last NR
iteration of each step), 8 random loss vectors f each, all solvers in
float32 (the engine's precision). The reference is the float64 solution of
the same linear system, w_u = K⁻¹f. So this measures only the error the
linear solve adds to one adjoint step, not the true gradient of the
simulation (no linearization errors, no Newton truncation, no horizon, no
FD comparison). "Amplification" is the exact factor ‖M̂⁻¹J_Fᵀw_F‖/‖w_u‖.

Share of draws with > 10% error in w_u (median error in brackets),
obstacle scene:

| A_F solver | engine (S = none), amp ≈ 30 | hybrid S = joint/ctrl (18 rows), amp ≈ 2.5 |
|---|---|---|
| PCR cap 16 (engine today) | 42% (5.4e-2) | 2% (2.6e-4) |
| PCR cap 16 + 1 IR step | 38.5% (1.5e-2) | 0% (1.0e-5) |
| PCR cap 16 + 2 IR steps | 37.5% (1.1e-2) | 0% (8.4e-6) |
| PCR cap 32, no IR | 38.5% (1.1e-2) | 0% (3.0e-6) |
| PCR cap 48, no IR | 2.5% (3.3e-3; 42% > 1%) | 0% (3.0e-6) |
| Cholesky | 0% (8.2e-6) | 0% (2.3e-6) |
| Cholesky + 1 IR step | 0% (1.0e-7) | 0% (1.0e-7) |

Terrain scene, same rows: engine 25.5% → 4.5% → 4.0% | cap 32 4.0% |
cap 48 2.0% | Cholesky 0%; hybrid 2% → 0% → 0% | 0% | 0% | 0%. Other
splits (both scenes): S = all contacts (amp ≈ 10–12) and S = ρ > 1e2
(amp ≈ 7–8) give 0% with capped PCR. S = contact normals only changes
nothing (amp stays ≈ 30). Full body space (Cholesky of K) has median
2.8e-4 on obstacle, worse than the hybrid, because the sticking friction
rows put 1/c ≈ 5e5 into K.

Iterative refinement (IR) here works on the full adjoint KKT system
M w_u + Jᵀw = f, J w_u − C w = 0. The residual r1 = f − M w_u − Jᵀw,
r2 = −(J w_u − C w) needs only products (no C⁻¹, so it also works for
c = 0 rows). The correction is solved with the same split and solver and
added. A step contracts the error by η ≈ amplification × (relative
error of the inner solve), and converges only if η < 1.

Findings:
- **The subtraction alone is not the problem.** With an exact w (float32
  Cholesky of A), the engine's formula gives ~1e-5, and one IR step brings
  every variant to the float32 floor (~1e-7). This matches the known
  instability of the Sherman–Morrison–Woodbury formula and its known cure
  (see prior art below). The §5.3 sentence "The formula, not the solver,
  limits the accuracy" overstates it: the subtraction amplifies the solver
  error by ~20–60, and the capped solve combined with that amplification
  limits the accuracy.
- **IR does not rescue the engine under the iteration cap.** With capped
  PCR, η = 30 × (PCR error 0.1–0.4) > 1, so the corrections are as wrong
  as the original. IR is no better than giving PCR the same number of
  iterations, and worse than one long run (each IR step restarts PCR and
  discards its Krylov subspace, like restarted GMRES).
- **The hybrid makes the iterative regime work.** It lowers the
  amplification (30 → 2.5) and leaves a well-conditioned A_F (PCR
  converges in ~16–20 iterations, while the engine's A is not converged
  at 48). Result: 2% at the engine's budget, 0% with one IR step or cap 32.
- **Corrected split rule.** What matters is the share of the loss push a
  row group absorbs, not the per-row ρ_i. In Helhest the joints, which hold
  each wheel to the chassis in 5 of 6 directions, absorb most of a random
  push: moving the 18 joint/control rows cuts the amplification ~12×, more
  than any ρ threshold. Moving the contact normals does nothing. (A 1D toy
  with a single bar suggested the opposite, because the bar constrains only
  one direction.) The structural joint/control split is also the best in
  float32 precision: the joints' moderate c (≈ 0.011) keeps M̂ well
  conditioned, while the sticking friction rows (c ≈ 2e-6) are better left
  in constraint space, where a tiny c only adds to the diagonal.
- Caveat: the PCR helper stops at an absolute tolerance of 1e-5, so small
  IR corrections in the hybrid sometimes run 0 iterations. This understates
  IR there, and does not affect the engine rows (corrections ran all 16).

**Prior art for the amplification (found 2026-11-12).** The engine's
adjoint evaluates K⁻¹f = M̃⁻¹f − M̃⁻¹Jᵀ(C + JM̃⁻¹Jᵀ)⁻¹JM̃⁻¹f, i.e. the
Woodbury formula with base M̃, so the mechanism is known:
- E. L. Yip, "A note on the stability of solving a rank-p modification of
  a linear system by the Sherman–Morrison–Woodbury formula", SIAM J. Sci.
  Stat. Comput. 7 (1986) 507–513.
- B. Hashemi, Y. Nakatsukasa, "Instability of the Sherman–Morrison formula
  and stabilization by iterative refinement", arXiv:2510.01696 (2025). It
  gives the same mechanism: large intermediates and a small solution
  produce cancellation. Its fix is fixed-precision IR, where one step
  restores backward stability. Our data agree for direct solves.
- L. Shu et al., "Same Physics, Different Gradients: A State-of-the-Art
  Report on Differentiable Physics Simulation", arXiv:2611.12162
  (Nov 2026). It names convergence-aware adjoints (tolerance, conditioning,
  precision) as an open problem. In the part read, it does not discuss the
  dual (constraint-space) adjoint formula or this amplification.
- Not checked yet: whether Delassus-based differentiable engines (e.g. Le
  Lidec et al. 2024, Kamino) recover velocity gradients with the same
  subtraction. That decides how general the issue is.

**Updated publication view.** The amplification mechanism itself is not
novel, and for direct solvers the answer is "add one IR step". The open
problem is the budget-limited iterative adjoint: the textbook fix fails
(η > 1), and a structural split fixes it by making η small. Still missing:
the FD and optimization evidence inside the engine (a `src/` change), and
the check of other engines.

**Which simulators have the amplification, and when it hurts (2026-11-12).**
Checked from the papers: Simple (Le Lidec, Carpentier et al. 2024,
arXiv:2409.07107) and Nimble (Werling et al. 2021, arXiv:2103.16021) use
the same Woodbury-form structure as ostrich. Engines that solve the full
KKT system (Dojo, Belbute-Peres et al. 2018), work in primal space (MJX,
MuJoCo Warp, Brax), or differentiate solver iterations (Warp XPBD,
DiffTaichi, Qiao et al. 2021 reverse PGS) do not. Kamino is not
differentiable.

The structure is present when all three hold:
1. **The gradient is the derivative of the converged step solution**, not
   of the solver's iterations.
2. **The velocities are eliminated.** The engine solves a Schur-complement
   (Delassus) system for the constraint forces, then reconstructs the
   velocities or their derivatives as free motion + M⁻¹Jᵀ × (constraint
   quantity). Writing the system with constraint forces is not enough:
   solving the full KKT system jointly has no such subtraction.
3. **The derivative passes through that elimination.** The mode does not
   matter: ostrich does it in reverse mode (adjoint w_u = d − M⁻¹Jᵀw),
   Simple in forward mode (dv⁺/dθ = dv⁺/dθ|_λ − Δt M⁻¹J_cᵀ C A⁻¹ B(…)).
   The method does not matter either: reverse-mode AD of a forward pass
   λ = A⁻¹b, v = v_free + M⁻¹Jᵀλ produces the same adjoint formula.
   Rigid or compliant constraints do not matter (Nimble is rigid, ostrich
   compliant).

It damages the gradient only if, in addition:
4. **The constraint solve is inexact**: an iterative solver stopped by a
   cap or tolerance, low precision (float32), or both. Its relative error ε
   is what gets amplified.
5. **The amplification ‖M⁻¹Jᵀw‖/‖w_u‖ is large in the scene**: stiff
   constraints that absorb most of the loss push (joints in Helhest,
   clamping/sticking contacts). It depends on the scene and on the loss
   direction; ~20–60 on our systems.

The gradient error is then ≈ amplification × ε, and one IR step repairs it
only if that product is < 1.

| | 1 | 2 | 3 | 4 inexact solve | 5 large amp. | harmful? |
|---|---|---|---|---|---|---|
| Ostrich | ✓ | ✓ | ✓ adjoint | ✓ capped PCR, float32, GPU | ✓ joints | yes: 42% / 25% bad single-step gradients |
| Simple | ✓ | ✓ Delassus | ✓ forward mode | ✗ direct QR, likely float64 | possible | probably not |
| Nimble | ✓ | ✓ A = JM⁻¹Jᵀ | ✓ | ✗ direct pseudoinverse, likely float64 | ✓ clamping contacts (true value exactly 0) | probably not |

Not verified: the precision Simple and Nimble actually use (inferred from
their CPU C++ code bases, Pinocchio and DART), and other dual engines
(e.g. Jade). Publication angle: the structure is common in dual-formulation
differentiable engines and harmless with direct float64 solves. It becomes
harmful when such an engine moves to the GPU setting (float32, budgeted
matrix-free iterative solves), which is where ostrich is and where
Kamino-style engines are heading. A convincing demonstration outside
ostrich would run Simple's derivative formula with an iterative float32
solve.

**Claim for a paper (2026-11-12).** The hybrid combination of body space
and constraint space restores, in maximal coordinates with compliant
constraints, what minimal-coordinate engines get for free: the elimination
of the joints from the constraint system. And it does so without giving up
the maximal coordinates that GPU parallelism favours.
(Context: Simple and Nimble work in minimal coordinates, so their
constraint systems hold only contact rows. The joint-space mass matrix is
the rigid limit, c_joint → 0, of the hybrid's M̂ = M̃ + J_Sᵀ C_S⁻¹ J_S.
Engines that could benefit are maximal-coordinate dual engines: ostrich,
Kamino if made differentiable, SPOOK/AGX-style engines.)

**In-engine trajectory test of the adjoint solve (2026-11-13).** Script:
`test_scripts/deflation/adjoint_trajectory.py` (~25 s per scene, GPU +
CPU). It runs the real engine on the obstacle and terrain scenes (same
setup as `dump_linear_systems.py`: dt 0.03, 25 steps, wheel target 6.0,
default config), saves the rollout in a `TrajectoryBuffer`, and repeats
the backward pass on that one trajectory with different adjoint solvers.
Only the linear solve inside `step_backward` is swapped (the script
replaces `engine.cr_solver.solve`, rebuilds the dense active-set system
from `A.data`, solves it on the CPU and writes the result back). No change
in `src/`. The gradient is dL/d(wheel target velocity) at every step
before an end step T ∈ {5, 10, 15, 20, 25}. Losses: 8 random velocity
weight vectors at T (40 gradients per scene) and chassis x / y position
at T (10 gradients per scene).

Background: rerunning `tests/differentiable_simulator` at the production
PCR budget (16 iterations, tol 1e-5) passed 13 of 13 scripts with
unchanged gradients, but the adjoint PCR never reached the cap there (at
most 7 iterations), so those tests do not exercise the capped regime.

Harness checks (all pass): dense A vs the engine's matrix-free operator
3e-8; CPU port of PCR vs the engine's GPU PCR, gradient difference 2e-6;
elimination run to convergence in float64 vs the dense reference 7e-7.

*Result 1: error against the converged adjoint* (dense float64 solve of
the same adjoint systems). Whole horizon (all steps before T), default
forward pass, relative error p50 / p90, share of gradients with > 10%
error, worst cosine:

| adjoint solver | obstacle, velocity loss | obstacle, position loss | terrain, velocity loss | terrain, position loss |
|---|---|---|---|---|
| engine (GPU PCR, cap 16) | 2.2e-1 / 6.5e-1, 60%, 0.75 | 3.0e-2 / 3.7e-1, 30%, 0.91 | 1.4e-1 / 3.1e-1, 65%, 0.93 | 7.4e-2 / 4.9e-1, 40%, 0.93 |
| PCR cap 32 | 6.0e-2 / 3.2e-1, 45%, 0.84 | 9.3e-3 / 8.6e-2, 10%, 0.98 | 2.3e-2 / 7.5e-2, 5%, 0.99 | 2.1e-2 / 1.1e-1, 10%, 0.98 |
| joint/ctrl eliminated, P = diag(A), cap 16 | 9.3e-3 / 1.3e-1, 12%, 0.93 | 5.5e-4 / 5.3e-2, 10%, 0.995 | 1.6e-2 / 3.9e-2, 0%, 0.998 | 1.5e-2 / 9.8e-2, 10%, 0.98 |
| joint/ctrl eliminated, P = diag(A_F), cap 16 | 6.0e-4 / 1.6e-2, 0%, 0.997 | 2.7e-4 / 2.6e-3, 0%, 0.9998 | 4.4e-3 / 1.6e-2, 0%, 0.9995 | 8.8e-3 / 6.0e-2, 0%, 0.998 |

The engine's adjoint PCR reached the cap in 59% (obstacle) and 61%
(terrain) of the solves; with the elimination and diag(A_F) in 25% and
40%. A tight forward pass (`--forward tight`) gives the same picture.
Against the thresholds fixed before the run: claim 1 (the capped solve
makes the gradient materially wrong) holds, 30–65% of the gradients are
off by more than 10%. Claim 2 (the elimination repairs it at the same
budget) holds: no gradient above 10%, better than PCR with twice the
budget in every cell, median error lower by a factor 370 / 110 / 32 / 8
(the last, terrain position loss, misses the 10× mark; 10 gradients).
Single run; the forward pass is not bit-reproducible on the GPU, so
repeated runs change the numbers slightly.

*Result 2: error against finite differences* (`--fd`, tight forward pass,
one wheel target perturbed for all steps, eps 1e-2 and 1e-3, gradient
summed over steps). This was meant as a sanity check of the reference and
turned out to be the more important result:

- While the forward Newton loop converges (2–3 iterations per step), the
  converged adjoint matches FD to 0.1% for velocity losses. Control on
  the gradient tests' flat-ground scene
  (`--scene flat --fd --dt 0.01 --drive-velocity 3`): 0.0–0.1% up to
  T = 15. Correction (same day): these steps are free flight. The robot
  starts at z = 0.6 and the contacts detected before landing carry less
  than 0.005 N, so this does not validate the adjoint through contact.
- From the first step where Newton hits its iteration cap, which is the
  landing (step 5 at
  dt 0.03 and wheel target 6.0, in the obstacle scene and on flat ground
  alike; step 19 in the flat control), the converged adjoint departs from
  FD: 15–47% at T = 6, 57–65% at T = 8, 84–145% at T = 10–12 in the
  obstacle scene, where FD is still stable (eps 1e-2 and 1e-3 agree to
  12% or better). Later, and from T = 8 in the terrain scene, FD itself is unstable
  and cannot serve as a reference.
- The adjoint solver makes no visible difference there: reference, engine
  PCR and the elimination have the same error against FD (e.g. T = 8:
  0.569 / 0.540 / 0.569).
- Raising the Newton cap from 20 to 100 lowered the forward residual by
  a factor 10–100 but did not change the mismatch (ad-hoc run, not in the
  repo). So unconverged Newton iterations alone do not explain it. The
  cause is in the next entry.
- Position-loss gradients could not be validated: over these short
  horizons the FD values are at single-precision resolution (eps 1e-2 and
  1e-3 disagree), and where they agree (flat control, T = 15) the adjoint
  is 32% off.

Consequences for idea 7.2:
- The numerical claim is confirmed in the engine at trajectory level: the
  capped adjoint solve loses 20–60% against the converged adjoint, and
  the elimination with diag(A_F) removes that at the same budget. The
  diag(A_F) preconditioner is needed; deflation with diag(A) leaves
  10–12% bad gradients in three of four cells.
- The practical claim is not supported on these scenes. In the regime
  where PCR is capped, the converged adjoint is itself 50–100% away from
  FD, so repairing the linear solve does not bring the gradient closer to
  the true derivative. The capped-PCR regime and the regime where the
  adjoint is unreliable appear to coincide (both start when the wheels
  load up and Newton stops converging).
- Before 7.2 can claim better gradients, either the larger error has to
  be understood and removed, or a scene has to be found where the
  converged adjoint matches FD while PCR is still cut off by the cap.

Housekeeping: the two scratch scripts behind `tab:adjoint-elimination`
are now in the repo as `test_scripts/deflation/adjoint_equivalence.py`
and `test_scripts/deflation/deflation_forward_precond.py`; rerun
2026-11-13, numbers unchanged.

**Why the adjoint disagrees with FD once contacts carry load (2026-11-13).**
Investigation with ad-hoc scripts (session scratch, not in the repo), on
the flat-ground scene and the obstacle scene at dt 0.03, wheel target 6.0,
tight solver settings (200 PCR iterations, tol 1e-8, 20 Newton
iterations), single time steps, loss L = w·u⁺ with random w, gradient
w.r.t. the three wheel targets.

1. *The onset is the landing.* The first step with a loaded contact
   (480–580 N normal force) is step 5 at dt 0.03 and step 19 at dt 0.01;
   before it the largest normal force is below 0.005 N. All agreement
   with FD reported above is free flight. `test_helhest_gradient.py`
   (1 and 5 steps of 0.01 s from z = 0.6) runs entirely in free flight.
2. *The matrix of the Newton step is not the Jacobian of the residual
   once constraint forces are nonzero*, and the adjoint reuses that
   matrix. Test: reproduce one Newton step with an exact linear solve and
   compare the residual change along the step with the predicted −R. At
   λ = 0 the prediction is exact. At the exit iterates of loaded steps
   the dynamics rows are off by 41–77% of |R| (the mismatch vanishes when
   the pose is held fixed, so it is the dependence of the force
   directions and lever arms on the new pose, a term ∝ dt²·λ), and the
   normal rows by 15–28% (cause not isolated).
3. *Friction rows treat the weight w as a constant* (the code comments
   call this Picard / frozen), but for a sliding contact w is
   proportional to the slip speed. For the loaded sliding contacts at
   flat step 6, the velocity block of a friction row pair has singular
   values (1.064, 1.063) in the engine's matrix and (1.063, 0.000) in the
   FD Jacobian: the true rows do not respond to a change of slip speed
   along the slip direction, the engine's rows model sliding friction as
   viscous.
4. *Forward pass.* With this matrix Newton converges linearly and stalls:
   exit residual 1e-2 to 1e-3 after 20 iterations, 1e-3 after 100, 5e-5
   after 3000, never the 1e-6 requested. Exact dense linear solves give
   the identical residual history, so the linear solver is not the
   cause. With the FD Jacobian (friction lag frozen at the engine's exit
   lag) Newton reaches 1e-5 from the engine's exit iterate in 2–4
   iterations.
5. *Adjoint.* At that root, relative error against the gradient obtained
   by re-solving the step with perturbed targets:

   | step | IFT, FD Jacobian | IFT, engine matrix | engine `step_backward` | FD through `engine.step` |
   |---|---|---|---|---|
   | flat 4 (free flight) | 0.0% | 0.0% | 0.0% | 0.0% |
   | flat 5 | 0.1% | 58% | 58% | 26% |
   | flat 6 | 0.1% | 48% | 48% | 6% |
   | flat 7 | 0.2% | 70% | 70% | 77% |
   | obstacle 5 | 0.1% | 4.3% | 4.3% | 8.9% |
   | obstacle 6 | 0.1% | 6.5% | 6.5% | 10% |

   The implicit-function-theorem gradient is right when the matrix is
   the Jacobian. The engine's adjoint equals what its matrix implies, so
   its error comes from the matrix, not from the unconverged state. FD
   through the engine is also off, because the forward step is not
   converged; it is not a ground truth under load. Replacing one row
   group of the engine matrix by the true rows (flat 5 / 6 / 7): friction
   rows → 18 / 14 / 12%, normal rows → 29 / 32 / 51%, dynamics rows →
   54 / 46 / 68%. For this gradient the friction rows matter most.
6. *Friction above the Coulomb limit.* At the exit of loaded steps the
   contacts carry |λ_f| = 1.1 to 2.0 × μλ_n in all configurations, and
   still after 3000 iterations. Scaling |λ_f| of these contacts by 0.8 to
   1.2 leaves the friction-row residual unchanged to three digits: above
   the limit the rows constrain only the direction of the friction force
   (`gap` clamps at 0 and the weight divides by the unclamped lagged
   magnitude). The system with the lag tied is therefore degenerate
   there, which is why item 5 uses the lag-frozen system.
7. *Ruled out:* the adjoint linear solver, the forward linear solver, the
   `pose_vjp` switch. The `frozen` friction mode of the adjoint is worse
   (40–70% single-step error at flat step 5).
8. *Limits.* Five loaded steps in two scenes, one loss type, one
   parameter. Steps with all contacts sticking (flat 8, 9) could not be
   analysed this way: the FD-Jacobian root search diverged, although the
   single-step adjoint is also 28–45% off FD there. The cause of the
   normal-row mismatch is open. An A/B with `relaxation.friction =
   bilateral_patch` was inconclusive (adjoint off before landing too).

Consequence for idea 7.2: under load the dominant error of the gradient
is the linearization that the Newton step and the adjoint share, not the
adjoint's linear solve. The same linearization makes Newton hit its
iteration cap. The solver error that 7.2 removes stays second-order until
that is fixed.

**Scene check: contact-free articulated chains (2026-11-20).** Script:
`test_scripts/deflation/adjoint_articulated.py` (same harness as
`adjoint_trajectory.py`; ~2 min per comparison, ~25 min for the 12-link FD
check). Question: is there a scene where (a) the converged adjoint agrees
with FD and (b) the engine's adjoint PCR still hits the cap? Only there can
a better adjoint solve give a better gradient. Scene: N links in a row,
revolute joints (axis world x, so the chain swings in the y–z plane), pivot
fixed, no collision shapes, gravity, every joint velocity-controlled
(ke = 100), link masses alternating by a factor 1 or 100, dt 0.01, 40
steps, default config. Gradient: dL/d(joint target velocity) of every joint
at every step before T ∈ {5, 10, 20, 30, 40}. Losses: 8 random velocity
weights, tip y and tip z position (tip x has zero gradient; an earlier run
with tip x produced meaningless rows).

New solver variant: `joints_*` eliminates only the joint rows and iterates
on the control rows. Without contacts S = joint/control rows is every row,
so `elim_*` degenerates to a direct solve (0 iterations); `joints_*` is the
non-degenerate analogue of keeping contact rows in F.

*Result 1: against the converged adjoint*, velocity losses, whole horizon
(40 gradients), rel. error p50, share > 10%, adjoint PCR cap hits:

| adjoint solver | 6 links, ratio 1 | 6 links, ratio 100 | 12 links, ratio 1 | 12 links, ratio 100 |
|---|---|---|---|---|
| engine (PCR cap 16) | 5.7e-2, 20%, cap 99% | 3.1e-2, 2%, cap 86% | 7.1e-2, 32%, cap 100% | 5.4e-2, 18%, cap 86% |
| PCR cap 32 | 6.4e-3, 0% | 7.5e-3, 0% | 1.7e-2, 0% | 7.3e-3, 0% |
| joints eliminated, diag(A_F) | 9e-6, 0% (6 its) | 1.3e-3, 0% (5 its) | 1.4e-3, 0% (14 its) | 1.6e-3, 0% (6 its) |
| joint + control eliminated (direct) | 1e-6 | 1e-6 | 2e-6 | 1e-6 |

Forward Newton converges in 2–4 iterations at every step (no contacts).

*Result 2: against FD* (12 links, ratio 100, tight forward, eps 1e-2;
FD spread between eps 1e-2 and 1e-3 is 7–38%, so FD resolves a few %).
Velocity losses, relative error of the step-summed gradient:

| T | reference | engine | joints eliminated |
|---|---|---|---|
| 5–20 | 1.0–5.3% | 1.5–6.2% | 1.0–5.3% |
| 30 | 1.9–2.7% | 5.0–5.2% | 1.8–2.7% |
| 40 | 2.7–5.3% | 11.6–13.8% | 2.7–5.4% |

Tip z: reference 0.8–3.7% vs engine 1.8–7.4% (T ≥ 10). Tip y at T ≤ 10 and
tip z at T = 5: FD unusable (spread ≥ 0.45, or FD = 0). The 6-link FD
check gave the same picture at a smaller gap (reference ~1%, engine 1–4%).

Findings:
- **The gate passes.** Without contacts the linearization is right
  (converged adjoint within FD resolution), and the engine's adjoint PCR
  hits the cap in 86–100% of solves. At T = 40 the engine is 12–14% off
  FD, against 3–5% for the exact adjoint, so the solver error is visible
  against the true derivative and grows with the horizon.
- **Eliminating only the joint rows is as good as the exact adjoint
  against FD**, at 5–14 iterations. The engine's error grows with chain
  length (6 → 12 links: p50 5.7e-2 → 7.1e-2); the joints-only variant
  needs more iterations for the longer uniform chain (6 → 14), so the
  control block is not free either.
- **Position losses are limited by the absolute tolerance, not the cap.**
  Their adjoint right-hand sides are small (‖b‖ 5e-4 to 2e-2, vs ~0.4 for
  velocity losses), so atol = 1e-5 stops PCR at a relative accuracy of
  only 1e-2 to 1e-3: PCR cap 32 gives exactly the cap-16 numbers (12
  links, ratio 100: p50 3.5e-2, max 0.37, 20% > 10%). With deflation some
  right-hand sides fall below atol entirely and the joints-only variant
  returns a zero gradient (cosine 0). The engine uses the same atol. An
  absolute stopping test does not fit an adjoint solve, whose right-hand
  side scales with the loss; this is the "adjoint stopping test" item of
  §7.2 and needs a relative (or C⁻¹-weighted) criterion.
- Limits: one chain topology, one control gain, single runs, FD at
  float32 resolution (a few %). No contacts, so this shows the joint part
  of the claim only.

## Ostrich itself: GMRES on a non-symmetric A (branch `feat/stiffness-form`)

Found 2026-12-10 in the ostrich remote. Code read, and run on the wheeled
baselines (below). Not merged into `main`.

**Where.** Branch `feat/stiffness-form` (Ales Kučera), head **3ab6a16**
(2026-12-09), 21 commits ahead of `main`. Relevant commits: 7d4a7e6 (first
GMRES solve, Warp GMRES), b6977d0 (graph-capturable GMRES), 80ae174
(convergence stop in a nested `capture_while`), 39a1469 (`gmres_fused`, one
launch per solve), 58ebad9 (keeps only the fbsoc friction model; the
"stiffness form" solve that names the branch was dropped, archived under the
tag `archive/stiffness-form-experiments`). Files: `src/ostrich/optim/fbsoc.py`,
`optim/capturable_gmres.py`, `optim/gmres_fused.py`.

**What.**
- `nr.friction_model = "fbsoc"`: Fischer–Burmeister on the second-order cone.
  The normal and two friction rows of a contact are one 3-vector equation
  (De Saxcé's modified velocity, Jordan-algebra square and root) with its
  exact Newton derivative, instead of the default `"w"` model that freezes
  the friction weight within an iteration.
- The Newton matrix stays in compliance (Schur) form but is **not
  symmetric**: on non-contact rows (A x)_c = J_c M⁻¹ Jᵀ x + C_c x_c, as
  before; on the three rows of contact k,
  (A x)_rows = G_k (J M⁻¹ Jᵀ x)_rows + E_k x_rows / dt, with dense 3×3 blocks
  G_k, E_k (`fbsoc.py: schur_row`); plus reg·x on every row.
- `linear.solver = "gmres" | "gmres_fused"` (required with fbsoc, and only
  with it): one cycle of GMRES(m), m = `linear.max_iters`, x0 = 0, right
  Jacobi preconditioning, classical Gram–Schmidt applied twice, Givens on one
  thread; stops at |r| ≤ max(tol|b|, atol). `gmres` supports one world only.
  The branch also adds `pcr_fused` (PCR in one launch, one block per world).
- Limits: isotropic Coulomb friction, `relaxation.friction = cone`,
  complementarity contacts; no gradients (`step_backward` raises); no batched
  line search.

**Run on the wheeled baselines (2026-12-10).** Same scenes and engine yaml as
`data/baselines/wheeled/` with only friction model and solver switched;
`test_scripts/deflation/dump_wheeled_systems.py --fbsoc`, with the branch's
`src` (git archive of 3ab6a16) first on PYTHONPATH. Systems in
`data/baselines/wheeled_fbsoc_gmres/` (adds G3, E3; `pcr_*` hold the GMRES
outcome; offline ‖b − Ax‖/‖b‖ matches the logged estimate).
- Bug: a contact between two static shapes (the surface mesh rim touching the
  ground plane) has k_n = 0, so ρ = 1/(dt k_n) = ∞ and fbsoc writes NaN into
  G, E and the rhs. The script drops static–static pairs in `--fbsoc` mode.
- 5–63% of the solves have |b| < atol = 1e-3 and stop at 0 iterations.
- Taros stalls: relative residual median 0.12–0.70 at the cap 26 on all three
  maps (84% at cap on stairs). Helhest and Jackal mostly reach ~1e-3.
- Newton still runs all 16 iterations, as with the default model.

**Consequence for deflation.** Unit-vector deflation is block elimination,
valid for any A with A_SS nonsingular; only the Krylov method on the Schur
complement changes (PCR → GMRES, since S is non-symmetric). Since fbsoc only
rewrites contact rows, **S = joint/control keeps A_SS = J_S M⁻¹ J_Sᵀ + C_S
SPD, so the Cholesky factor carries over unchanged**; only A_FS ≠ A_SFᵀ,
which enter as products. Contact strength rows would make A_SS non-symmetric
(LU, pivoting) and should be added as whole contacts (the 3×3 G/E coupling),
with a symmetrised strength measure. The SPD theory (A-norm, κ_eff,
Proposition 1) does not carry over; see deflated GMRES (Erhel, Burrage &
Pohl 1996; Gaul, Gutknecht, Liesen & Nabben 2013). Not yet tested: offline
joint/control elimination + GMRES on the stored fbsoc taros systems.

## In-engine row selection by ρ: pivoted Cholesky and top-k (2026-12-10)

Two new DPCR row-selection options in the engine (on top of a31950c, not
committed at the time of writing), compared with the strength rule on the
wheeled baselines. ρ_r = (A_rr − c_r)/c_r with c = C + regularization; see
§4 `sec:z-rho` for the theory.

**Engine options** (`src/ostrich/optim/deflation.py`, `LinearSolverConfig`)
- *DPCR with rho-pivoted Cholesky*: `linear.deflation = "rho_pivoted"`,
  `deflation_max_pivots` (16), `deflation_rho_tau` (1e2). Factors the
  joint/control rows, then greedy pivoted Cholesky on the Schur-updated ρ:
  each round adds the row with the largest ρˢ ≥ τ and appends one row to L,
  using the column Y = L⁻¹A[S,:] that diag(A_F) needs anyway. No second full
  factorization, only L⁻¹ is rebuilt. Fixed launch count (3 kernels × budget),
  so it is CUDA-graph capturable; adjoint factor reuse works unchanged. Every
  pivot has d_p ≥ (1+τ)c_p, so the singular-A_SS fallback (to_do item 4) is
  not needed.
- *DPCR + 8 ρ rows*: `deflation = "joint_control"`,
  `deflation_strength_rows = 8`, `deflation_row_score = "rho"`. The strength
  rule with the score replaced by raw ρ (one O(N_c) kernel instead of the
  all-pairs strength kernel); ranking, factor, fallback and adjoint are
  shared, so the comparison with strength top-8 is like for like.

**Checks**
- `tests/test_deflation.py`, 25 tests pass: dense-solve accuracy, GPU pivots =
  float64 reference (same rows, same order), L Lᵀ = A_SS, pivot bound, top-8 ρ
  rows = float64 top-8, graph capture, adjoint vs dense with and without
  factor reuse. In the test scene the box's 4 corner contacts give 3 normal
  pivots (τ = 10; the scene's contact compliance makes ρ ≈ 15).
- Wheeled baselines, 397 sampled systems: the engine's pivot count always
  equals the float64 reference. Where the rows differ (13–37% of systems on
  flat ground and stairs) every differing pick has ρ within 0.015% of the
  maximum: left/right near-ties broken differently in float32.

**Wheeled baselines** (dt 0.02, 2 s, `examples/conf/engine/ostrich.yaml`,
Jacobi on diag(A_F), PCR cap 26). PCR iterations median/p90, share at cap,
singular-factor fallbacks. Data: `data/baselines/wheeled_dpcr8_schur/`
(strength), `wheeled_dpcr8rho_schur/` (ρ top-8), `wheeled_dpcr_rho_schur/`
(pivoted). All runs: no NaN, same distances, stairs climbed.

| scene | strength top-8 | ρ top-8 | ρ pivoted, τ 1e2 (pivots med/max) |
|---|---|---|---|
| helhest flat | 2/5, 0%, 0 | 3/5, 0%, 0 | 4/7, 0%, 0 (8/8) |
| helhest surface | 2/2, 0%, 0 | 2/2, 0%, 0 | 3/6, 0%, 0 (1/6) |
| helhest stairs | 2/6, 0%, 0 | 1/4, 0%, 0 | 3/7, 0%, 0 (3/8) |
| taros6 flat | 3/10, 0%, 0 | 4/9, 0%, 0 | 7/12, 0%, 0 (3/16) |
| taros6 surface | 2/2, 0%, 0 | 2/2, 0%, 0 | 3/5, 0%, 0 (1/6) |
| taros6 stairs | 3/9, 1%, 0 | 2/8, 0%, 0 | 4/10, 0%, 0 (5/16) |
| jackal flat | 6/7, 0%, 0 | 5/8, 0%, 5 | 6/13, 1%, 0 (8/9) |
| jackal surface | 2/3, 1%, 0 | 2/2, 1%, 0 | 4/7, 0%, 0 (2/7) |
| jackal stairs | 5/19, 6%, 4 | 3/8, 4%, 6 | 4/10, 3%, 0 (5/9) |

On TAROS flat and stairs the pivot budget of 16 was full in ~28% of systems.

**Terrain scene** (`engine_dpcr.py`, Helhest on the mesh, contact compliance
1e-4, RTX 3090, W = 1; timings from single runs and noisy across runs, e.g.
DPCR + 8 strength rows 5.5 vs 9.0 ms per step; iteration counts are
reliable):

| variant | PCR med | at cap | setup ms / Newton it. | ms / step |
|---|---|---|---|---|
| Jacobi PCR | 16 | 92% | 0.005 | 8.8 |
| DPCR + 8 strength rows | 5 | 2.3% | 0.059 | 5.5 |
| DPCR + 8 ρ rows | 5 | 1.0% | 0.052 | 4.9 |
| DPCR, ρ-pivoted (τ 1e2, ≤ 16) | 11 | 21% | 0.163 | 11.2 |

τ sweep for the pivoted engine (budget 8): τ 1e2 → 10 iterations, τ 10 → 7,
τ 1 → 6; setup ≈ 8 µs per pivot round (0.10 ms at budget 8, 0.17 ms at 16).

**Findings**
- **ρ is at least as good a score as strength**, and cheaper: equal or fewer
  iterations on most scenes, clearly better on the hard ones (Jackal stairs
  p90 19 → 8, terrain cap hits 2.3% → 1.0%).
- **Ignoring redundancy costs robustness, not iterations.** ρ top-8 has the
  most singular-factor fallbacks (11 on Jackal vs 4 for strength): picking
  near-identical rows (both edge points of a tyre) makes A_SS singular in
  float32. The pivoted rule has none by construction.
- **Pivoted at τ = 1e2 picks too few rows** (median 1–5) and needs more
  iterations than either top-8 rule; on the terrain scene's higher contact
  compliance few rows pass τ at all. More stiff rows, even redundant ones,
  reduce iterations more than strictly non-redundant ones. A fixed τ is
  scene-dependent because ρ scales with 1/c.
- **Setup is dominated by the factorization**, not the score (0.052 vs
  0.059 ms); the pivoted rule adds its sequential rounds on top.

**Next steps suggested by this**
- Fixed-count pivoting: rank by ρ, but skip a candidate whose Schur pivot
  is below (1+τ)c, i.e. pivoted Cholesky with k = 8 instead of a threshold.
  This keeps the no-fallback guarantee and fills all 8 slots.
- Fewer pivot rounds: stop once a round finds nothing (`capture_while`), or
  pick several non-coupled pivots per round (rows on different wheels).
- Choose τ relative to the iteration budget or target condition number
  (κ ≲ λ_max(1+τ)) instead of a fixed 1e2.

## Idea: learned coarse vectors Z₂ from a GNN (2026-12-11)

Not implemented, not tested. Notes from a discussion of where ML could fit
into DPCR with ρ-pivoted Cholesky and wheel vectors (§4 `sec:z-rho`,
`sec:z-wheel`). Wheel vectors themselves exist only in the offline float64
experiments so far; `deflation.py` has only unit-vector row deflation.

**Motivation: wheel vectors rely on tyre-specific assumptions**
- They assume that the stiff rows on one body push in nearly the same
  direction (one contact patch). A spike hitting the chassis while it also
  touches the ground gives one body with very different normals; their sum
  is not a physical total force and not a stiff eigenvector.
- Summing friction rows assumes a shared tangent frame. Isotropic contacts
  get t1, t2 from `orthogonal_basis(n)` (`friction_constraint.py`), i.e.
  from each contact's own normal; only wheels with `axis_local` share t1
  along the wheel axis. Not checked: whether `orthogonal_basis` switches
  branch, which would rotate the frames of nearly parallel normals.
- When the robot flips or rests on its chassis, the wheels are unloaded,
  their rows drop out of Z, and all stiffness sits on the chassis.
- A deterministic generalisation to try first: **contact-patch vectors**,
  grouped by body pair and normal cluster (angle threshold), with the
  friction rows of each group in one shared tangent frame. For a tyre this
  reduces to the wheel vector. `pair_aggregate` in `warm_start.py` already
  groups by body pair.

**Structure: Z = [Z₁ | Z₂]**
- Z₁ = deterministic unit vectors: joint/control rows, then ρ-pivots.
  Unit vectors line up with rows, so deflating with Z₁ is the same as
  eliminating S (A_F is a smaller matrix in the original rows).
- Z₂ = k learned, non-unit columns (wheel vectors are already a Z₂ with
  0/1 entries). They remove k directions but do not shrink the matrix:
  the rows stay and P̃ projects the directions out in every PCR iteration.
  Effective dimension n − k₁ − k₂ either way.
- Only the part of Z₂ on free rows matters (its part on S is already in
  span Z₁), so it is zeroed. AZ₂ costs one sparse product A·z per column.
- **One merged factor.** Block Cholesky of ZᵀAZ has the factor of A_SS as
  its leading block and chol(Z₂ᵀA_F Z₂) as its trailing block. A column of
  Z₂ is added with the same step as a ρ-pivot (`_pivot_column_kernel`,
  with A z in place of A[:, p]), so S rows first, then Z₂.
- Fixed k for CUDA-graph capture; a rejected or unused column gets an
  identity entry in E, as the empty slots of `RowDeflation` do now.
- Size: about 18 joint/control + 16 pivots + 12 = 46. Check that the
  `triangular` E⁻¹ mode (`_tile_solve`) supports that k.

**Safety: a bad prediction costs time, not correctness**
- Interlacing: an extra deflation column cannot raise λ_max or lower
  λ_min, so the ρ-pivot floor λ_min ≥ 1/(1+τ) survives.
- Pivot test on each Z₂ column: accept only if zᵀA_F z ≥ (1+τ)·zᵀCz. A
  redundant column (nearly in span Z₁ or a duplicate) is rejected, so E
  stays well conditioned. zᵀA_F z ≥ Σ c_r > 0 always, so no singular E.
- Division of labour, κ ≲ λ_max·(1+τ): pivoting controls (1+τ) (soft,
  redundant modes, one column per redundant row), Z₂ controls λ_max
  (stiff in-phase modes spread over several rows, load transfer between
  patches).

**What ML can and cannot do**
- It does not make the solver more robust in unusual scenes: a rollover is
  out of distribution for a network trained on driving, and the safety net
  then reduces it to the deterministic result. Robustness must come from
  the deterministic part.
- It cannot fix pivot-budget saturation (TAROS filled the budget of 16 in
  ~28% of systems): each soft mode needs its own dimension, and a ρ-pivot
  already spends one column per redundant row.
- It can replace the hand-made grouping rule (wheel / contact patch) with
  learned coarse vectors that capture the stiff collective modes of
  whatever is touching. This is the learned-AMG-prolongation idea
  (Greenfeld et al. 2019, Luz et al. 2020; citations from memory, not
  verified) applied to Z₂.

**Network**
- Small message-passing GNN on the bipartite row–body graph (rows connect
  to the bodies they act on). A row→body→row message mirrors one
  J M̃⁻¹ Jᵀ product; the full row graph of A would have N² edges for N
  contacts on one body. 2–3 rounds, hidden size 32–64.
- Inputs, all dimensionless and computed after Z₁: row node: ρ_r^S, in-S
  flag, row type (normal / t1 / t2 / joint), c_r relative to the diagonal;
  row–body edge: Jacobian block scaled by √(diag M̃⁻¹), orientation-free
  (body frame or dot products); optional same-body row–row edge: n_i·n_j,
  s_ij. No scene state (pose, heightmap): A already encodes it, and scene
  inputs would tie the network to one robot.
- Output: weights w_r ∈ ℝᵏ per free row, Z₂[r, j] = w_rj, with each
  column's support restricted to one body or cluster (softmax / top-1 over
  slots) so A·z stays cheap. Alternative: edge affinities + deterministic
  clustering (easier to inspect, not differentiable).
- Baseline: per-row MLP on hand-made neighbour features (a GNN with zero
  rounds). If it matches the GNN, message passing is not needed.

**Training: self-supervised, loss invariant to span(Z₂)**
- Main loss: subspace capture ‖(I − Π_Z₂)V‖², V = outlier eigenvectors of
  the scaled operator after Z₁ (mostly λ > 1.5, plus soft modes left by a
  saturated budget), computed offline. Unaffected by sign/rotation
  ambiguity of eigenvectors in clusters.
- Fine-tuning: λ_max of the deflated operator from a few differentiable
  power iterations, or the PCR residual after K unrolled iterations.
- L1 penalty on Z₂ for sparsity.
- Data: `dump_wheeled_systems.py` plus stress scenes (chassis on an
  obstacle, spike hits, rollover, a wheel in the air), all Newton
  iterations, not only converged ones. Hold out a robot or scene type.

**Cost**
- Arithmetic is negligible (a few MFLOP per world); launches dominate. A
  pivot round of 3 small kernels costs ≈ 8 µs. Estimate: ~8 unfused kernels
  ≈ 20–40 µs; one fused kernel (one block per world, ~10k weights ≈ 40 KB
  in shared memory) ≈ 5–10 µs. Compare: deflation setup 0.05 ms, ρ-pivoted
  at budget 16 0.17 ms.
- Rough budget from the terrain table (W = 1, noisy single runs): 16 → 5
  PCR iterations saved ≈ 3.9 ms per step, i.e. ≈ 0.35 ms per PCR iteration
  per step, ≈ 35–70 µs per PCR iteration per linear solve if a step has
  5–10 Newton iterations (not measured). Measure before deciding.
- Extra cost of Z₂ itself: k products A·z and k factor rows in setup; a
  larger E solve in every PCR iteration.

**When to rerun it (from the code)**
- Allocated n is fixed; inactive rows are skipped by the kernels. Joint,
  control and contact-normal rows are fixed within a time step: collision
  detection runs before `engine.step`, contact rows are active up to
  `contact_count`, joint rows by joint type, control rows always. They
  change between steps.
- Friction rows are not fixed within a time step. A contact's two friction
  rows are active only if μ·λ_n from the previous Newton iterate exceeds
  `relaxation.friction_load_gate` (default 1e-6), recomputed every Newton
  iteration (`friction_constraint.py`, `constr_force_prev_iter.n`). With a
  cold start (λ = 0), Newton iteration 0 has no friction rows and they appear
  from iteration 1 on. Later iterations can switch a contact's rows on or
  off as λ_n crosses the gate.
- What else changes between Newton iterations is which rows are stiff: the
  Fischer–Burmeister linearisation scales J by ∂φ/∂gap and sets
  c = (∂φ/∂λ + compliance)/dt², so a row that flips between pushing and
  separating (or stick and slip) flips between ρ ≫ 1 and ρ ≪ 1.
- So the graph can be built once per step over all candidate rows, with
  friction nodes masked by the per-iteration gate; features update every
  Newton iteration; Z₂ is recomputed when the stiff pattern (ρ > 1) or the
  set of active friction rows changes. A stale Z₂ only costs iterations. In
  `CONTACT_EQUALITY` mode the stiff pattern is fixed within a step, but the
  friction gate still is not, so S and Z₂ can be reused across Newton
  iterations only while no contact crosses the gate.

**Order of work suggested**
1. Stress scenes and a max ρ^S-at-stop diagnostic (≤ τ means the
   λ_min floor holds; > τ means the budget saturated). This shows whether
   the problem in rough scenes is budget saturation, which ML does not fix.
2. Contact-patch vectors as the deterministic Z₂ baseline.
3. Oracle Z₂ = the outlier eigenvectors, same column count: the ceiling
   for any learned Z₂.
4. The GNN, only if the gap between 2 and 3 is large in the stress scenes.

## Direct Cholesky of the whole A as the baseline DPCR has to beat (2026-12-14)

The question: is it faster to factor the whole A every Newton iteration and solve
it directly, rather than to deflate and iterate? Measured in the engine on the
9 wheeled scenes, on top of f292492 (not committed at the time of writing).

**Engine option** (`linear.solver = "cholesky"`, `src/ostrich/optim/direct_cholesky.py`)
- Per world, the active rows are moved to the front. The dense active block of A
  is assembled (identity on the padding), then factored by a blocked Cholesky in
  B × B tiles over that world's active blocks only. Blocked forward/back
  substitution follows, with `cholesky_refine_steps` steps of iterative
  refinement (residual from the engine's float32 matvec).
- The factorization runs in the preconditioner phase, once per Newton iteration.
  The solver is graph-capturable and also used by the adjoint.
  `tests/test_cholesky_solver.py` (16 tests) pass.
- **Float64 is required.** On these systems float32 Cholesky of the whole A
  breaks down: Jackal stairs has cond(A) 1.8e11 and cond(D A D) 3e7 > 1/ε₃₂, and
  LAPACK `spotrf` fails too. So the entries are assembled in float64 from the
  float32 J, M⁻¹ and C, and the factor and the solves are float64. B = 40 in
  float64 (the kernels need ~6 B × B tiles of shared memory; 64 does not fit on
  the RTX 3090, and Warp then only warns and returns garbage). DPCR never needs
  this because it factors only A_SS, which is well conditioned.

**Setup**
- `test_scripts/deflation/time_wheeled.py`: dt 0.02, 100 steps, one world,
  `examples/conf/engine/ostrich.yaml` (Newton cap 16, PCR cap 26, tol = atol =
  1e-3); RTX 3090 (cuda:0). Data: `data/baselines/wheeled_timing.json`.
- Both passes roll out as production does: one CUDA graph per step (collide +
  `engine.step` with the Newton loop in `capture_while` + state copy), replayed
  once per step. Iterations and residuals are recorded on the GPU inside the
  graph (`engine_dpcr.py` `graph_rollout`, `NewtonSolveRecorder`). Checked
  against the eager rollout on Jackal stairs: same statistics within float
  atomics noise, every Newton solve recorded, 3–15× faster.
- *ms per step*: median over 5 states in the last 80% of the rollout of a CUDA
  graph replay of the production step (100 warm-up + 100 timed replays).
  *Per Newton iteration*: the per-component profiler, counting only the
  iterations the production step runs. Newton and PCR statistics are over the
  Newton solves of the last 80% of steps.

**ms per step** (fastest in bold):

| scene | Jacobi PCR | DPCR + 8 strength | DPCR + 8 ρ | ρ-pivoted | Cholesky r0 | Cholesky r1 | r0 / DPCR ρ |
|---|---|---|---|---|---|---|---|
| helhest flat | **5.1** | 6.4 | 6.3 | 9.8 | 6.4 | 7.4 | 1.0 |
| helhest surface | 18.3 | 15.9 | **15.4** | 19.2 | 25.7 | 27.7 | 1.7 |
| helhest stairs | 9.5 | 6.6 | **6.0** | 9.9 | 10.7 | 12.6 | 1.8 |
| taros6 flat | **4.3** | 9.4 | 9.6 | 14.0 | 16.2 | 19.2 | 1.7 |
| taros6 surface | 18.3 | 11.6 | **11.4** | 15.2 | 40.2 | 46.1 | 3.5 |
| taros6 stairs | 14.8 | 8.4 | **8.3** | 12.1 | 25.0 | 29.3 | 3.0 |
| jackal flat | 6.0 | 4.7 | 3.1 | 7.1 | **2.75** | 2.9 | 0.9 |
| jackal surface | 16.1 | 8.3 | **7.5** | 11.9 | 18.0 | 20.8 | 2.4 |
| jackal stairs | 7.8 | 6.5 | **6.4** | 9.4 | 9.9 | 12.0 | 1.6 |

**Per Newton iteration, Cholesky r0 vs DPCR + 8 ρ** (ms; setup = preconditioner
phase, i.e. the factorization for Cholesky; Newton = mean iterations per step):

| scene | Cholesky setup | Cholesky solve | DPCR ρ setup | DPCR ρ solve | Newton: Jacobi / DPCR ρ / Cholesky r0 |
|---|---|---|---|---|---|
| helhest flat | 0.19 | 0.11 | 0.06 | 0.26 | 16.0 / 16.0 / 14.8 |
| helhest surface | 0.66 | 0.23 | 0.06 | 0.21 | 16.0 / 16.0 / 16.0 |
| helhest stairs | 0.37 | 0.15 | 0.06 | 0.20 | 15.8 / 15.4 / 15.5 |
| taros6 flat | 0.69 | 0.23 | 0.10 | 0.41 | 16.0 / 16.0 / 16.0 |
| taros6 surface | 1.77 | 0.37 | 0.10 | 0.27 | 16.0 / 16.0 / 16.0 |
| taros6 stairs | 1.12 | 0.32 | 0.10 | 0.29 | 16.0 / 16.0 / 15.9 |
| jackal flat | 0.20 | 0.10 | 0.06 | 0.32 | 15.6 / 9.4 / 8.7 |
| jackal surface | 0.65 | 0.24 | 0.06 | 0.21 | 16.0 / 16.0 / 16.0 |
| jackal stairs | 0.38 | 0.15 | 0.06 | 0.30 | 15.4 / 14.2 / 13.8 |

Linear-solver quality: Cholesky reaches a relative residual p90 of 1.9e-7–2.1e-4
(float32 floor). Jacobi PCR hits the 26-iteration cap in 55–64% of solves on
taros6 surface/stairs and jackal surface/stairs (residual p90 up to 0.13). Both
DPCR top-8 variants hit it in ≤ 6% of solves (residual p90 ≤ 9.4e-4).

**Findings**
1. **On the RTX 3090 the direct solve is not a threat: DPCR + 8 ρ rows is
   1.6–3.5× faster on the 7 non-flat or large scenes.** Cholesky wins only on
   Jackal flat (2.75 vs 3.1 ms) and ties on Helhest flat. The gap per step
   matches 16 × the difference in cost per Newton iteration (TAROS surface:
   (2.14 − 0.37) × 16 ≈ 28 ms vs 28.8 measured). So the factorization alone
   decides it.
2. **Direct linear solves barely reduce Newton iterations.** With Cholesky r0
   the mean over the last 80% of the rollout is at the cap of 16 (≥ 15.9) on 5
   of 9 scenes: Helhest surface, all three TAROS scenes and Jackal surface. It
   is 13.8–15.5 on Helhest flat, Helhest stairs and Jackal stairs, at most 1.6
   below Jacobi PCR. This is with linear residuals (p90) of 1.9e-7–2.1e-4,
   depending on the scene, so the accuracy of the linear solve is not what
   limits Newton there. The likely cause is the nonlinear contact/friction
   problem (not diagnosed). Jackal flat is the exception: 15.6 with Jacobi,
   8.7 with Cholesky r0 and 8.4–10.4 with the DPCR variants.
3. **One refinement step only adds cost:** 5–21% slower than r0, with about the
   same residual and Newton counts (except Jackal flat, 8.7 → 7.4). The
   residual is computed in float32, which hides the refinement's gain.
4. **Jacobi PCR remains the fastest on flat ground for Helhest and TAROS:** it
   needs 2 PCR iterations and almost no setup. DPCR + 8 ρ is the fastest on
   the 6 surface and stairs scenes, 1–9% ahead of strength rows (34% on Jackal
   flat, where it ran fewer Newton iterations at the timed states). That gap
   is within the noise: the same variant earlier measured 5.5 and 9.0 ms in
   two runs, so only differences ≳ 10% are reliable. ρ-pivoted is 25–65%
   behind DPCR + 8 ρ (2.3× on Jackal flat), mostly from its setup of
   0.17–0.28 ms per Newton iteration.

**Comment: float64 runs at 1/64 of float32 speed on the RTX 3090.** This
handicaps the Cholesky baseline, and the result is specific to consumer GPUs:
- **Hardware.** GA102 (RTX 3090) has 2 FP64 units per SM against 128 FP32 lanes:
  1/64 of the rate, ≈ 0.56 vs 35.6 TFLOPS for the whole GPU. Data-center GPUs
  run FP64 at 1/2 of FP32: A100 (GA100) has 32 FP64 units per SM, 9.7 vs 19.5
  TFLOPS; H100 SXM has 64 per SM, 34 vs 67 TFLOPS.
- **Why the per-SM rate is what counts.** One world's factorization runs in one
  thread block, so on one SM. That SM's FP64 rate on the 3090 is ≈ 2 units × 2
  flop × 1.7 GHz ≈ 6.8 GFLOP/s. A dense Cholesky of the padded K = 280 block
  (TAROS surface, ≤ 258 active rows) is K³/3 ≈ 7.3 MFLOP ≈ 1.1 ms. That is the
  same order as the measured 1.77 ms setup, which also includes the float64
  assembly. So the factor is plausibly FP64-throughput bound (an estimate, not
  profiled).
- **What changes on an A100/H100.** The per-SM FP64 rate is 16–32× higher, so
  that 1.1 ms could fall to tens of µs, until latency and shared-memory traffic
  take over. The Cholesky setup could then drop to the level of DPCR's
  (0.06–0.10 ms), making the direct solve competitive or faster on every scene.
  The 3090 result therefore shows that float64 is expensive here. It does not
  show that a direct solve loses on all hardware.
- **What does not change.** Float32 cannot replace float64 on any GPU: the whole
  A is too ill-conditioned (cond(D A D) 3e7 > 1/ε₃₂). DPCR stays in float32
  because it factors only the well-conditioned A_SS. Newton counts (finding 2)
  are hardware independent.

**Next steps**
- Time the float64 Cholesky on an A100/H100. The fp64 rate is the main factor
  that would change the conclusion.
- Cheap check on the 3090: time the factor with `cholesky_precision="float32"`
  (numerically unusable here, but its time shows how much of the 1.77 ms is the
  FP64 rate rather than latency).
- With many worlds (W ≫ 1), all SMs factor in parallel and whole-GPU throughput
  matters. Time W = 64 before generalising from W = 1. Done 2026-12-16, next section.

## Multi-world comparison: Jacobi PCR, DPCR + 8 ρ rows, direct Cholesky (2026-12-16)

Same three-way question as the previous section, but for a batch of W = 4, 16, 64
different worlds. Measured on top of eb91220 (not committed at the time of
writing), RTX 3090 (cuda:0), single run.

**Setup**
- `test_scripts/deflation/time_multiworld.py --worlds 4 16 64` (16 min). Data:
  `data/baselines/multiworld_timing.json`. Same scenes, engine config (Newton cap
  16, PCR cap 26, tol = atol = 1e-3), dt 0.02 and 100 steps as before. J = Jacobi
  PCR, D = DPCR + 8 ρ rows, C = Cholesky without refinement (float64).
- **The worlds differ** (`time_wheeled.py` `world_variation`): flat and stairs
  start up to 0.3 m back, ±0.3 m sideways, yaw ±15°; surface starts within ±3 m
  with any yaw; drive speed × 0.7–1. World 0 is the one-world run, and a batch is
  the first W worlds of the larger ones. On surface at W = 64, 4–5 Jackals and up to
  2 Helhests tip over (depends on the solver); they were kept.
- **How a batch runs.** Every world has its own A and its own PCR scalars, but the
  PCR loop and the Newton loop each stop only when all worlds have converged (or at
  the cap). So the slowest world sets the iteration count.
- **Contact buffers.** Newton's contact buffers are shared by all worlds. With the
  defaults, Helhest on surface overflows the contact buffer at W = 16 (2733 > 1872)
  and also the mesh contact reducer at W = 64 (1.11M > 1M slots, no warning);
  contacts are dropped and 62 of 64 robots sank into the terrain. The scenes now
  size both buffers by W, and `graph_rollout` raises on overflow. Earlier W = 64
  runs on mesh terrain (to_do item 1) probably had this problem (not rechecked).
- *ms per step*: GPU time of `engine.step` for the whole batch, median over the last
  80 steps of the rollout. Each solver runs its own rollout. The one-world table
  above used replays at 5 states instead; here both measures agree within ~10%
  in most cases.

**Size of A.** n = active rows of one world's A. Over the 64 varied worlds and all 100
steps, at the last Newton iteration of each step (DPCR rollout); W = 1 = all Newton
systems of the nominal one-world run (`data/baselines/wheeled/`). Normal and friction are
medians taken separately, so they need not add up to n:

| scene | n median | p10–p90 | max | W = 1 median / max | joint + control | normal | friction | DPCR factors (k) | allocated rows |
|---|---|---|---|---|---|---|---|---|---|
| helhest flat | 51 | 47–55 | 57 | 51 / 57 | 18 | 13 | 20 | 26 | 786 |
| helhest surface | 130 | 122–134 | 138 | 128 / 138 | 18 | 40 | 72 | 26 | 786 |
| helhest stairs | 80 | 58–103 | 124 | 89 / 119 | 18 | 27 | 34 | 26 | 786 |
| taros6 flat | 132 | 128–136 | 138 | 132 / 138 | 72 | 22 | 38 | 80 | 840 |
| taros6 surface | 221 | 174–241 | 258 | 209 / 258 | 72 | 51 | 98 | 80 | 840 |
| taros6 stairs | 150 | 132–183 | 224 | 164 / 226 | 72 | 28 | 50 | 80 | 840 |
| jackal flat | 72 | 72–72 | 72 | 72 / 72 | 24 | 16 | 32 | 32 | 792 |
| jackal surface | 138 | 114–153 | 168 | 126 / 150 | 24 | 38 | 76 | 32 | 792 |
| jackal stairs | 81 | 72–111 | 144 | 90 / 141 | 24 | 19 | 38 | 32 | 792 |

Joint and control rows are fixed per robot; the rest are contacts (one normal and up to
two friction rows each). DPCR factors k = joint + control + 8 rows, Cholesky all n.

**Timing: ms per step for all W worlds** (fastest in bold):

| scene | W=4 J | W=4 D | W=4 C | W=16 J | W=16 D | W=16 C | W=64 J | W=64 D | W=64 C | C / D at W=64 |
|---|---|---|---|---|---|---|---|---|---|---|
| helhest flat | **5.0** | 6.8 | 6.6 | **5.9** | 8.5 | 8.1 | **9.3** | 13.7 | 14.3 | 1.0 |
| helhest surface | 21.7 | **15.7** | 24.6 | 24.1 | **17.0** | 26.4 | 27.4 | **21.3** | 33.9 | 1.6 |
| helhest stairs | 11.9 | **6.7** | 10.6 | 14.8 | **8.7** | 12.2 | 17.7 | **13.1** | 18.9 | 1.4 |
| taros6 flat | **4.3** | 13.1 | 14.9 | **5.6** | 18.5 | 16.9 | **9.3** | 34.4 | 24.1 | 0.7 |
| taros6 surface | 19.2 | **12.9** | 41.9 | 19.8 | **15.2** | 48.9 | **24.1** | 26.4 | 62.5 | 2.4 |
| taros6 stairs | 14.4 | **10.8** | 22.9 | **15.5** | 15.7 | 24.8 | **18.3** | 27.5 | 32.3 | 1.2 |
| jackal flat | 5.7 | 12.0 | **2.4** | 13.0 | 19.1 | **7.6** | 15.5 | 24.1 | **14.1** | 0.6 |
| jackal surface | 15.7 | **9.5** | 16.9 | 16.8 | **14.3** | 18.5 | **19.3** | 24.1 | 29.7 | 1.2 |
| jackal stairs | 13.8 | **9.6** | 9.9 | 14.7 | 17.7 | **11.4** | **17.3** | 23.7 | 18.1 | 0.8 |

**Timing: ms per Newton iteration at W = 64** (setup = preconditioner phase, i.e. the
factorization for C; median over 5 states):

| scene | J setup | J solve | D setup | D solve | C setup | C solve |
|---|---|---|---|---|---|---|
| helhest flat | 0.01 | 0.46 | 0.12 | 0.60 | 0.60 | 0.17 |
| helhest surface | 0.01 | 0.93 | 0.12 | 0.45 | 1.06 | 0.28 |
| helhest stairs | 0.01 | 0.93 | 0.13 | 0.53 | 0.79 | 0.22 |
| taros6 flat | 0.01 | 0.47 | 0.41 | 1.55 | 1.09 | 0.26 |
| taros6 surface | 0.01 | 0.99 | 0.41 | 0.75 | 2.86 | 0.53 |
| taros6 stairs | 0.01 | 0.96 | 0.41 | 1.21 | 1.51 | 0.34 |
| jackal flat | 0.01 | 0.83 | 0.19 | 1.18 | 0.58 | 0.17 |
| jackal surface | 0.01 | 0.91 | 0.14 | 1.02 | 1.16 | 0.30 |
| jackal stairs | 0.01 | 0.91 | 0.17 | 1.15 | 0.76 | 0.21 |

**Accuracy at W = 64.** Linear = ‖b − A x‖/‖b‖ of the Newton solves, p90 over worlds
and solves. Newton = residual norm of the iterate the engine accepted, p50 and p90 over
worlds and steps:

| scene | linear J | D | C | Newton p50 J | D | C | Newton p90 J | D | C |
|---|---|---|---|---|---|---|---|---|---|
| helhest flat | 4.8e-4 | 8.4e-5 | 5.0e-7 | 1.9e-5 | 1.9e-5 | 1.8e-5 | 3.9e-5 | 4.2e-5 | 4.1e-5 |
| helhest surface | 8.2e-3 | 1.4e-5 | 1.2e-6 | 1.6e-3 | 1.7e-3 | 1.7e-3 | 2.7e-3 | 3.2e-3 | 3.2e-3 |
| helhest stairs | 4.9e-3 | 1.3e-5 | 5.3e-7 | 1.3e-4 | 1.2e-4 | 1.1e-4 | 2.4e-3 | 2.4e-3 | 2.4e-3 |
| taros6 flat | 5.6e-4 | 2.3e-4 | 1.6e-6 | 1.4e-4 | 1.4e-4 | 1.3e-4 | 2.6e-4 | 2.8e-4 | 2.7e-4 |
| taros6 surface | 3.5e-1 | 8.5e-5 | 3.2e-5 | 6.3e-3 | 2.2e-3 | 2.2e-3 | 3.5e-2 | 1.6e-2 | 1.6e-2 |
| taros6 stairs | 1.0e-1 | 1.6e-4 | 1.1e-5 | 3.9e-3 | 9.5e-4 | 1.0e-3 | 2.5e-2 | 1.2e-2 | 1.2e-2 |
| jackal flat | 1.0e-3 | 2.3e-3 | 1.4e-4 | 9.2e-6 | 6.5e-6 | 4.5e-6 | 2.1e-5 | 1.3e-5 | 1.0e-5 |
| jackal surface | 2.1e-1 | 5.2e-4 | 2.1e-4 | 2.0e-3 | 1.9e-3 | 2.0e-3 | 6.1e-3 | 6.7e-3 | 6.7e-3 |
| jackal stairs | 1.4e-1 | 8.8e-4 | 2.1e-4 | 6.8e-4 | 1.3e-4 | 1.2e-4 | 3.9e-3 | 2.9e-3 | 3.1e-3 |

Accuracy at W = 4 and 16 (linear p90, Newton p50):

| scene | W=4 linear J | D | C | W=4 Newton p50 J | D | C | W=16 linear J | D | C | W=16 Newton p50 J | D | C |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| helhest flat | 6.2e-4 | 4.4e-4 | 2.9e-7 | 2.5e-5 | 2.6e-5 | 1.7e-5 | 5.7e-4 | 1.7e-4 | 4.3e-7 | 1.9e-5 | 1.9e-5 | 1.7e-5 |
| helhest surface | 8.4e-3 | 1.8e-4 | 1.0e-6 | 1.5e-3 | 1.6e-3 | 1.6e-3 | 4.2e-3 | 3.8e-5 | 6.5e-7 | 1.4e-3 | 1.5e-3 | 1.5e-3 |
| helhest stairs | 4.0e-3 | 2.6e-4 | 5.0e-7 | 1.2e-4 | 6.4e-5 | 8.1e-5 | 5.3e-3 | 4.9e-5 | 5.4e-7 | 1.2e-4 | 9.9e-5 | 9.7e-5 |
| taros6 flat | 6.4e-4 | 6.8e-4 | 1.4e-6 | 1.2e-4 | 1.4e-4 | 1.3e-4 | 6.6e-4 | 3.5e-4 | 1.6e-6 | 1.2e-4 | 1.4e-4 | 1.3e-4 |
| taros6 surface | 4.0e-1 | 1.5e-4 | 3.9e-5 | 6.0e-3 | 2.0e-3 | 1.9e-3 | 3.2e-1 | 9.7e-5 | 3.1e-5 | 4.7e-3 | 2.2e-3 | 2.2e-3 |
| taros6 stairs | 1.1e-1 | 5.0e-4 | 1.2e-5 | 6.3e-3 | 1.5e-3 | 1.9e-3 | 1.1e-1 | 2.5e-4 | 1.1e-5 | 4.3e-3 | 1.2e-3 | 1.3e-3 |
| jackal flat | 9.2e-4 | 7.9e-4 | 1.0e-4 | 1.2e-5 | 6.2e-6 | 5.7e-6 | 1.0e-3 | 2.1e-3 | 1.3e-4 | 8.8e-6 | 6.2e-6 | 4.7e-6 |
| jackal surface | 2.1e-1 | 6.0e-4 | 2.1e-4 | 2.2e-3 | 2.2e-3 | 2.1e-3 | 2.2e-1 | 5.4e-4 | 2.0e-4 | 2.2e-3 | 2.1e-3 | 2.0e-3 |
| jackal stairs | 1.2e-1 | 7.6e-4 | 1.8e-4 | 5.3e-4 | 7.9e-5 | 8.2e-5 | 1.4e-1 | 8.8e-4 | 2.0e-4 | 6.3e-4 | 1.2e-4 | 9.4e-5 |

All runs: no non-finite world, no Cholesky factor failure, no contact overflow.

**Why DPCR slows down with W.** Mean PCR iterations per Newton solve, for a world by
itself and for the batch; share of batch solves at the 26-iteration cap; share of world
solves that fell back to the joint/control rows because the factor with the ρ rows
failed; mean Newton iterations with Cholesky:

| scene | D per world | D batch W=4 | W=16 | W=64 | D at cap W=64 | J at cap W=64 | D fallbacks W=64 | Newton per world C | Newton batch C W=64 |
|---|---|---|---|---|---|---|---|---|---|
| helhest flat | 2.8 | 4.6 | 6.2 | 9.6 | 1% | 6% | 0 | 15.0 | 16.0 |
| helhest surface | 2.2 | 3.0 | 3.5 | 5.3 | 2% | 94% | 0 | 16.0 | 16.0 |
| helhest stairs | 1.9 | 3.1 | 4.8 | 6.8 | 3% | 80% | 0 | 15.4 | 16.0 |
| taros6 flat | 4.9 | 9.1 | 14.6 | 20.6 | 46% | 19% | 0 | 16.0 | 16.0 |
| taros6 surface | 2.1 | 2.6 | 3.5 | 6.5 | 9% | 100% | 0 | 16.0 | 16.0 |
| taros6 stairs | 3.0 | 6.0 | 10.1 | 13.9 | 25% | 97% | 0 | 16.0 | 16.0 |
| jackal flat | 7.9 | 13.5 | 22.8 | 23.5 | 87% | 75% | 7.5% | 7.6 | 15.8 |
| jackal surface | 2.9 | 5.8 | 10.8 | 19.8 | 69% | 94% | < 0.1% | 16.0 | 16.0 |
| jackal stairs | 4.8 | 9.8 | 19.4 | 22.7 | 82% | 91% | 3.1% | 13.1 | 16.0 |

**Findings**
1. **DPCR is the best choice at W = 4, but no solver wins overall at W = 64.** DPCR is
   fastest on 6 of 9 scenes at W = 4, on 4 at W = 16 and on 2 (Helhest surface and
   stairs) at W = 64. Jacobi is fastest on 6 scenes at W = 64, Cholesky on Jackal flat.
   Some of these are ties within 5% (Jackal stairs at W = 4, TAROS stairs at W = 16,
   Jackal stairs J vs C at W = 64).
2. **Part of Jacobi's lead at W = 64 comes from stopping at the cap.** On TAROS surface
   and stairs and on Jackal stairs, 91–100% of its batch solves hit the cap, the linear
   residual p90 is 0.10–0.35, and the median Newton residual is 2.8–5.7× that of the other
   two. On flat ground it is fast and equally accurate, except on Jackal flat, where its Newton
   residual is 1.4–2.1× higher. On Jackal surface and the Helhest scenes its poorer linear
   solves do not show in the Newton residual.
3. **DPCR waits for the slowest world.** The need per world hardly changes with W (2–8
   iterations), but the batch count grows: on Jackal surface from 5.8 to 19.8 for
   2.9 per world.
4. **DPCR's ρ rows also fail on Jackal.** At W = 64, 7.5% of the world solves on flat and
   3.1% on stairs fell back (to_do item 4). One failure refactors the whole batch, and the
   world continues without its ρ rows, which probably costs iterations too (not separated).
   At W = 1 ρ-pivoted Cholesky had no such failures on these scenes (2026-12-10).
5. **Cholesky catches up but does not overtake DPCR.** Its cost does not depend on
   conditioning. At W = 64 it beats DPCR on TAROS flat, Jackal flat and Jackal stairs, is
   about level on Helhest flat, and is 1.2–2.4× slower on the other five (1.6–3.5× slower on
   seven scenes at W = 1). The fp64 comment above still applies.
6. **DPCR and Cholesky reach about the same Newton residual**, although Cholesky's linear
   residuals are 2.5–170× smaller (W = 64). Solving the linear systems beyond DPCR's
   tolerance buys almost nothing here.
7. **Newton waits for the slowest world too.** On Jackal flat with Cholesky a world needs
   7.6 Newton iterations, the batch of 64 runs 15.8. On the other scenes most worlds are at
   or near the cap of 16 by themselves.

The Newton residual measures how well each step's equations are solved, not the error of
the trajectory. Single run: treat differences below ~10% as ties.

**Next steps**
- Add ρ-pivoted Cholesky to this comparison: does it remove the Jackal fallbacks, and is
  its higher setup cost worth it at W = 64?
- Reduce the waiting: a lower PCR cap for DPCR, checked against the Newton residual.
- A comparison at equal accuracy: time to reach a given Newton residual.

## Scaling with robot size: trains of 1 to 7 Jackals (2026-12-17)

How do the solvers scale when one robot grows? Same robot type, terrain and settings,
only the number of modules changes. Measured on top of bef7492 (not committed at the
time of writing), RTX 3090 (cuda:0), one world.

**Setup**
- `test_scripts/deflation/time_jackal_train.py` (3 repeats). Data:
  `data/baselines/jackal_train_timing.json`. All numbers are the median of the 3
  repeats over the last 80 of 100 steps; each solver runs its own rollouts.
- Scene: the train of `examples/jackal_train` on the surface map (`surface.obj`), front
  Jackal at (1.5, 0), straight ahead at 1 m/s, with the demo's steering (each module
  steers towards the one ahead; it reads the state at every step), dt 0.02, 100 steps.
- Engine: `examples/conf/engine/ostrich.yaml` as in the sections above (Newton cap 16,
  PCR cap 26, tol = atol = 1e-3, contact reduction `cluster`, no line search), but 512
  instead of 256 contacts allocated, for every length.
- **Solvers.** Jacobi PCR: the default. DPCR: only the k joint and control rows are
  eliminated, **no ρ or strength rows** (unlike the multi-world section). Its float32
  factor is applied in one of two ways: by triangular solves ("triangular") or as a dense
  inverse ("explicit"). Cholesky: float64, all n active rows, no refinement, so k = n.
- **Engine change needed for 6 and 7 Jackals.** The triangular mode needed a k × k tile in
  shared memory, which on the 3090 ends at k ≈ 157. For larger k it now solves in
  blocks from global memory (`deflation.py`, `blocked_triangular_solve`; only used when
  "triangular" is asked for, the default for such k is still "explicit").

**Size of A (n) and of the direct solve (k)** (n from the Jacobi rollouts; the other
solvers are within 3%):

| Jackals | wheels | n median | p10–p90 | max | k, DPCR (joint + control rows) | k/n | k, Cholesky (= n) |
|---|---|---|---|---|---|---|---|
| 1 | 4 | 141 | 126–153 | 162 | 24 | 17% | 140 |
| 2 | 8 | 249 | 234–261 | 273 | 51 | 20% | 243 |
| 3 | 12 | 360 | 333–378 | 390 | 78 | 22% | 360 |
| 4 | 16 | 465 | 441–495 | 513 | 105 | 23% | 453 |
| 5 | 20 | 576 | 546–604 | 624 | 132 | 23% | 579 |
| 6 | 24 | 657 | 618–690 | 705 | 159 | 24% | 648 |
| 7 | 28 | 777 | 744–810 | 837 | 186 | 24% | 778 |

**GPU time, ms per step** (median, range of the 3 repeats; fastest in bold):

| Jackals | Jacobi PCR | DPCR triangular | DPCR explicit | Cholesky |
|---|---|---|---|---|
| 1 | 14.9 (14.8–15.0) | 10.7 (10.7–10.8) | **10.5** (10.5–10.5) | 17.3 (17.3–17.3) |
| 2 | 16.6 (16.5–16.6) | 17.0 (17.0–17.7) | **15.8** (15.7–15.9) | 47.1 (46.8–48.3) |
| 3 | **17.6** (17.4–17.9) | 22.4 (22.1–22.6) | 19.5 (19.2–19.5) | 89.2 (89.2–89.2) |
| 4 | **19.2** (19.2–19.2) | 48.1 (48.1–48.5) | 60.6 (60.3–60.9) | 177 (169–181) |
| 5 | **20.5** (20.3–20.8) | 29.2 (28.8–29.2) | 21.8 (21.7–22.1) | 327 (321–327) |
| 6 | **22.9** (22.3–24.5) | 55.6 (48.8–57.2) | 35.8 (31.7–36.7) | 455 (393–483) |
| 7 | **25.9** (24.0–26.1) | 52.2 (52.1–55.4) | 35.6 (33.6–36.6) | 721 (720–722) |

**ms per Newton iteration** (setup = factorization or preconditioner, solve = linear solve):

| Jackals | Jacobi setup | solve | DPCR tri. setup | solve | DPCR expl. setup | solve | Cholesky setup | solve |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.005 | 0.73 | 0.029 | 0.53 | 0.030 | 0.46 | 0.654 | 0.22 |
| 2 | 0.005 | 0.75 | 0.105 | 0.75 | 0.148 | 0.66 | 1.606 | 0.37 |
| 3 | 0.005 | 0.76 | 0.131 | 1.08 | 0.224 | 0.72 | 5.548 | 0.80 |
| 4 | 0.005 | 0.78 | 1.530 | 0.99 | 2.684 | 0.71 | 9.546 | 1.13 |
| 5 | 0.005 | 0.79 | 0.112 | 1.32 | 0.145 | 0.66 | 18.341 | 1.71 |
| 6 | 0.006 | 0.87 | 0.760 | 1.94 | 0.622 | 0.77 | 27.970 | 2.24 |
| 7 | 0.006 | 0.81 | 0.553 | 1.88 | 0.565 | 0.80 | 44.449 | 3.03 |

**Iterations.** Newton runs to its cap of 16 in every step, with every solver. Linear
iterations are means per Newton iteration (cap 26), and their sum per time step:

| Jackals | Newton per step (all) | Jacobi lin. it. | DPCR tri. | DPCR expl. | Cholesky | Jacobi at cap | DPCR tri. at cap | DPCR expl. at cap | Jacobi lin. it. per step | DPCR tri. | DPCR expl. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 16.0 | 23.2 | 8.9 | 8.8 | 1 (direct) | 74% | 2% | 2% | 371 | 143 | 141 |
| 2 | 16.0 | 24.9 | 11.4 | 11.2 | 1 (direct) | 90% | 3% | 3% | 398 | 182 | 179 |
| 3 | 16.0 | 25.1 | 12.2 | 12.4 | 1 (direct) | 90% | 6% | 6% | 401 | 196 | 198 |
| 4 | 16.0 | 25.1 | 12.8 | 12.5 | 1 (direct) | 90% | 9% | 9% | 402 | 205 | 200 |
| 5 | 16.0 | 25.2 | 13.1 | 13.1 | 1 (direct) | 90% | 12% | 11% | 403 | 210 | 209 |
| 6 | 16.0 | 25.3 | 13.6 | 13.9 | 1 (direct) | 91% | 15% | 17% | 404 | 218 | 223 |
| 7 | 16.0 | 25.3 | 13.7 | 13.5 | 1 (direct) | 91% | 18% | 17% | 406 | 220 | 216 |

**Accuracy of the linear solves**, ‖b − A x‖/‖b‖:

| Jackals | Jacobi p50 | p90 | DPCR tri. p50 | p90 | DPCR expl. p50 | p90 | Cholesky p50 | p90 |
|---|---|---|---|---|---|---|---|---|
| 1 | 5.0e-3 | 1.4e-1 | 3.7e-4 | 9.0e-4 | 3.6e-4 | 8.8e-4 | 1.0e-5 | 1.4e-4 |
| 2 | 4.0e-2 | 1.6e-1 | 5.0e-4 | 9.2e-4 | 4.8e-4 | 9.1e-4 | 6.4e-6 | 6.3e-5 |
| 3 | 4.9e-2 | 1.7e-1 | 5.9e-4 | 9.5e-4 | 5.6e-4 | 9.5e-4 | 4.9e-6 | 5.2e-5 |
| 4 | 5.3e-2 | 1.8e-1 | 6.5e-4 | 9.9e-4 | 6.4e-4 | 9.8e-4 | 3.3e-6 | 4.4e-5 |
| 5 | 4.6e-2 | 1.9e-1 | 6.9e-4 | 1.3e-3 | 7.0e-4 | 1.1e-3 | 3.2e-6 | 4.0e-5 |
| 6 | 5.5e-2 | 2.0e-1 | 7.3e-4 | 2.8e-3 | 7.3e-4 | 3.2e-3 | 3.6e-6 | 6.4e-5 |
| 7 | 5.6e-2 | 2.1e-1 | 7.7e-4 | 3.7e-3 | 7.4e-4 | 3.1e-3 | 1.6e-6 | 4.7e-5 |

**Accuracy of the steps**, Newton residual of the accepted iterate:

| Jackals | Jacobi p50 | p90 | DPCR tri. p50 | p90 | DPCR expl. p50 | p90 | Cholesky p50 | p90 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.7e-3 | 5.2e-3 | 1.9e-3 | 1.2e-2 | 1.7e-3 | 8.1e-3 | 1.9e-3 | 9.3e-3 |
| 2 | 2.7e-3 | 8.2e-3 | 3.6e-3 | 1.4e-1 | 3.4e-3 | 1.7e-1 | 3.6e-3 | 1.1e-1 |
| 3 | 3.7e-3 | 9.1e-3 | 5.8e-3 | 2.3e-1 | 4.4e-3 | 2.1e-1 | 4.5e-3 | 1.9e-1 |
| 4 | 4.5e-3 | 1.2e-2 | 5.4e-3 | 2.5e-1 | 5.7e-3 | 2.3e-1 | 5.6e-3 | 2.5e-1 |
| 5 | 5.4e-3 | 2.3e-2 | 6.4e-3 | 3.0e-1 | 7.1e-3 | 3.0e-1 | 8.2e-3 | 2.6e-1 |
| 6 | 5.7e-3 | 2.3e-2 | 8.2e-3 | 2.9e-1 | 8.6e-3 | 3.5e-1 | 8.1e-3 | 2.7e-1 |
| 7 | 6.9e-3 | 3.9e-2 | 1.2e-2 | 3.5e-1 | 1.2e-2 | 3.9e-1 | 9.2e-3 | 3.1e-1 |

No factor failures, non-finite states or contact overflows in any run.

**Why accurate linear solves give a worse Newton residual.** Extra runs with 5 Jackals
(3 repeats, line-search Cholesky 1; separate rollouts, not in the JSON):

| variant | ms/step | linear it. | linear residual p90 | Newton residual p50 | p90 | steps with residual > 0.05 |
|---|---|---|---|---|---|---|
| Jacobi, cap 26 (default) | 20.4 | 25.2 | 1.9e-1 | 5.3e-3 | 2.4e-2 | 6% |
| Jacobi, cap 1000 (converges) | 48.7 | 86.8 | 9.9e-4 | 7.6e-3 | 3.4e-1 | 29% |
| DPCR explicit, cap 26 | 21.5 | 13.3 | 1.0e-3 | 7.1e-3 | 2.4e-1 | 26% |
| DPCR explicit, cap 3 | 15.1 | 3.0 | 3.2e-1 | 1.2e-2 | 2.9e-2 | 5% |
| Jacobi, cap 26 + line search | 28.2 | 25.4 | 1.4e-1 | 1.0e-2 | 1.2e-1 | 21% |
| DPCR explicit + line search | 30.8 | 15.8 | 7.9e-3 | 9.1e-3 | 4.0e-1 | 31% |
| Cholesky + line search | 328 | 1 | 4.7e-5 | 7.5e-3 | 1.7e-1 | 18% |

**Findings**
1. **DPCR is fastest for 1 and 2 Jackals, Jacobi from 3 on.** DPCR explicit stays close
   at 3 and 5 Jackals (6–11% slower), but is 1.4–1.6× slower at 6 and 7. Jacobi's time
   hardly grows (14.9 to 25.9 ms for 5.5× the rows) because it is capped: 74–91% of its
   solves stop at 26 iterations, with a linear residual p90 of 0.14–0.21.
2. **At equal linear accuracy DPCR is 2.3× faster** (5 Jackals: 21.5 ms against 48.7 ms
   for a Jacobi PCR that is allowed to converge). Its iterations grow slowly, from 9 to 14.
   As a *linear* solver it is a good middle ground between speed and accuracy (5 Jackals):

   | solver | time per step | linear error (p90) |
   |---|---|---|
   | Jacobi, stopped at 26 | 20.5 ms | 0.19 |
   | **DPCR explicit** | **21.8 ms** | **0.001** |
   | Jacobi, allowed to finish (cap 1000) | 48.7 ms | 0.001 |
   | Cholesky | 327 ms | 0.00004 |

   On these trains this does not carry over to the accuracy of the time step (finding 4).
   The third row is from the extra runs, where DPCR explicit took 21.5 ms.
3. **Cholesky does not scale.** From 17 to 721 ms; at 7 Jackals it is 28× slower than
   Jacobi and 20× slower than DPCR explicit. Its factorization grows like n^2.5 here and is
   over 90% of the linear-solver time from 5 Jackals on. The fp64 comment of the W = 1
   section applies (1/64 of the fp32 rate on this GPU).
4. **More accurate linear solves make the hardest steps worse.** From 2 Jackals on, the
   Newton residual p90 is 0.11–0.39 for DPCR and Cholesky, against 0.008–0.04 for Jacobi;
   the medians differ by at most 1.8×. The extra runs show that this comes from stopping
   early, not from the method: converged Jacobi is as bad as DPCR, and DPCR stopped after
   3 iterations is as good as Jacobi at p90 (its median is 2.3× worse than Jacobi's). Full
   Newton steps probably overshoot on these contact problems, and an unfinished solve acts
   as damping. That explanation is a hypothesis; the engine's line search did not fix it.
5. **The Newton loop is the bottleneck for accuracy.** It never converges within 16
   iterations with any solver, so no linear solver can improve the steps by itself.
6. **Two jumps in DPCR's time come from the implementation, not the method.**
   - *4 Jackals (k = 105):* setup takes 1.5 (triangular) and 2.7 ms (explicit), but 0.11
     and 0.15 ms for the larger k = 132. The library's triangular inverse is slow for this size with
     the 128 threads used: 1.68 ms, against 0.23 ms with 64 threads, and 0.05 ms for
     k = 104. With 64 threads for the whole factor kernel the step takes 37.7 and
     34.6 ms instead of 48.1 and 60.6, but the Cholesky part then gets slower (0.78 instead
     of 0.04 ms), so the two parts need separate thread counts.
   - *6 and 7 Jackals (k > 157):* the factor no longer fits into shared memory. Setup goes
     from 0.11–0.15 to 0.55–0.76 ms, and a triangular solve in blocks is slower (explicit is
     about 1.5× faster per step).
7. **Explicit is the better mode here**: as accurate as triangular and faster at every length
   except k = 105. That holds for the joint/control block alone; the dense inverse was inaccurate with
   ρ rows on MARV (k = 320).

The Newton residual measures how well each step's equations are solved, not the error of
the trajectory. Times at 6 Jackals scatter more than the others (up to ±10–15%).

**Next steps**
- Separate thread counts for the Cholesky and the inverse (or padding k to a multiple of
  8), then re-time 4 Jackals.
- Find out why full Newton steps fail on the hard steps: residual per Newton iteration,
  and which rows dominate it. Until then, a lower PCR cap for DPCR is worth testing: cap 3
  is the fastest variant measured here (15.1 ms).
- DPCR + 8 ρ rows on the same trains, to compare with the multi-world section.

## Stiffness-from-bodies: body motions as Z₂, without ρ rows (2026-12-17)

Can the stiff modes left after the joint/control elimination be removed without picking
contact rows, and also when the chassis touches the ground or the robot lies on its back?
(Wheel vectors miss those cases.) Measured on top of bef7492 (not committed at the time of
writing), RTX 3090 (cuda:0).

**Method**
- After eliminating the joint/control rows S, let D = diag(A_F) and J_b the contact rows'
  Jacobian columns of body b. A stiff mode (large eigenvalue of D^-1/2 A_F D^-1/2) is many
  contacts pushing a body the same way, so it is close to D⁻¹ J_b t for some motion t of the
  body. A body has only six independent motions.
- **Z = [Z₁ | Z₂]**: Z₁ = unit vectors on S as before; Z₂ = [D⁻¹ J_b T_b], T_b = the three
  stiffest motions of body b (dominant eigenspace of L_bᵀ J_bᵀ D⁻¹ J_b L_b, M_b⁻¹ = L_b L_bᵀ).
  Z₂ is **not** made of unit vectors: no contact row is solved directly, all stay in PCR.
- A·Z₂ and ZᵀAZ need only 6 × 6 sums per pair of touching bodies, never A itself.
- D must be diag(A_F), not diag(A). With diag(A) (six motions, float32, offline) 89–131 of
  1080 solves needed ≥ 26 iterations, against 27 with diag(A_F) and equally 27 without Z₂.
- Deflation depends only on span(Z₂), so T_b comes from two steps of subspace iteration
  (10 µs) instead of a 6 × 6 eigensolver (38 µs).

**Implementation**: `linear.deflation = "stiffness_from_bodies"`
(`src/ostrich/optim/body_deflation.py`, tests in `tests/test_body_deflation.py`). Columns:
3 per body with a colliding shape (Helhest 12, Jackal 15, TAROS 21). A world whose small
Cholesky fails falls back to the joint/control block alone for that solve.
`adjoint.reuse_deflation_factor` is not supported.

**Coverage of the stiff modes** (offline, float64, 60 systems per scene; mean share of the
eigenvectors with λ > 1.5 that lies in span(Z₂); range over the scenes):

| scenes | wheel vectors | 3 motions per body | 6 motions per body |
|---|---|---|---|
| flat, surface, stairs (9) | 91–100% | 96–100% | 99.8–100% |
| unusual poses, all but the next two (7) | 0–28% | 99–100% | 99.6–100% |
| Helhest on its back, tipping (2) | 99.6–99.7% | 99.7% | 100% |

On those two, Helhest still touches the ground with its large wheels only.

**Setup of the in-engine runs**
- Normal driving: the 9 scenes of `time_wheeled.py` (dt 0.02, 100 steps,
  `engine/ostrich.yaml`: Newton cap 16, PCR cap 26, tol = atol = 1e-3). Unusual poses: the
  same robots started upside down ("back"), rolled by 110° ("tip"), or with the chassis on a
  narrow ridge ("ridge"), on flat ground, one world.
- DPCR = joint/control rows only; + 8 ρ = the 8 contact rows with the largest raw ρ; + bodies
  = this method. All with triangular solves. Iterations are means over the last 80 steps.
- Single runs: small differences in ms are noise.

**One world** (PCR iterations per solve, ms per step; best of the row in bold):

| scene | it. Jacobi | DPCR | + 8 ρ | + bodies | ms Jacobi | DPCR | + 8 ρ | + bodies |
|---|---|---|---|---|---|---|---|---|
| helhest flat | 5.2 | 3.5 | 3.2 | **1.1** | **4.4** | 5.4 | 5.6 | 5.7 |
| helhest surface | 8.5 | 4.6 | **2.0** | 2.5 | 15.9 | 14.9 | **14.0** | 15.4 |
| helhest stairs | 12.2 | 7.0 | **1.9** | 3.4 | 8.3 | 8.5 | **5.8** | 8.3 |
| jackal flat | 7.4 | 6.4 | 5.3 | **1.4** | 4.9 | 4.7 | 3.5 | **2.7** |
| jackal surface | 20.7 | 7.9 | **2.4** | 3.0 | 14.9 | 10.0 | **6.9** | 8.6 |
| jackal stairs | 19.0 | 10.8 | **4.0** | 5.9 | 6.7 | **3.5** | 5.6 | 5.9 |
| taros6 flat | 4.2 | 5.1 | 4.7 | **1.5** | **3.8** | 7.3 | 8.1 | 7.5 |
| taros6 surface | 19.3 | 4.6 | **1.9** | 2.4 | 15.9 | 11.5 | **10.4** | 11.9 |
| taros6 stairs | 17.2 | 8.2 | 3.0 | **2.9** | 13.5 | 7.9 | **7.2** | 9.3 |
| helhest back | 5.7 | 3.8 | 2.9 | **1.3** | **4.5** | 5.5 | 5.6 | 5.7 |
| helhest tip | 6.6 | 3.7 | 2.0 | **1.5** | 4.7 | 5.5 | **4.5** | 5.8 |
| helhest ridge | 5.5 | 4.1 | **1.7** | 2.0 | **4.7** | 5.7 | 5.0 | 6.6 |
| jackal back | 5.7 | 3.2 | 1.8 | **1.3** | 2.5 | 3.8 | **2.5** | 2.6 |
| jackal tip | 6.9 | 3.8 | 1.7 | **1.5** | **3.1** | 3.1 | 3.6 | 3.3 |
| jackal ridge | 7.2 | 5.5 | **1.8** | 2.4 | 3.2 | 3.9 | **2.3** | 6.1 |
| taros6 back | 4.0 | 2.4 | 1.4 | **1.0** | **4.0** | 6.0 | 6.0 | 7.0 |
| taros6 tip | 11.4 | 4.0 | **1.1** | 1.8 | 7.0 | 6.4 | **5.7** | 7.6 |
| taros6 ridge | 5.8 | 3.0 | 1.7 | **1.5** | **4.5** | 6.8 | 6.1 | 7.2 |

**64 worlds** (iterations are those of the slowest world; helhest, jackal and taros6 flat,
taros6 surface and the unusual poses were not run):

| scene | it. Jacobi | DPCR | + 8 ρ | + bodies | ms Jacobi | DPCR | + 8 ρ | + bodies |
|---|---|---|---|---|---|---|---|---|
| helhest surface | 25.2 | 18.4 | **5.3** | 10.3 | 27.2 | 29.7 | **22.0** | 29.5 |
| helhest stairs | 22.9 | 19.1 | **6.7** | 10.0 | 18.2 | 20.3 | **13.1** | 19.9 |
| jackal surface | 25.3 | 23.3 | **20.1** | 21.1 | **20.3** | 25.1 | 23.9 | 31.9 |
| jackal stairs | 24.9 | **22.3** | 22.7 | 22.6 | **17.2** | 23.3 | 24.5 | 30.3 |
| taros6 stairs | 25.7 | 21.5 | 14.0 | **12.1** | **18.2** | 31.2 | 28.6 | 31.9 |

**Cost** (µs; setup per Newton iteration, operator = one product with the deflated matrix):

| | DPCR | + 8 ρ | + bodies |
|---|---|---|---|
| setup, W = 1 | 31–57 | 56–82 | 70–107 |
| setup, W = 64 | 68–329 | 124–414 | 147–462 |
| operator, W = 1 | 15–24 | not measured in the engine | 26–37 |

**Findings**
1. **It removes the stiff modes in every pose tested**, including those where wheel vectors
   cover almost nothing.
2. **Fewer iterations than plain DPCR in all 18 one-world scenes**, and fewer than 8 ρ rows
   in 10 of 18: mostly flat ground and the unusual poses. ρ rows win on 5 of the 6 surface and
   stairs scenes. Likely reason: they also remove soft modes (near-identical rows), which body
   motions are not meant to catch. Not checked in the engine.
3. **It is not faster.** At one world it beats 8 ρ rows in 3 of 18 scenes and plain DPCR in 4
   of 18, and is the fastest of the four solvers only on Jackal flat. At 64 worlds it is
   slower than 8 ρ rows in all 5 scenes. Setup and each iteration cost more, and a solve has a
   fixed cost: about 0.23 ms per Newton iteration even at 1.1 PCR iterations.
4. **It is more robust than ρ rows.** One world: no failed factorizations, against 14 with
   ρ rows (both Jackal flat and stairs), and at most 1.8% of the solves at the PCR cap
   (ρ rows 3.0%). Jackal stairs at 64 worlds: 95 failed, against about 3,060.
5. **The accepted Newton residual is not better.** Its p90 is mostly within the spread of the
   other solvers, but on taros6 surface it is 0.012, against 0.006 for DPCR and 8 ρ rows.

**Consequence for the GNN idea.** For unusual poses the stiff modes are no longer the
bottleneck: without any learning those scenes need 1.0–2.4 iterations. What remains on
stairs and surface is probably soft modes, so a learned Z₂ should target those, and has to
beat this method and 8 ρ rows.

**Next steps**
- Check finding 2: spectrum of A_F after Z₂ on the stairs and surface systems.
- Reduce the fixed cost of a PCR solve; it hides the saved iterations for every DPCR variant.
- Body motions together with a few ρ rows (offline with six motions: Jackal stairs median
  1 iteration, against 4 and 5 for either alone).

The normal-driving runs can be repeated with `time_wheeled.py` (variant "DPCR + bodies";
it has no joint/control-only variant). The scripts and recordings of the unusual poses are
not in the repo.
