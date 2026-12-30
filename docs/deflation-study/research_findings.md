# Research findings

Prior work and experiments of the deflation study: short notes, with how each item relates to our
setup and where it could go in `latex-theory/`. Oldest first; the newest results are at the end.

## AGX Dynamics (Algoryx): split direct/iterative solver

Researched 2026-10-25 from the AGX user manual and the Momentum docs; the full papers were not read.

**What AGX does**
- The default "split" solver runs three passes per step:
  1. Direct: ordinary constraints (hinges, prismatics, …) and all contact *normal* forces.
  2. Iterative: *friction* by projected Gauss–Seidel (PGS), with the normal forces fixed.
  3. Direct again: constraints and normals, with the friction forces fixed.
  The Momentum docs give a slightly different order (joints first, then normals and friction).
- Claims: residuals at least 100× smaller than the purely iterative solver, stable mass ratios up
  to about 1:100,000.
- Direct solver: a block-pivot QP/LCP method on their own sparse symmetric-indefinite
  factorization (SABRE, BLAS-3). Robust for high mass ratios and many joints, slow for piles.
- The solve type can be set per joint and per contact material. "Direct for everything" is called
  the most stable and accurate; iterative is recommended for large stacking scenes.
- Foundation: Lacoursière's SPOOK stepper, with regularized, compliant constraints. The
  regularization plays the role of our C in A = J M⁻¹ Jᵀ + C.

**How it relates to our setup**

| | AGX split solver | Our joint/control deflation (DPCR) |
|---|---|---|
| Solved exactly | joints + contact normals | the 18 joint/control rows |
| Solved iteratively | friction (PGS) | all contact rows, normals included (PCR) |
| Coupling | block Gauss–Seidel-style passes between separate solvers, each with the other's forces fixed | Galerkin projection inside one Krylov solve; PCR runs on the exact Schur complement of the joint block |
| Exact part exact for the coupled system? | only once the passes agree | yes, at every iterate (Zᵀr = 0) |
| Complementarity | inside the solvers (pivoting, projection) | in the outer Newton loop; each linear system is SPD |
| Direct alternative | sparse factorization of the full system | body-space Woodbury, a 24×24 Cholesky (step 2c) |

- **Same structural insight:** solve stiff, always-active articulation rows directly and contact
  rows iteratively. AGX (and Tomcin et al. 2014) reached it on engineering grounds, our step 1c
  from linear algebra: joint/control was the best cheap Z (19 → 7 iterations on obstacle, 29 → 12
  on surface).
- **Different coupling:** AGX alternates between solvers (a multiplicative block splitting). We
  fold the direct part into the Krylov method as a projection, a third option next to the
  projection and additive two-level forms in chapter 3.
- **Different split of the contact rows:** AGX solves the normals directly. In our data the
  friction rows have the extreme compliances (c from 1e-6 to 3e6), which limit the accuracy of the
  body-space solve. A Z that also covers the normal rows is close to our "joint/control + k_c
  contact rows" variant (`deflation_rowsel.py`).
- **Same pull towards direct solves:** in our steps 2c and 2d a direct body-space solve beats every
  PCR variant at Helhest scale and gives an accurate adjoint.

**Possible use:** a related-work paragraph in §3 (hybrid methods) or §4 (joint/control Z source).

**Related papers to read before citing**
- C. Lacoursière, *Ghosts and Machines: Regularized Variational Methods for Interactive Simulations
  of Multibodies with Dry Frictional Contacts*, PhD thesis, Umeå University, 2007 (source of SPOOK).
- Peiret et al., "Schur Complement-based Substructuring of Stiff Multibody Systems with Contact",
  ACM TOG 2019: direct subsystem solve + iterative interface solve, closest to our
  static-condensation reading of joint/control deflation.
- Tomcin et al., Eurographics 2014: direct for articulation, iterative for contacts.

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

**Is the AGX system matrix SPD? (2026-12-07)** AGX is closed source; this rests on the SPOOK report
(§3, §13–16, appendices II–III), the manual and papers by AGX authors/users.
- *Constraint-space (Schur) matrix: yes.* A = G M⁻¹ Gᵀ + T with diagonal regularization T is
  "symmetric and positive definite" (report, eq. 109), the same structure as our A. PGS works on it
  matrix-free.
- *Matrix the direct solver factorizes: symmetric, but indefinite.* It is the saddle-point matrix
  H = [M Gᵀ; G −T], factorized as LDLᵀ (manual; Nordberg & Servin, arXiv:1611.03741, §4.2.2). Its
  Schur complement is the SPD matrix above. The sign-flipped form [M −Gᵀ; G T] is positive definite
  but not symmetric.
- *Full Coulomb friction problem: no.* The bound μν couples friction to the normal force one way
  only, so W + Ũ is not symmetric and not even P0 (report, eqs. 84–88). The split avoids this: the
  direct pass has friction only on the right-hand side (eq. 96), and PGS projects onto the cone. We
  avoid it by freezing the friction weight w within a Newton iteration.
- *The split does not imply SPD.* Its stated reason is the large mass ratios of heavy machines.
- PGS for friction is confirmed (report §16; arXiv:2501.05300 §2.2). The report iterates on normals
  and tangents in that pass, the manual describes friction with the normals as input.
- Not read: Lacoursière, Linde, Sabelström, "Direct Sparse Factorization of Blocked Saddle Point
  Matrices", PARA 2010 (paywalled), cited for AGX's factorization.

## Newton: direct elimination of joint rows (Kamino SCC, LOX, STEEL)

Researched 2026-12-07 from a local clone (`~/newton`, commit 5b5c735b); code read, not run. Our
vendored Newton (May 2026) has none of these three. Paths are relative to `newton/_src/solvers/`.

**SCC, Schur mode (closest to our DPCR)**
- `SolverKamino` in maximal coordinates, like ostrich. SCC = "Split Constraint Coupling", formerly
  "DVI"; opt-in, the default backend is PADMM. DVI was added 2026-07-23 (PR #3570), the Schur option
  2026-09-09 (PR #4125, "experimental"). Main author: nvtw.
- Directly solved rows b: all kinematic joint rows **and** the joint "dynamics" rows (armature,
  damping, implicit PD drives; `kamino/_src/core/conversions.py`, `num_bilateral_cts`). The latter
  have the inverse joint inertia on the diagonal of D, like the compliance of our control rows, so b
  corresponds to our joint/control set.
- Iterated rows u: limits, contacts, joint friction and effort limits.
- Schur mode (`kamino/_src/solvers/scc/solver.py`, `_solve_with_bilateral_schur_complement`):
  Cholesky of D_bb per world, S = D_uu − D_ub D_bb⁻¹ D_bu, iterate on S, one final solve for λ_b.
  The iteration is projected Gauss–Seidel (default) or APGD, an accelerated projected gradient
  method that applies S through the factor of D_bb, as DPCR does.
- Alternating mode (default unless the model has effort-limited PD drives): direct solve of b and
  projected sweeps on u in turn, close to AGX. The docs say it converges "very slowly" for strongly
  coupled rows, which is why Schur mode exists; its cost is memory (rows b × rows u).
- D_bb is nearly singular for closed loops in float32: they add a diagonal floor (7e-7 after
  scaling) and can drop redundant joint rows.

**LOX (closest to our body-space hybrid):** another experimental Kamino backend. It factorizes the
body-space matrix M + h² ρ JᵀJ of the joints (ρ = augmented-Lagrangian penalty) by dense Cholesky
and handles contacts by projected splitting iterations
(`kamino/_src/solvers/lox/system_kernels.py`). Same structure as our M̂ = M̃ + J_Sᵀ C_S⁻¹ J_S, but ρ
is a solver parameter corrected by multipliers, not the physical compliance.

**STEEL:** reduced coordinates, so ordinary joints have no rows. Optional
`enable_bilateral_preelimination` eliminates up to 8 loop-closure and mimic rows per articulation
with a Schur complement, then PGS.

**System matrix fixed within a time step (PADMM, checked 2026-12-13)** in our vendored Newton,
`third_party/newton/newton/_src/solvers/kamino/_src/`:
- Limit and collision detection run once per step and fix the active constraints
  (`solver_kamino_impl.py`, `_update_limits`, `_update_constraint_info`).
- PADMM adds D + (η+ρ)I and computes the Delassus matrix once, before its loop
  (`solvers/padmm/solver.py`, `solve` → `_update_regularization`).
- Friction couples to the normal force only through the de Saxcé correction from the previous
  iterate (`_update_desaxce_correction`), which changes the right-hand side, not the rows.
- In ostrich the friction rows are gated on λ_n of the previous Newton iterate, so the active rows of
  A can change between Newton iterations of one step.

**What is not there:** gradients (Kamino and STEEL are listed as not differentiable), deflation (no
match for "deflat" in `newton/_src`), and a Krylov method on the Schur complement. Kamino's conjugate
residual solver is for the full regularized Delassus system inside PADMM.

**Consequence for us:** solving the joint/control rows directly and iterating on the Schur
complement, on the GPU and in maximal coordinates, is prior art (public since 2026-09-09). Not
covered by it: the adjoint under an iteration cap, the Krylov/deflation form with a general Z, and
the comparison of Z sources.

## Is the strength-of-connection row selection (§4.2) original?

Researched 2026-12-07: about ten web searches, the papers below, and text searches of the Newton and
installed MuJoCo Warp / MJX sources. "Not found" is not proof of absence.

**Short answer:** the strength measure is not new in physics simulation, not even on constraint-space
matrices. Using it to pick individual contact rows for an exact solve was not found elsewhere.

**Closest prior work**
- **MGPBD** (Li et al., SIGGRAPH 2025, arXiv:2505.13390): AMG-preconditioned CG on the global XPBD
  system J M⁻¹ Jᵀ + compliance, the same form as our A. Drops weak connections by
  |A_ij| < θ sqrt(|A_ii| |A_jj|), θ = 0.1: **the same measure as our eq:strength**. Differences: soft
  bodies and cloth, collisions outside the linear solve, and the strength forms aggregates for a
  coarse space instead of picking rows to solve exactly.
- **Preclik, Iglberger & Rüde**, "Iterative Rigid Multibody Dynamics", Multibody Dynamics 2009
  (ECCOMAS): classical AMG on the **contact impulses of rigid bodies**, with coarse variables chosen
  by "strong dependency and strong influence". They report that it "does not work out well": high
  setup cost, convergence "impeded by the large null space". They want few strong dependencies
  within the coarse set, the opposite of our rule.
- **HPI-MBD** (Wang et al., Mathematics 14(13):2265, 2026; read in part): multibody systems with
  joints, no contacts. Ruge-Stüben strength on the body-space block, not on the constraints.
- **Peiret et al. 2019; Liu & Andrews, Eurographics 2022 (short paper)**: automatic partitioning into
  directly solved subsystems, per time step, by graph degree, number of edges or mass ratio.

**Engines:** AGX sets the solve type per joint and contact material, Unity Physics lets the user
assign a direct or iterative solver, Newton splits by constraint type. No strength-based selection
was found in Newton, nor strength, multigrid or deflation in the MuJoCo docs read or in MuJoCo Warp /
MJX. Not checked: PhysX, Bullet, Drake, Chrono, Havok.

**What seems to be ours:** scoring contact rows by their strongest connection and adding the top k_c
to the exactly solved joint/control block, as unit vectors in a deflated Krylov method, for
rigid-body contact.

**Caveats for the claim**
- The "both rows of a pair must be eliminated" argument (§4.2) needs P = diag(A). With P = diag(A_F),
  the engine's default, one row of an isolated pair is enough: the other row's reduced diagonal
  a_rr(1 − s²) is then scaled to 1.
- The rule fails or hurts on the tracked MARV (to_do.md, item 4), for a reason close to what Preclik
  et al. report (dependent contact rows).

**In the write-up:** MGPBD and Preclik et al. are cited in §4.2 and §7.1, and the "both rows" claim
there is limited to P = diag(A).

## Idea: body-space / constraint-space hybrid for better adjoint gradients

Discussed 2026-11-02, tested offline 2026-11-12. The **Results** below correct parts of the reasoning
(the role of the subtraction, the ρ split rule, which rows cause the amplification).

**Motivation.** The ostrich adjoint (`base_engine.step_backward`) computes d = M̃⁻¹f, solves A w = J d
with capped PCR and forms w_u = d − M̃⁻¹Jᵀw. The subtraction amplifies the relative error of w by about
the stiffness ratio of the stiff rows (1/(mc) in the scalar example of §5.3), whatever solver produced
w. A full body-space solve has no subtraction (§5.3: 0% of draws > 10% error, vs ~40% for PCR on
obstacle), but needs c_i > 0 for every row, and a dense K costs (6N_b)³ once body–body contacts fill
it in. The hybrid moves only the rows that cause the cancellation into body space.

**Construction.** Split the active rows into stiff rows S and soft rows F.
- Eliminate λ_S in body space: M̂ = M̃ + J_Sᵀ C_S⁻¹ J_S (6N_b × 6N_b, SPD).
- Eliminate Δu: A_F = J_F M̂⁻¹ J_Fᵀ + C_F (n_F × n_F), solved with PCR (one M̂ solve per product) or
  Cholesky.
- By Woodbury, A_F = A_FF − A_FS A_SS⁻¹ A_SF, **exactly the Schur complement that joint/control
  deflation iterates on.** In the forward solve the hybrid and DPCR are the same Krylov method; they
  differ only in applying A_SS⁻¹ (Cholesky of E = A_SS, or of M̂). The difference that matters is the
  adjoint formula.
- Hybrid adjoint: d̂ = M̂⁻¹f, A_F w_F = J_F d̂, w_u = d̂ − M̂⁻¹J_Fᵀ w_F, w_S = C_S⁻¹ J_S w_u. In exact
  arithmetic w_u = K⁻¹f.

**Split rule (as proposed; corrected below).** ρ_i = (J_i M̃⁻¹ J_iᵀ) / c_i: rows with ρ_i ≫ 1 go to body
space. Structure matters too: joints form a tree and ground contacts touch one body, so both keep M̂
tree-sparse (O(N_b) factorization, Baraff-style). Body–body contacts close loops and are the natural
constraint-space rows. In Helhest every row is of the first kind, so the hybrid reduces to full body
space; its regime is manipulation, piles and self-contact.

**Expected effect.** An error in w_F reaches the gradient as δw_u = −M̂⁻¹J_Fᵀ δw_F, so (relative error of
w_u) ≈ ρ̂ × (relative error of w_F), with ρ̂_i = J_i M̂⁻¹ J_iᵀ / c_i ≤ ρ_i. The stiff rows leave the
subtraction, and the soft rows become safer because M̂ is "heavier" where the stiff rows hold. A_F is
also well conditioned (joint/control DPCR needed 7–9 iterations, cap 16), so PCR or Cholesky on A_F
should make little difference.

**Solver choice.** M̂: always Cholesky, because an inexact inner solve would change the operator between
PCR iterations; the adjoint reuses the factor. A_F: Cholesky if n_F is small, PCR if it is large.

**Open problems / limits.**
- Rows with c = 0 (truly rigid) cannot enter body space and have ρ = ∞. One direction, not worked out:
  project w_u onto the null space of the rigid rows instead of subtracting.
- Kučera's `exp/smoothed-gradients` branch (ca21b64) lowers the adjoint's contact compliance to 1e-6
  and calls 0 "exact". This raises ρ of the normal rows, so it probably worsens the cancellation.
- Prior art for the split itself: minimal coordinates with a Delassus matrix for contacts
  (Featherstone-style engines, Carpentier et al.) is its rigid limit; AGX; Peiret et al. 2019; Baraff
  1996 (linear-time Lagrange multipliers for trees). Not found: choosing the split by ρ_i to remove the
  adjoint cancellation, in maximal coordinates with compliant constraints.

**Possible use:** the core of a paper on "choosing the linear solver in differentiable contact
simulation", with the hybrid as the regime that targets gradient quality.

**Results (offline, 2026-11-12).** `test_scripts/deflation/adjoint_hybrid.py` (~20 s, CPU). Setup of
§5.3 / `adjoint_accuracy.py`: 25 systems per scene (last NR iteration of each step), 8 random loss
vectors f each, float32 solvers, against the float64 solution w_u = K⁻¹f. This measures only the error
the linear solve adds to one adjoint step, not the error of the simulation's gradient. "Amplification"
is the exact factor ‖M̂⁻¹J_Fᵀw_F‖/‖w_u‖.

Share of draws with > 10% error in w_u (median error in brackets), obstacle scene:

| A_F solver | engine (S = none), amp ≈ 30 | hybrid S = joint/ctrl (18 rows), amp ≈ 2.5 |
|---|---|---|
| PCR cap 16 (engine today) | 42% (5.4e-2) | 2% (2.6e-4) |
| PCR cap 16 + 1 IR step | 38.5% (1.5e-2) | 0% (1.0e-5) |
| PCR cap 16 + 2 IR steps | 37.5% (1.1e-2) | 0% (8.4e-6) |
| PCR cap 32, no IR | 38.5% (1.1e-2) | 0% (3.0e-6) |
| PCR cap 48, no IR | 2.5% (3.3e-3; 42% > 1%) | 0% (3.0e-6) |
| Cholesky | 0% (8.2e-6) | 0% (2.3e-6) |
| Cholesky + 1 IR step | 0% (1.0e-7) | 0% (1.0e-7) |

Terrain scene, same rows: engine 25.5% → 4.5% → 4.0% | cap 32 4.0% | cap 48 2.0% | Cholesky 0%;
hybrid 2% → 0% → 0% | 0% | 0% | 0%. Other splits (both scenes): S = all contacts (amp ≈ 10–12) and
S = ρ > 1e2 (amp ≈ 7–8) give 0% with capped PCR. S = contact normals only changes nothing (amp ≈ 30).
Full body space has median 2.8e-4 on obstacle, worse than the hybrid, because the sticking friction rows
put 1/c ≈ 5e5 into K.

Iterative refinement (IR) works on the full adjoint system M w_u + Jᵀw = f, J w_u − C w = 0. The residual
needs only products (no C⁻¹, so c = 0 is allowed), and the correction uses the same split and solver. A
step contracts the error by η ≈ amplification × (relative error of the inner solve) and converges only
if η < 1.

Findings:
- **The subtraction alone is not the problem.** With an exact w (float32 Cholesky of A) the engine's
  formula gives ~1e-5, and one IR step brings every variant to the float32 floor (~1e-7). The §5.3
  sentence "The formula, not the solver, limits the accuracy" overstates it: the subtraction amplifies
  the error of the capped solve by ~20–60, and the two together limit the accuracy.
- **IR does not rescue the engine under the iteration cap.** With capped PCR η = 30 × (0.1–0.4) > 1. IR is
  no better than the same number of extra PCR iterations and worse than one long run, because each step
  restarts PCR.
- **The hybrid makes the iterative regime work.** Amplification drops from 30 to 2.5 and PCR converges in
  ~16–20 iterations (the engine's A is not converged at 48): 2% at the engine's budget, 0% with one IR
  step or cap 32.
- **Corrected split rule.** What matters is the share of the loss push a row group absorbs, not ρ_i. In
  Helhest the joints hold each wheel in 5 of 6 directions and absorb most of a random push: moving the 18
  joint/control rows cuts the amplification ~12×, more than any ρ threshold; moving the contact normals
  does nothing. It is also the best split for float32: the joints' moderate c (≈ 0.011) keeps M̂ well
  conditioned, while sticking friction rows (c ≈ 2e-6) are better left in constraint space.
- Caveat: the PCR helper stops at an absolute tolerance of 1e-5, so small IR corrections in the hybrid
  sometimes run 0 iterations. This understates IR there; the engine rows are not affected.

**Prior art for the amplification (found 2026-11-12).** The engine's adjoint evaluates
K⁻¹f = M̃⁻¹f − M̃⁻¹Jᵀ(C + JM̃⁻¹Jᵀ)⁻¹JM̃⁻¹f, the Woodbury formula with base M̃, so the mechanism is known:
- E. L. Yip, "A note on the stability of solving a rank-p modification of a linear system by the
  Sherman–Morrison–Woodbury formula", SIAM J. Sci. Stat. Comput. 7 (1986) 507–513.
- B. Hashemi, Y. Nakatsukasa, "Instability of the Sherman–Morrison formula and stabilization by iterative
  refinement", arXiv:2510.01696 (2025): same mechanism; one fixed-precision IR step restores backward
  stability. Our data agree for direct solves.
- L. Shu et al., "Same Physics, Different Gradients: A State-of-the-Art Report on Differentiable Physics
  Simulation", arXiv:2611.12162 (Nov 2026): names convergence-aware adjoints as an open problem. The part
  read does not discuss the dual adjoint formula or this amplification.

**Updated publication view.** The amplification is not novel, and for direct solvers the answer is "add
one IR step". The open problem is the budget-limited iterative adjoint: the textbook fix fails (η > 1),
and a structural split fixes it by making η small.

**Which simulators have the amplification, and when it hurts (2026-11-12).** From the papers: Simple (Le
Lidec, Carpentier et al. 2024, arXiv:2409.07107) and Nimble (Werling et al. 2021, arXiv:2103.16021) use
the same Woodbury-form structure. Engines that solve the full KKT system (Dojo, Belbute-Peres et al.
2018), work in primal space (MJX, MuJoCo Warp, Brax), or differentiate solver iterations (Warp XPBD,
DiffTaichi, Qiao et al. 2021 reverse PGS) do not. Kamino is not differentiable.

The structure is present when all three hold:
1. **The gradient is the derivative of the converged step solution**, not of the solver's iterations.
2. **The velocities are eliminated**: the engine solves a Schur-complement (Delassus) system for the
   forces, then reconstructs velocities as free motion + M⁻¹Jᵀ × (constraint quantity). Solving the full
   KKT system jointly has no such subtraction.
3. **The derivative passes through that elimination**, in reverse mode (ostrich, w_u = d − M⁻¹Jᵀw), in
   forward mode (Simple, dv⁺/dθ = dv⁺/dθ|_λ − Δt M⁻¹J_cᵀ C A⁻¹ B(…)), or by AD of λ = A⁻¹b,
   v = v_free + M⁻¹Jᵀλ. Rigid or compliant constraints do not matter.

It damages the gradient only if, in addition:
4. **The constraint solve is inexact** (iteration cap, tolerance, float32), with relative error ε.
5. **The amplification ‖M⁻¹Jᵀw‖/‖w_u‖ is large in the scene**: stiff constraints that absorb most of the
   loss push. It depends on the scene and the loss direction; ~20–60 on our systems.

The gradient error is then ≈ amplification × ε, and one IR step repairs it only if that product is < 1.

| | 1 | 2 | 3 | 4 inexact solve | 5 large amp. | harmful? |
|---|---|---|---|---|---|---|
| Ostrich | ✓ | ✓ | ✓ adjoint | ✓ capped PCR, float32, GPU | ✓ joints | yes: 42% / 25% bad single-step gradients |
| Simple | ✓ | ✓ Delassus | ✓ forward mode | ✗ direct QR, likely float64 | possible | probably not |
| Nimble | ✓ | ✓ A = JM⁻¹Jᵀ | ✓ | ✗ direct pseudoinverse, likely float64 | ✓ clamping contacts (true value exactly 0) | probably not |

Not verified: the precision Simple and Nimble actually use (inferred from their CPU C++ code bases,
Pinocchio and DART), and other dual engines (e.g. Jade). Publication angle: the structure is common and
harmless with direct float64 solves, and becomes harmful on the GPU (float32, budgeted matrix-free
solves), where ostrich is and Kamino-style engines are heading. A demonstration outside ostrich would run
Simple's derivative formula with an iterative float32 solve.

**Claim for a paper (2026-11-12).** The hybrid restores, in maximal coordinates with compliant constraints,
what minimal-coordinate engines get for free, the elimination of the joints from the constraint system,
without giving up the maximal coordinates that GPU parallelism favours. (Simple and Nimble work in minimal
coordinates, so their systems hold only contact rows; the joint-space mass matrix is the rigid limit
c_joint → 0 of M̂. Engines that could benefit: ostrich, Kamino if made differentiable, SPOOK/AGX-style
engines.)

**In-engine trajectory test of the adjoint solve (2026-11-13).**
`test_scripts/deflation/adjoint_trajectory.py` (~25 s per scene). It runs the engine on the obstacle and
terrain scenes (dt 0.03, 25 steps, wheel target 6.0, default config), saves the rollout, and repeats the
backward pass on that one trajectory with different linear solvers inside `step_backward` (swapped by the
script on the CPU; no change in `src/`). Gradient: dL/d(wheel target velocity) at every step before an end
step T ∈ {5, 10, 15, 20, 25}. Losses: 8 random velocity weight vectors at T (40 gradients per scene) and
chassis x / y position at T (10 per scene).

Background: `tests/differentiable_simulator` at the production PCR budget (16 iterations, tol 1e-5) passed
13 of 13 scripts, but the adjoint PCR needed at most 7 iterations there, so those tests do not exercise the
capped regime.

Harness checks pass: dense A vs the engine's operator 3e-8; CPU port of PCR vs the engine's GPU PCR,
gradient difference 2e-6; converged float64 elimination vs the dense reference 7e-7.

*Result 1: error against the converged adjoint* (dense float64). Whole horizon, default forward pass,
relative error p50 / p90, share of gradients with > 10% error, worst cosine:

| adjoint solver | obstacle, velocity loss | obstacle, position loss | terrain, velocity loss | terrain, position loss |
|---|---|---|---|---|
| engine (GPU PCR, cap 16) | 2.2e-1 / 6.5e-1, 60%, 0.75 | 3.0e-2 / 3.7e-1, 30%, 0.91 | 1.4e-1 / 3.1e-1, 65%, 0.93 | 7.4e-2 / 4.9e-1, 40%, 0.93 |
| PCR cap 32 | 6.0e-2 / 3.2e-1, 45%, 0.84 | 9.3e-3 / 8.6e-2, 10%, 0.98 | 2.3e-2 / 7.5e-2, 5%, 0.99 | 2.1e-2 / 1.1e-1, 10%, 0.98 |
| joint/ctrl eliminated, P = diag(A), cap 16 | 9.3e-3 / 1.3e-1, 12%, 0.93 | 5.5e-4 / 5.3e-2, 10%, 0.995 | 1.6e-2 / 3.9e-2, 0%, 0.998 | 1.5e-2 / 9.8e-2, 10%, 0.98 |
| joint/ctrl eliminated, P = diag(A_F), cap 16 | 6.0e-4 / 1.6e-2, 0%, 0.997 | 2.7e-4 / 2.6e-3, 0%, 0.9998 | 4.4e-3 / 1.6e-2, 0%, 0.9995 | 8.8e-3 / 6.0e-2, 0%, 0.998 |

The engine's adjoint PCR reached the cap in 59% (obstacle) and 61% (terrain) of the solves; with the
elimination and diag(A_F) in 25% and 40%. A tight forward pass (`--forward tight`) gives the same picture.
Claim 1 (the capped solve makes the gradient materially wrong) holds: 30–65% of the gradients are off by
more than 10%. Claim 2 (the elimination repairs it at the same budget) holds: no gradient above 10%, better
than PCR with twice the budget in every cell, median error lower by a factor 370 / 110 / 32 / 8 (the last
misses the 10× mark fixed before the run). Single run; the forward pass is not bit-reproducible on the GPU.

*Result 2: error against finite differences* (`--fd`, tight forward pass, one wheel target perturbed for all
steps, eps 1e-2 and 1e-3, gradient summed over steps):
- While Newton converges (2–3 iterations per step), the converged adjoint matches FD to 0.1% for velocity
  losses, also in the flat-ground control (`--scene flat --fd --dt 0.01 --drive-velocity 3`, up to T = 15).
  These steps are free flight (start at z = 0.6, contacts carry less than 0.005 N), so this does not
  validate the adjoint through contact.
- From the landing on, the first step where Newton hits its cap (step 5 at dt 0.03, obstacle and flat;
  step 19 in the flat control), the converged adjoint departs from FD: 15–47% at T = 6, 57–65% at T = 8,
  84–145% at T = 10–12 in the obstacle scene, where FD is still stable (eps 1e-2 and 1e-3 agree to 12% or
  better). Later, and from T = 8 in the terrain scene, FD itself is unstable.
- The adjoint solver makes no visible difference there (T = 8: reference 0.569, engine PCR 0.540,
  elimination 0.569).
- Raising the Newton cap from 20 to 100 lowered the forward residual 10–100× but not the mismatch (ad-hoc
  run). The cause is in the next entry.
- Position-loss gradients could not be validated: FD is at single-precision resolution, and where the two
  eps agree (flat control, T = 15) the adjoint is 32% off.

Consequences for idea 7.2:
- The numerical claim is confirmed at trajectory level: the capped adjoint solve loses 20–60% against the
  converged adjoint, and the elimination with diag(A_F) removes that at the same budget. With diag(A),
  10–12% bad gradients remain in three of four cells.
- The practical claim is not supported on these scenes: where PCR is capped, the converged adjoint is itself
  50–100% away from FD. Both start when the wheels load up and Newton stops converging.
- Before 7.2 can claim better gradients, the larger error has to be removed, or a scene found where the
  converged adjoint matches FD while PCR is still capped (found: the chains below).

The scripts behind `tab:adjoint-elimination` are `test_scripts/deflation/adjoint_equivalence.py` and
`deflation_forward_precond.py` (rerun 2026-11-13, numbers unchanged).

**Why the adjoint disagrees with FD once contacts carry load (2026-11-13).** Ad-hoc scripts (not in the
repo), flat-ground and obstacle scenes at dt 0.03, wheel target 6.0, tight solver settings (200 PCR
iterations, tol 1e-8, 20 Newton iterations), single time steps, loss L = w·u⁺ with random w, gradient
w.r.t. the three wheel targets.

1. *The onset is the landing.* The first step with a loaded contact (480–580 N) is step 5 at dt 0.03 and
   step 19 at dt 0.01. All agreement with FD above is free flight; `test_helhest_gradient.py` (1 and 5
   steps of 0.01 s from z = 0.6) runs entirely in free flight.
2. *The matrix of the Newton step is not the Jacobian of the residual once constraint forces are nonzero*,
   and the adjoint reuses it. Test: one Newton step with an exact linear solve, residual change against the
   predicted −R. At λ = 0 the prediction is exact. At the exit iterates of loaded steps the dynamics rows
   are off by 41–77% of |R| (it vanishes with the pose held fixed: a term ∝ dt²·λ from force directions and
   lever arms), and the normal rows by 15–28% (cause not isolated).
3. *Friction rows treat the weight w as a constant* (Picard / frozen), but for a sliding contact w is
   proportional to the slip speed. At flat step 6 the velocity block of a friction row pair has singular
   values (1.064, 1.063) in the engine's matrix and (1.063, 0.000) in the FD Jacobian: the engine models
   sliding friction as viscous.
4. *Forward pass.* With this matrix Newton stalls: exit residual 1e-2 to 1e-3 after 20 iterations, 1e-3 after
   100, 5e-5 after 3000, never the 1e-6 requested. Exact linear solves give the identical history, so the
   linear solver is not the cause. With the FD Jacobian (friction lag frozen) Newton reaches 1e-5 from the
   engine's exit iterate in 2–4 iterations.
5. *Adjoint.* At that root, relative error against re-solving the step with perturbed targets:

   | step | IFT, FD Jacobian | IFT, engine matrix | engine `step_backward` | FD through `engine.step` |
   |---|---|---|---|---|
   | flat 4 (free flight) | 0.0% | 0.0% | 0.0% | 0.0% |
   | flat 5 | 0.1% | 58% | 58% | 26% |
   | flat 6 | 0.1% | 48% | 48% | 6% |
   | flat 7 | 0.2% | 70% | 70% | 77% |
   | obstacle 5 | 0.1% | 4.3% | 4.3% | 8.9% |
   | obstacle 6 | 0.1% | 6.5% | 6.5% | 10% |

   The implicit-function-theorem gradient is right when the matrix is the Jacobian, so the engine's adjoint
   error comes from the matrix, not from the unconverged state. FD through the engine is also off under load,
   because the forward step is not converged. Replacing one row group of the engine matrix by the true rows
   (flat 5 / 6 / 7): friction rows → 18 / 14 / 12%, normal rows → 29 / 32 / 51%, dynamics rows →
   54 / 46 / 68%. For this gradient the friction rows matter most.
6. *Friction above the Coulomb limit.* At the exit of loaded steps the contacts carry |λ_f| = 1.1 to 2.0 ×
   μλ_n, still after 3000 iterations. Scaling these |λ_f| by 0.8 to 1.2 leaves the friction residual
   unchanged to three digits: above the limit the rows constrain only the direction (`gap` clamps at 0 and
   the weight divides by the unclamped lagged magnitude). With the lag tied the system is degenerate there,
   so item 5 uses the lag-frozen system.
7. *Ruled out:* the adjoint linear solver, the forward linear solver, the `pose_vjp` switch. The `frozen`
   friction mode of the adjoint is worse (40–70% single-step error at flat step 5).
8. *Limits.* Five loaded steps in two scenes, one loss type, one parameter. Steps with all contacts sticking
   (flat 8, 9) could not be analysed (the root search diverged), although the single-step adjoint is 28–45%
   off FD there. The cause of the normal-row mismatch is open. An A/B with
   `relaxation.friction = bilateral_patch` was inconclusive (adjoint off before landing too).

Consequence for idea 7.2: under load the dominant gradient error is the linearization that the Newton step
and the adjoint share, not the adjoint's linear solve. It also makes Newton hit its cap. The solver error
that 7.2 removes stays second-order until that is fixed.

**Scene check: contact-free articulated chains (2026-11-20).**
`test_scripts/deflation/adjoint_articulated.py` (~2 min per comparison, ~25 min for the 12-link FD check).
Question: is there a scene where the converged adjoint agrees with FD while the engine's adjoint PCR still
hits the cap? Scene: N links in a row, revolute joints (axis world x), pivot fixed, no collision shapes,
gravity, every joint velocity-controlled (ke = 100), link masses alternating by a factor 1 or 100, dt 0.01,
40 steps, default config. Gradient: dL/d(joint target velocity) of every joint at every step before
T ∈ {5, 10, 20, 30, 40}. Losses: 8 random velocity weights, tip y and tip z position.

Without contacts, eliminating the joint and control rows is a direct solve (0 iterations). The new
`joints_*` variant eliminates only the joint rows and iterates on the control rows, the non-degenerate
analogue of keeping contact rows in F.

*Result 1: against the converged adjoint*, velocity losses, whole horizon (40 gradients), rel. error p50,
share > 10%, adjoint PCR cap hits:

| adjoint solver | 6 links, ratio 1 | 6 links, ratio 100 | 12 links, ratio 1 | 12 links, ratio 100 |
|---|---|---|---|---|
| engine (PCR cap 16) | 5.7e-2, 20%, cap 99% | 3.1e-2, 2%, cap 86% | 7.1e-2, 32%, cap 100% | 5.4e-2, 18%, cap 86% |
| PCR cap 32 | 6.4e-3, 0% | 7.5e-3, 0% | 1.7e-2, 0% | 7.3e-3, 0% |
| joints eliminated, diag(A_F) | 9e-6, 0% (6 its) | 1.3e-3, 0% (5 its) | 1.4e-3, 0% (14 its) | 1.6e-3, 0% (6 its) |
| joint + control eliminated (direct) | 1e-6 | 1e-6 | 2e-6 | 1e-6 |

Forward Newton converges in 2–4 iterations at every step.

*Result 2: against FD* (12 links, ratio 100, tight forward, eps 1e-2; FD spread between eps 1e-2 and 1e-3 is
7–38%, so FD resolves a few %). Velocity losses, relative error of the step-summed gradient:

| T | reference | engine | joints eliminated |
|---|---|---|---|
| 5–20 | 1.0–5.3% | 1.5–6.2% | 1.0–5.3% |
| 30 | 1.9–2.7% | 5.0–5.2% | 1.8–2.7% |
| 40 | 2.7–5.3% | 11.6–13.8% | 2.7–5.4% |

Tip z: reference 0.8–3.7% vs engine 1.8–7.4% (T ≥ 10). Tip y at T ≤ 10 and tip z at T = 5: FD unusable
(spread ≥ 0.45, or FD = 0). With 6 links the gap is smaller (reference ~1%, engine 1–4%).

Findings:
- **The gate passes.** The converged adjoint is within FD resolution, and the engine's adjoint PCR hits the
  cap in 86–100% of solves. At T = 40 the engine is 12–14% off FD, against 3–5% for the exact adjoint; the
  solver error is visible against the true derivative and grows with the horizon.
- **Eliminating only the joint rows is as good as the exact adjoint against FD**, at 5–14 iterations. The
  engine's error grows with chain length (6 → 12 links: p50 5.7e-2 → 7.1e-2); the joints-only variant needs
  more iterations on the longer uniform chain (6 → 14), so the control block is not free either.
- **Position losses are limited by the absolute tolerance, not the cap.** Their right-hand sides are small
  (‖b‖ 5e-4 to 2e-2, vs ~0.4 for velocity losses), so atol = 1e-5 stops PCR at a relative accuracy of 1e-2
  to 1e-3: cap 32 gives exactly the cap-16 numbers (12 links, ratio 100: p50 3.5e-2, max 0.37, 20% > 10%),
  and the joints-only variant sometimes returns a zero gradient. The engine uses the same atol. An adjoint
  solve needs a relative (or C⁻¹-weighted) criterion ("adjoint stopping test", §7.2).
- Limits: one chain topology, one control gain, single runs, FD at float32 resolution, no contacts, so this
  shows the joint part of the claim only.

## Ostrich itself: GMRES on a non-symmetric A (branch `feat/stiffness-form`)

Found 2026-12-10 in the ostrich remote; code read, and run on the wheeled baselines. Not merged into `main`.

**Where.** Branch `feat/stiffness-form` (Ales Kučera), head **3ab6a16** (2026-12-09), 21 commits ahead of
`main`: 7d4a7e6 (first GMRES solve), b6977d0 (graph-capturable GMRES), 80ae174 (convergence stop in a nested
`capture_while`), 39a1469 (`gmres_fused`, one launch per solve), 58ebad9 (keeps only the fbsoc friction
model; the "stiffness form" solve was dropped, tag `archive/stiffness-form-experiments`). Files:
`src/ostrich/optim/fbsoc.py`, `optim/capturable_gmres.py`, `optim/gmres_fused.py`.

**What.**
- `nr.friction_model = "fbsoc"`: Fischer–Burmeister on the second-order cone. The normal and two friction rows
  of a contact are one 3-vector equation (De Saxcé's modified velocity, Jordan-algebra square and root) with
  its exact Newton derivative, instead of the default `"w"` model that freezes the friction weight.
- The Newton matrix stays in compliance (Schur) form but is **not symmetric**: non-contact rows as before,
  (A x)_c = J_c M⁻¹ Jᵀ x + C_c x_c; the three rows of contact k are
  (A x)_rows = G_k (J M⁻¹ Jᵀ x)_rows + E_k x_rows / dt with dense 3×3 blocks G_k, E_k (`fbsoc.py: schur_row`);
  plus reg·x on every row.
- `linear.solver = "gmres" | "gmres_fused"` (required with fbsoc, and only with it): one cycle of GMRES(m),
  m = `linear.max_iters`, x0 = 0, right Jacobi preconditioning, classical Gram–Schmidt twice; stops at
  |r| ≤ max(tol|b|, atol). `gmres` supports one world only. The branch also adds `pcr_fused`.
- Limits: isotropic Coulomb friction, `relaxation.friction = cone`, complementarity contacts; no gradients
  (`step_backward` raises); no batched line search.

**Run on the wheeled baselines (2026-12-10).** Scenes and engine yaml of `data/baselines/wheeled/`, only
friction model and solver switched; `dump_wheeled_systems.py --fbsoc` with the branch's `src` (git archive of
3ab6a16) first on PYTHONPATH. Systems in `data/baselines/wheeled_fbsoc_gmres/` (adds G3, E3; `pcr_*` hold the
GMRES outcome).
- Bug: a contact between two static shapes (mesh rim on the ground plane) has k_n = 0, so ρ = 1/(dt k_n) = ∞
  and fbsoc writes NaN into G, E and the rhs. The script drops static–static pairs in `--fbsoc` mode.
- 5–63% of the solves have |b| < atol = 1e-3 and stop at 0 iterations.
- Taros stalls: relative residual median 0.12–0.70 at the cap 26 on all three maps (84% at cap on stairs).
  Helhest and Jackal mostly reach ~1e-3.
- Newton still runs all 16 iterations, as with the default model.

**Consequence for deflation.** Unit-vector deflation is block elimination, valid for any A with A_SS
nonsingular; only the Krylov method changes (PCR → GMRES). Since fbsoc only rewrites contact rows,
**S = joint/control keeps A_SS SPD, so the Cholesky factor carries over unchanged**; only A_FS ≠ A_SFᵀ, which
enter as products. Contact rows in S would make A_SS non-symmetric (LU, pivoting) and should be added as whole
contacts, with a symmetrised score. The SPD theory (A-norm, κ_eff, Proposition 1) does not carry over; see
deflated GMRES (Erhel, Burrage & Pohl 1996; Gaul, Gutknecht, Liesen & Nabben 2013). Not tested: offline
joint/control elimination + GMRES on the stored fbsoc taros systems.

## In-engine row selection by ρ: pivoted Cholesky and top-k (2026-12-10)

Two DPCR row-selection options in the engine (0218d61), compared with the strength rule on the wheeled
baselines. ρ_r = (A_rr − c_r)/c_r with c = C + regularization; theory in §4 `sec:z-rho`.

**Engine options** (`src/ostrich/optim/deflation.py`, `LinearSolverConfig`)
- *ρ-pivoted Cholesky*: `linear.deflation = "rho_pivoted"`, `deflation_max_pivots` (16),
  `deflation_rho_tau` (1e2). Factors the joint/control rows, then each round adds the row with the largest
  Schur-updated ρˢ ≥ τ and appends one row to L. No second factorization, fixed launch count (3 kernels ×
  budget), graph capturable, adjoint factor reuse unchanged. Every pivot has d_p ≥ (1+τ)c_p, so the
  singular-A_SS fallback (to_do item 4) is not needed.
- *DPCR + 8 ρ rows*: `deflation = "joint_control"`, `deflation_strength_rows = 8`,
  `deflation_row_score = "rho"`. The strength rule with raw ρ as the score (one O(N_c) kernel instead of the
  all-pairs one); ranking, factor, fallback and adjoint are shared.

**Checks**
- `tests/test_deflation.py`: dense-solve accuracy, GPU pivots = float64 reference, L Lᵀ = A_SS, pivot bound,
  top-8 ρ rows = float64 top-8, graph capture, adjoint with and without factor reuse.
- 397 wheeled systems: the engine's pivot count always equals the float64 reference. Where the rows differ
  (13–37% of systems on flat ground and stairs) the picks are left/right near-ties, within 0.015% in ρ.

**Wheeled baselines** (dt 0.02, 2 s, `examples/conf/engine/ostrich.yaml`, Jacobi on diag(A_F), PCR cap 26).
PCR iterations median/p90, share at cap, singular-factor fallbacks. Data:
`data/baselines/wheeled_dpcr8_schur/` (strength), `wheeled_dpcr8rho_schur/` (ρ top-8),
`wheeled_dpcr_rho_schur/` (pivoted). No NaN, same distances, stairs climbed in all runs.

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

**Terrain scene** (`engine_dpcr.py`, Helhest on the mesh, contact compliance 1e-4, RTX 3090, W = 1; single
runs, times are noisy, e.g. DPCR + 8 strength rows 5.5 vs 9.0 ms per step; iteration counts are reliable):

| variant | PCR med | at cap | setup ms / Newton it. | ms / step |
|---|---|---|---|---|
| Jacobi PCR | 16 | 92% | 0.005 | 8.8 |
| DPCR + 8 strength rows | 5 | 2.3% | 0.059 | 5.5 |
| DPCR + 8 ρ rows | 5 | 1.0% | 0.052 | 4.9 |
| DPCR, ρ-pivoted (τ 1e2, ≤ 16) | 11 | 21% | 0.163 | 11.2 |

τ sweep (budget 8): τ 1e2 → 10 iterations, τ 10 → 7, τ 1 → 6; setup ≈ 8 µs per pivot round (0.10 ms at
budget 8, 0.17 ms at 16).

**Findings**
- **ρ is at least as good a score as strength**, and cheaper: clearly better on the hard scenes (Jackal
  stairs p90 19 → 8, terrain cap hits 2.3% → 1.0%).
- **Ignoring redundancy costs robustness, not iterations.** ρ top-8 has the most fallbacks (11 on Jackal vs 4
  for strength): near-identical rows (both edge points of a tyre) make A_SS singular in float32. The pivoted
  rule has none by construction.
- **Pivoted at τ = 1e2 picks too few rows** (median 1–5) and needs more iterations than either top-8 rule.
  More stiff rows, even redundant ones, help more than strictly non-redundant ones. A fixed τ is
  scene-dependent because ρ scales with 1/c.
- **Setup is dominated by the factorization**, not the score (0.052 vs 0.059 ms); the pivoted rule adds its
  sequential rounds on top.

**Next steps suggested by this**
- Fixed-count pivoting (τ ≈ 0, k = 8 or 16): only timed on recorded systems so far (τ = 1e-3,
  `gnn_research.md`, section 1), not in rollouts. The Kaporin rows (last section) also fill the slots
  without a fallback.
- Fewer pivot rounds: stop once a round finds nothing (`capture_while`), or pick several non-coupled pivots
  per round. Or choose τ from the target condition number (κ ≲ λ_max(1+τ)).

## Idea: learned coarse vectors Z₂ from a GNN (2026-12-11)

**Superseded.** `gnn_research.md` replaces the network output and loss proposed here (score rows instead of
predicting vectors), and the go/no-go test in the last section came out negative. Still useful:

**Why wheel vectors are not general.** They assume that the stiff rows on one body push in nearly the same
direction (one contact patch) and that friction rows share a tangent frame. Isotropic contacts take t1, t2
from their own normal (`orthogonal_basis(n)`, `friction_constraint.py`); only wheels with `axis_local` share
t1. A spike under the chassis gives one body with very different normals, and a flipped robot has unloaded
wheels. The body motions of `stiffness_from_bodies` (section below) solved this without learning.

**Structure Z = [Z₁ | Z₂].** Unit columns Z₁ eliminate rows. Non-unit columns Z₂ remove k directions in every
PCR iteration but keep the rows. One merged factor: block Cholesky of ZᵀAZ has the factor of A_SS as its
leading block and chol(Z₂ᵀA_F Z₂) as its trailing block. Fixed k for graph capture, identity entries for
unused columns.

**A bad prediction costs time, not correctness.** An extra column cannot raise λ_max or lower λ_min
(interlacing). Accept a column only if zᵀA_F z ≥ (1+τ)·zᵀCz, which rejects redundant ones and keeps E well
conditioned.

**What learning cannot do.** It does not add robustness in scenes unlike its training data; that has to come
from the deterministic part. It also does not replace columns: a budget that is too small stays too small.
(The earlier statement that every soft mode needs its own column holds only if the Jacobi diagonal is not
recomputed; see `gnn_research.md`, "Why one row removes a stiff and a soft mode".)

**Cost** (estimates): launches dominate, ~8 unfused kernels ≈ 20–40 µs, one fused kernel ≈ 5–10 µs. The
inputs cost more (`gnn_research.md`, section 2).

**When rows change (from the code)**
- Joint, control and contact-normal rows are fixed within a time step: collision detection runs before
  `engine.step`.
- A contact's two friction rows are active only if μ·λ_n of the previous Newton iterate exceeds
  `relaxation.friction_load_gate` (default 1e-6). With a cold start, Newton iteration 0 has no friction rows;
  later iterations can switch them on or off.
- Which rows are stiff also changes between Newton iterations: the Fischer–Burmeister linearisation scales J by
  ∂φ/∂gap and sets c = (∂φ/∂λ + compliance)/dt², so a row that flips between pushing and separating (or stick
  and slip) flips between ρ ≫ 1 and ρ ≪ 1. In `CONTACT_EQUALITY` mode only the friction gate changes.

## Direct Cholesky of the whole A as the baseline DPCR has to beat (2026-12-14)

The question: is it faster to factor the whole A every Newton iteration and solve
it directly, rather than to deflate and iterate? Measured in the engine on the
9 wheeled scenes (eb91220).

**Engine option** (`linear.solver = "cholesky"`, `src/ostrich/optim/direct_cholesky.py`)
- Per world, the active rows are moved to the front, the dense active block of A is assembled and factored
  by a blocked Cholesky in B × B tiles, then blocked forward/back substitution, with `cholesky_refine_steps`
  steps of iterative refinement (float32 residual).
- The factorization runs in the preconditioner phase, once per Newton iteration. Graph capturable, also used
  by the adjoint. Tests: `tests/test_cholesky_solver.py` (16).
- **Float64 is required.** Float32 Cholesky of the whole A breaks down: Jackal stairs has cond(A) 1.8e11 and
  cond(D A D) 3e7 > 1/ε₃₂, and LAPACK `spotrf` fails too. B = 40 in float64 (~6 tiles of shared memory; 64 does
  not fit on the RTX 3090, and Warp then only warns and returns garbage). DPCR never needs this because it
  factors only the well-conditioned A_SS.

**Setup**
- `test_scripts/deflation/time_wheeled.py`: dt 0.02, 100 steps, one world,
  `examples/conf/engine/ostrich.yaml` (Newton cap 16, PCR cap 26, tol = atol =
  1e-3); RTX 3090 (cuda:0). Data: `data/baselines/wheeled_timing.json`.
- Both passes replay one CUDA graph per step, as production does; iterations and residuals are recorded inside
  the graph (`engine_dpcr.py` `graph_rollout`, `NewtonSolveRecorder`).
- *ms per step*: median over 5 states in the last 80% of the rollout (100 warm-up + 100 timed replays). *Per
  Newton iteration*: the per-component profiler, counting only the iterations the production step runs. Newton
  and PCR statistics are over the last 80% of steps.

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
1. **On the RTX 3090 the direct solve is not a threat: DPCR + 8 ρ rows is 1.6–3.5× faster on the 7 non-flat or
   large scenes.** Cholesky wins only on Jackal flat (2.75 vs 3.1 ms) and ties on Helhest flat. The cost per
   Newton iteration explains the gap (TAROS surface: (2.14 − 0.37) × 16 ≈ 28 ms vs 28.8 measured), so the
   factorization decides it.
2. **Direct linear solves barely reduce Newton iterations.** With Cholesky r0 the mean is at the cap of 16
   (≥ 15.9) on 5 of 9 scenes (Helhest surface, all TAROS scenes, Jackal surface) and 13.8–15.5 on Helhest flat,
   Helhest stairs and Jackal stairs, at most 1.6 below Jacobi PCR. The accuracy of the linear solve is not what
   limits Newton there; the likely cause is the nonlinear contact/friction problem (not diagnosed). Exception:
   Jackal flat, 15.6 with Jacobi, 8.7 with Cholesky r0, 8.4–10.4 with the DPCR variants.
3. **One refinement step only adds cost:** 5–21% slower than r0 with about the same residual and Newton counts
   (except Jackal flat, 8.7 → 7.4). The float32 residual hides the refinement's gain.
4. **Jacobi PCR remains the fastest on flat ground for Helhest and TAROS** (2 PCR iterations, almost no setup).
   DPCR + 8 ρ is the fastest on the 6 surface and stairs scenes, 1–9% ahead of strength rows (34% on Jackal
   flat, where it ran fewer Newton iterations at the timed states). Only differences ≳ 10% are reliable. ρ-pivoted
   is 25–65% behind DPCR + 8 ρ (2.3× on Jackal flat), mostly from its setup of 0.17–0.28 ms per Newton iteration.

**Comment: float64 runs at 1/64 of float32 speed on the RTX 3090.** This handicaps the Cholesky baseline:
- **Hardware.** GA102 (RTX 3090) has 2 FP64 units per SM against 128 FP32 lanes, ≈ 0.56 vs 35.6 TFLOPS for the
  whole GPU. Data-center GPUs run FP64 at 1/2 of FP32: A100 32 units per SM (9.7 vs 19.5 TFLOPS), H100 SXM 64
  (34 vs 67).
- **The per-SM rate counts**, because one world is factored in one thread block, on one SM: ≈ 6.8 GFLOP/s on the
  3090. The padded K = 280 block (TAROS surface) needs K³/3 ≈ 7.3 MFLOP ≈ 1.1 ms, the same order as the measured
  1.77 ms setup (which includes the assembly). So the factor is plausibly FP64-bound (estimated, not profiled).
- **On an A100/H100** the per-SM rate is 16–32× higher, so that 1.1 ms could fall to tens of µs, near DPCR's setup
  (0.06–0.10 ms), and the direct solve could be competitive on every scene. The 3090 result does not show that a
  direct solve loses on all hardware.
- **What does not change:** float32 cannot replace float64 on any GPU, DPCR stays in float32, and the Newton counts
  (finding 2) are hardware independent.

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
different worlds (6ae596e), RTX 3090 (cuda:0), single run.

**Setup**
- `test_scripts/deflation/time_multiworld.py --worlds 4 16 64` (16 min). Data:
  `data/baselines/multiworld_timing.json`. Same scenes, engine config (Newton cap
  16, PCR cap 26, tol = atol = 1e-3), dt 0.02 and 100 steps as before. J = Jacobi
  PCR, D = DPCR + 8 ρ rows, C = Cholesky without refinement (float64).
- **The worlds differ** (`time_wheeled.py` `world_variation`): flat and stairs start up to 0.3 m back, ±0.3 m
  sideways, yaw ±15°; surface starts within ±3 m with any yaw; drive speed × 0.7–1. World 0 is the one-world run, and
  a batch is the first W worlds of the larger ones. On surface at W = 64, 4–5 Jackals and up to 2 Helhests tip over;
  they were kept.
- **How a batch runs.** The PCR loop and the Newton loop each stop only when all worlds have converged (or at the
  cap), so the slowest world sets the iteration count.
- **Contact buffers** are shared by all worlds. With the defaults, Helhest on surface overflows the contact buffer at
  W = 16 (2733 > 1872) and also the mesh contact reducer at W = 64 (1.11M > 1M slots, no warning); 62 of 64 robots
  sank into the terrain. The scenes now size both buffers by W, and `graph_rollout` raises on overflow. Earlier W = 64
  runs on mesh terrain (to_do item 1) probably had this problem (not rechecked).
- *ms per step*: GPU time of `engine.step` for the whole batch, median over the last 80 steps; each solver runs its own
  rollout. This agrees with the replays of the one-world table within ~10% in most cases.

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
2. **Part of Jacobi's lead at W = 64 comes from stopping at the cap.** On TAROS surface and stairs and on Jackal stairs,
   91–100% of its batch solves hit the cap, the linear residual p90 is 0.10–0.35, and the median Newton residual is
   2.8–5.7× that of the other two. On flat ground it is fast and equally accurate, except on Jackal flat (Newton residual
   1.4–2.1× higher). On Jackal surface and the Helhest scenes the poorer solves do not show in the Newton residual.
3. **DPCR waits for the slowest world.** The need per world hardly changes with W (2–8 iterations), but the batch count
   grows: on Jackal surface from 5.8 to 19.8 for 2.9 per world.
4. **DPCR's ρ rows also fail on Jackal.** At W = 64, 7.5% of the world solves on flat and 3.1% on stairs fell back (to_do
   item 4). One failure refactors the whole batch, and the world continues without its ρ rows.
5. **Cholesky catches up but does not overtake DPCR.** At W = 64 it beats DPCR on TAROS flat, Jackal flat and Jackal
   stairs, is about level on Helhest flat, and is 1.2–2.4× slower on the other five (1.6–3.5× on seven scenes at W = 1).
   The fp64 comment above still applies.
6. **DPCR and Cholesky reach about the same Newton residual**, although Cholesky's linear residuals are 2.5–170× smaller
   (W = 64). Solving beyond DPCR's tolerance buys almost nothing here.
7. **Newton waits for the slowest world too.** On Jackal flat with Cholesky a world needs 7.6 Newton iterations, the batch
   of 64 runs 15.8. On the other scenes most worlds are at or near the cap by themselves.

The Newton residual measures how well each step's equations are solved, not the error of
the trajectory. Single run: treat differences below ~10% as ties.

**Next steps**
- Add ρ-pivoted Cholesky to this comparison: does it remove the Jackal fallbacks, and is its
  higher setup cost worth it at W = 64? (Kaporin rows remove them, but are slower: last section.)
- Reduce the waiting: a lower PCR cap for DPCR, checked against the Newton residual.
- A comparison at equal accuracy: time to reach a given Newton residual.

## Scaling with robot size: trains of 1 to 7 Jackals (2026-12-17)

How do the solvers scale when one robot grows? Same robot type, terrain and settings,
only the number of modules changes (21b07b7), RTX 3090 (cuda:0), one world.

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
4. **More accurate linear solves make the hardest steps worse.** From 2 Jackals on, the Newton residual p90 is 0.11–0.39
   for DPCR and Cholesky, against 0.008–0.04 for Jacobi; the medians differ by at most 1.8×. The extra runs show that
   this comes from stopping early, not from the method: converged Jacobi is as bad as DPCR, and DPCR stopped after 3
   iterations is as good as Jacobi at p90 (its median is 2.3× worse). Hypothesis: full Newton steps overshoot and an
   unfinished solve acts as damping; the engine's line search did not fix it.
5. **The Newton loop is the bottleneck for accuracy.** It never converges within 16 iterations with any solver.
6. **Two jumps in DPCR's time come from the implementation, not the method.**
   - *4 Jackals (k = 105):* setup takes 1.5 (triangular) and 2.7 ms (explicit), against 0.11 and 0.15 ms for k = 132. The
     library's triangular inverse is slow for this size with 128 threads: 1.68 ms, against 0.05 ms for k = 104. Fixed
     since by padding k to a multiple of 8, not re-timed.
   - *6 and 7 Jackals (k > 157):* the factor no longer fits into shared memory. Setup goes from 0.11–0.15 to 0.55–0.76 ms,
     and a triangular solve in blocks is slower (explicit is about 1.5× faster per step).
7. **Explicit is the better mode here**: as accurate as triangular and faster at every length
   except k = 105. That holds for the joint/control block alone; the dense inverse was inaccurate with
   ρ rows on MARV (k = 320).

The Newton residual measures how well each step's equations are solved, not the error of
the trajectory. Times at 6 Jackals scatter more than the others (up to ±10–15%).

**Next steps**
- Re-time 4 Jackals: k is now padded to a multiple of 8 (`RowDeflation.padded_size`, 105 → 112),
  so its 48 and 61 ms are probably outdated.
- Find out why full Newton steps fail on the hard steps: residual per Newton iteration,
  and which rows dominate it. Until then, a lower PCR cap for DPCR is worth testing: cap 3
  is the fastest variant measured here (15.1 ms).
- DPCR + 8 ρ rows on the same trains, to compare with the multi-world section.

## Stiffness-from-bodies: body motions as Z₂, without ρ rows (2026-12-17)

Can the stiff modes left after the joint/control elimination be removed without picking
contact rows, and also when the chassis touches the ground or the robot lies on its back?
(Wheel vectors miss those cases.) In 21b07b7, RTX 3090 (cuda:0).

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
beat this method and ρ rows. (2026-12-22: no-go for learned rows, last section.)

**Next steps**
- Check finding 2: spectrum of A_F after Z₂ on the stairs and surface systems.
- Reduce the fixed cost of a PCR solve; it hides the saved iterations for every DPCR variant.
- Body motions together with a few ρ rows (offline with six motions: Jackal stairs median
  1 iteration, against 4 and 5 for either alone).

The normal-driving runs can be repeated with `time_wheeled.py` (variant "DPCR + bodies";
it has no joint/control-only variant). The scripts of the unusual-pose runs are not in the repo;
`record_row_dataset.py` (last section) now sets up the same kinds of poses and records their systems.

## Greedy Kaporin rows in the engine, and is a learned row selection worth it? (2026-12-22)

Three steps: a new row score in the engine, a dataset of linear systems for learning to choose rows, and a
go/no-go test for such a network. On top of 844a2d3 (not committed at the time of writing), RTX 3090 (cuda:0).
Theory of the Kaporin number and the earlier offline results: `gnn_research.md`.

**Outcome**
- Kaporin rows work and never break the factorization, but every step is slower than with ρ rows.
- **ρ top-16 is the best rule in practice**, except on Jackal with 64 worlds, where ρ top-8 is 5–7% faster.
- **No-go for a network that picks 8 rows**: even the best 8 rows found by a search need more iterations than ρ
  top-16. With 16 rows there is little left to gain.

### Which score, and does updating matter? (offline, float64)

540 recorded wheeled systems, up to 8 rows after the joint/control elimination. "Updated" = the scores are
recomputed after each eliminated row. The 180 stairs systems:

| score | updated | κ median | κ p90 | iterations mean / p90 |
|---|---|---|---|---|
| ρ | no | 1.9 | 1.9e4 | 3.5 / 7 |
| strength | no | 10 | 3.8e4 | 4.8 / 9 |
| Kaporin | no | 17 | 1.3e5 | 4.9 / 9 |
| ρ | yes | 1.1 | 820 | 2.8 / 6 |
| strength | yes | 1.3 | 35 | 3.0 / 6 |
| **Kaporin** | yes | **1.1** | **34** | **2.6 / 6** |

- **Updating matters more than the score.** Without it Kaporin is the worst, because it picks copies of the same
  contact.
- With updating, Kaporin has a lower κ than ρ in 35% of all 540 systems and a higher one in 6% (against strength
  22% and 5%). It minimises log K, not κ, so a lower κ is likely but not guaranteed.
- A lower κ does not always mean fewer iterations: on Jackal flat updated ρ cuts κ from 1.3e6 to 1.4e4, but the
  iterations rise from 6.0 to 9.1.

### Engine option

`linear.deflation = "joint_control"`, `deflation_strength_rows = 8`, `deflation_row_score = "kaporin"`
(`src/ostrich/optim/deflation.py`, `_select_kaporin_rows`). CUDA only.
- Factor the joint/control rows, build A_F on **all** active contact rows, then run the greedy search in one
  launch per solve: pick the row with the largest gain, eliminate it, update, repeat.
- **No fallback needed.** A row is accepted only if its current diagonal is ≥ (1 + 1e-3)·c, and the search
  writes its own pivots into L, so nothing is factorized again. The guarantee comes from these two points, not
  from the score; ρ-pivoting has it too. The joint/control block itself has no fallback.
- Memory: 4·(N_c − n_fixed)² bytes per world for A_F, on all allocated contact rows.

Checks: `test_deflation.py`, `test_multi_world_solvers.py` and `test_body_deflation.py` pass (59 tests). On
recorded systems from 4 scenes log K matches a float64 greedy search within 0.03%, the factor error is ≤ 6.4e-7,
and none of the Kaporin factors failed (ρ: 6 of 192 on Jackal flat).

Setup in µs per solve, range over the 4 scenes (Jackal flat and stairs, Helhest and TAROS stairs):

| | ρ 8 | Kaporin 8 | ρ 16 | Kaporin 16 |
|---|---|---|---|---|
| 1 world | 59–89 | 191–568 | 62–104 | 294–832 |
| 64 worlds | 160–467 | 380–1706 | 196–549 | 544–2455 |

### Rollouts

The 9 scenes of `time_wheeled.py` (dt 0.02, 100 steps, `engine/ostrich.yaml`, triangular solves), single run.

One world, PCR iterations per solve and ms per step (fastest in bold):

| scene | it. ρ 8 | Kap. 8 | ρ 16 | Kap. 16 | ms ρ 8 | Kap. 8 | ρ 16 | Kap. 16 |
|---|---|---|---|---|---|---|---|---|
| helhest flat | 3.3 | 3.6 | 1.3 | 1.4 | 7.1 | 9.4 | **6.0** | 9.9 |
| helhest surface | 2.0 | 2.0 | 1.9 | 2.0 | **15.4** | 19.3 | 15.6 | 20.2 |
| helhest stairs | 1.9 | 1.6 | 1.1 | 1.2 | 6.7 | 10.7 | **6.5** | 11.9 |
| taros6 flat | 4.6 | 3.6 | 2.9 | 2.5 | 9.6 | 13.2 | **8.5** | 16.5 |
| taros6 surface | 1.9 | 1.9 | 1.9 | 1.8 | **11.7** | 18.0 | 11.9 | 18.0 |
| taros6 stairs | 2.7 | 2.4 | 1.7 | 1.5 | 8.5 | 15.4 | **8.0** | 18.5 |
| jackal flat | 5.2 | 6.7 | 3.1 | 4.6 | 4.5 | 8.4 | **3.4** | 6.0 |
| jackal surface | 2.2 | 2.2 | 2.1 | 2.2 | **8.0** | 12.5 | 8.3 | 13.7 |
| jackal stairs | 3.9 | 3.0 | 2.3 | 2.6 | 7.0 | 8.9 | **6.4** | 9.5 |

64 worlds, iterations per world / of the batch (the slowest world):

| scene | it. ρ 8 | Kap. 8 | ρ 16 | Kap. 16 | ms ρ 8 | Kap. 8 | ρ 16 | Kap. 16 | fallbacks ρ 8 | ρ 16 |
|---|---|---|---|---|---|---|---|---|---|---|
| helhest flat | 2.8 / 9.2 | 3.6 / 12.0 | 1.2 / 2.2 | 1.5 / 2.9 | 15.3 | 21.0 | **11.9** | 18.2 | 0 | 0 |
| helhest surface | 2.2 / 5.2 | 2.2 / 4.2 | 1.9 / 2.7 | 2.0 / 3.1 | 23.3 | 31.2 | **22.4** | 35.6 | 0 | 0 |
| helhest stairs | 1.9 / 6.9 | 1.9 / 5.9 | 1.1 / 2.0 | 1.2 / 2.1 | 15.0 | 19.6 | **12.4** | 22.1 | 0 | 0 |
| taros6 flat | 4.8 / 20.0 | 4.1 / 14.6 | 3.5 / 13.4 | 2.9 / 7.9 | 36.1 | 39.0 | **28.3** | 38.0 | 0 | 0 |
| taros6 surface | 2.1 / 6.8 | 2.0 / 5.6 | 1.9 / 4.7 | 1.9 / 5.5 | 28.6 | 47.7 | **26.6** | 55.8 | 0 | 0 |
| taros6 stairs | 3.0 / 13.7 | 2.5 / 9.4 | 2.1 / 9.5 | 1.7 / 5.0 | 29.3 | 37.7 | **24.5** | 43.1 | 0 | 0 |
| jackal flat | 7.8 / 23.6 | 9.0 / 23.9 | 4.5 / 22.8 | 6.0 / 23.6 | **26.4** | 28.3 | 28.0 | 31.5 | 7,772 | 14,030 |
| jackal surface | 3.0 / 20.0 | 2.8 / 19.1 | 2.6 / 19.2 | 2.6 / 18.7 | **26.0** | 36.2 | 27.9 | 42.1 | 2 | 0 |
| jackal stairs | 4.9 / 22.6 | 4.8 / 22.3 | 2.9 / 21.2 | 3.3 / 21.7 | **26.1** | 29.5 | 27.5 | 32.6 | 3,126 | 6,361 |

1. **Kaporin 8 is 1.1–1.9× slower per step than ρ 8**, although it needs slightly fewer iterations per world on 7
   of 9 scenes at W = 64. With 16 rows it does not clearly need fewer iterations than ρ.
2. **ρ 16 is faster than ρ 8 on 6 of 9 scenes at both batch sizes.** The others are close: 1–4% slower at one
   world, 5–7% slower on Jackal at 64 worlds, where it also causes about twice as many fallbacks.
3. **Kaporin had no failed factors**, except in one diverged world (next point).
4. **Newton can diverge on Helhest surface at W = 64 with any accurate solver.** One world became non-finite with
   Kaporin 16: |b| had grown to ~1e24 before the first bad solve. 256 repeats of the two risky starts gave
   non-finite worlds with Kaporin 8 (1), Kaporin 16 (0), ρ 8 (2), ρ 16 (1) and float64 Cholesky (4), none with
   Jacobi PCR. So this is not a linear-solver failure.

**Float32 takes away part of Kaporin's advantage.** Same rows, mean iterations of the engine (float32) / a float64
PCR (cap 26, 40 systems per scene):

| scene | ρ 8 | Kaporin 8 | ρ 16 | Kaporin 16 |
|---|---|---|---|---|
| jackal flat | 4.9 / 4.3 | 10.2 / 4.9 | 2.7 / 2.6 | 8.3 / 2.6 |
| jackal stairs | 10.2 / 5.5 | 10.0 / 3.2 | 8.3 / 2.5 | 10.9 / 1.6 |
| helhest stairs | 2.0 / 1.9 | 1.9 / 1.7 | 1.1 / 1.1 | 1.1 / 1.0 |
| taros6 stairs | 5.2 / 4.1 | 5.1 / 3.7 | 3.1 / 2.2 | 3.4 / 1.7 |

The float32 Jacobi diagonal is not the cause: an exact one still needs 9.6 iterations on Jackal flat (Kaporin 8).
Likely cause, not proven: cancellation in P A x on rows whose reduced diagonal is close to c ≈ 1e-6.

### Dataset for learning the row selection

`test_scripts/deflation/record_row_dataset.py`; output `data/baselines/row_selection/{robot}_{scene}.npz`
(71 MB, git-ignored, so only on this machine).
- **35,280 systems**: Jackal, Helhest, TAROS × flat, surface, stairs, back, tip, ridge, spike. Start pose, speed,
  turning, wheel friction (×0.6–1.4) and chassis mass (×0.8–1.6) differ per world; 60 steps of 0.02 s, every 6th
  step, Newton iterations 2, 6 and 15.
- Raw systems are stored, not picks, so the labels can be changed later. None diverged.
- `solver` tag = the solver that drove the rollout: 0 = Kaporin 8 (15,120), 1 = ρ 16 (5,040), 2 = Jacobi PCR, the
  default engine (15,120). `--solvers 2` re-records one source and keeps the others.

**Jacobi-driven systems are harder on normal driving.** Mean iterations with ρ 16 rows, 64 random systems per robot,
scene and source:

| scenes | from Kaporin 8 | from ρ 16 | from Jacobi PCR |
|---|---|---|---|
| flat | 3.36 | 3.44 | **4.88** |
| surface | 2.11 | 2.11 | **3.12** |
| stairs | 1.92 | 1.90 | **3.01** |
| all 7 scenes | 1.62 | 1.62 | **2.16** |

Probably because Jacobi's unfinished solves lead Newton through rougher states (not tested). A deployed network would
drive a DPCR solver, so report test results per `solver` tag.

### Go/no-go: can better rows beat ρ top-16?

`test_scripts/deflation/row_selection_oracle.py`, 672 DPCR-driven systems (32 per robot and scene), the engine's
float32 solver (cap 26). "Oracle" = the best rows found by a local search on the true iteration count of each system,
so it bounds what a network can reach. All rows are scored with 1% noise on b, so lucky sets do not count. "Hard" =
plain DPCR needs at least 8 iterations (314 systems).

| rows | all, mean / p90 | hard, mean / p90 | slowest of 64 worlds |
|---|---|---|---|
| none (plain DPCR) | 8.70 / 18 | 13.55 / 22 | 19.1 |
| ρ 8 | 2.98 / 6 | 4.48 / 12 | 9.4 |
| Kaporin 8 | 2.35 / 4 | 3.04 / 5 | 6.6 |
| **oracle 8** | **2.14 / 4** | **2.72 / 5** | 7.1 |
| **ρ 16** | **1.63 / 2** | **2.16 / 4** | 4.8 |
| Kaporin 16 | 1.52 / 2 | 1.72 / 3 | **3.4** |
| oracle 16 | 1.37 / 2 | 1.62 / 2 | 4.0 |

Iterations saved over ρ 16 (95% interval):

| rows | all systems | hard systems |
|---|---|---|
| oracle 8 | −0.50 [−0.64, −0.36] | −0.56 [−0.77, −0.35] |
| Kaporin 16 | +0.11 [−0.01, +0.26] | +0.44 [+0.21, +0.72] |
| oracle 16 | +0.27 [+0.13, +0.41] | +0.54 [+0.26, +0.82] |

- **8 rows are too few**, however well chosen. Without the noise the oracle only ties with ρ 16 (1.59 vs 1.52; it wins
  on TAROS, 1.69 vs 1.91).
- **16 rows leave at most about half an iteration** on hard systems, and Kaporin 16 already gets most of it.
- The room that is left is in the slowest world of a large batch.

Limits: the search is local, so slightly better sets may exist. "Slowest of 64" is resampled from 32 systems per scene,
not a rollout. The rules' rows, given explicitly, reproduce the engine's iterations in 96–99% of the solves (rare large
differences, up to 20). The harder Jacobi-driven systems were not tested.

**Next steps**
- Use ρ top-16, but watch the fallbacks on Jackal with many worlds.
- If row selection is pursued further: 16 Kaporin rows with a cheaper search (32-row shortlist, `gnn_research.md`,
  section 1) at 64 worlds.
- Diagnose Newton first: it runs to its cap with every solver, and it can diverge.

## First MLP for the row selection (2026-12-22)

**Correction (2026-12-30):** the test worlds of this section all turn; see "Balanced test worlds" at the end.

Can a very small MLP copy the greedy Kaporin ranking of the contact rows? On top of 9c90b4c (not committed at the time
of writing), RTX 3090 (cuda:0). Scripts: `test_scripts/deflation/kaporin_teacher.py`, `train_row_mlp.py`.

**Outcome**
- The MLP learns part of the ranking, but its rows are hardly better than ρ rows: no gain with 8 rows, 0.06 iterations
  with 16.
- DPCR needs far fewer iterations than Jacobi PCR, but nearly all of that comes from DPCR with ρ rows, not from the MLP.
- Inference is fast enough for the engine (about 40 µs at one world), but saves too few iterations to pay for itself.

### Training

**Teacher: greedy Kaporin search over all active contact rows**, offline in float64. Eliminate the joint/control rows,
score every remaining contact row by the drop in log K that eliminating it gives, take the best, eliminate it, score
again, until no row has a gain. Same rule as `deflation_row_score = "kaporin"`, without the limit of 8 or 16 rows.
- It ranks 4–28 rows per system (scene means); the rest have no gain left and stay unranked.
- Scoring only once and sorting is a bad teacher: with 8 rows it needs 3.2 iterations, against 2.7 for ρ and 2.3 for
  the greedy search (4,032 systems, mean over the 21 robot/scene pairs).
- Checks: the gains add up to the drop in log K within 2e-10. On 6 scenes 92–100% of the rows are at the same position
  as in the engine's float32 search.

**Network.** One score per contact row, in one pass; the rows with the highest scores are eliminated. Two hidden layers
of 32 (ReLU), 15 dimensionless inputs:
- the row itself: log ρ, log of its diagonal over the world mean, friction flag, second-tangent flag, rotational share
  of the diagonal, log of its share of ‖b‖;
- row count, count of stiff rows and largest ρ, each over the rows of the same kind on the same body, over the body, and
  over the world.

It sees neither couplings between rows nor A_F, which are the expensive part of the teacher.

**Loss and data.** Plackett–Luce ranking loss on the teacher's order, each pick weighted by its gain, near-copies of
earlier picks left out (`gnn_research.md`, section 2). AdamW, learning rate 3e-3 with cosine decay, batch 256,
30 epochs, 2 seeds. Dataset of the previous section: 26,291 training systems; every 4th world is held out (8,820 test
systems).

**Unseen robot.** A second MLP was trained on Helhest and Jackal only. On TAROS it orders 60% of the row pairs like the
teacher (66% if trained on TAROS too, ρ 57%) and needs 2.35 iterations with 16 rows (2.23; ρ 2.42).

### Iterations against the production solver

The held-out systems, the engine's float32 solvers (cap 26, tol = atol = 1e-3), MLP trained on all robots, seed 0:

| solver | mean iterations | hit the cap |
|---|---|---|
| Jacobi PCR (production) | 16.4 | 41% |
| DPCR, joint/control rows only | 8.8 | 6% |
| DPCR + ρ 16 | 1.79 | 1% |
| **DPCR + MLP 16** | **1.72** | 1% |
| DPCR + MLP 32 | 1.13 | 1% |
| **DPCR + ρ 32** | **1.04** | 1% |

Fewer iterations are not the same as less time: at 64 worlds a DPCR iteration costs roughly twice as much as a Jacobi
one.

### Inference time

µs per inference, all allocated contact rows (768 per world):

| | 1 world | 64 worlds |
|---|---|---|
| PyTorch (eager), network only | 136 | 287 |
| Warp in a CUDA graph, inputs + network | **40–46** | **61–70** |
| TensorRT 11.5, network only | 21 | 55 |
| TensorRT 11.5 in a CUDA graph, network only | **10** | **47** |
| for comparison: ρ score | 1.7 | 2.0 |

- Computing the inputs takes 7–12 µs of the Warp time. With TensorRT the total would be about 20 / 60 µs (estimate).
- The Warp version picks the same top 16 rows as PyTorch. TensorRT was captured in a standalone C++ program, not inside
  Warp's graph.
- These benchmark scripts are not in the repo.

### Limits

- Recorded systems, not rollouts. The rollout of Jacobi PCR, ρ 16 and ρ 32 in the same run is still to be done, and
  ρ 32 has not been run in the engine at all.
- **Contact rows without a body:** every system of the three surface scenes has 8 active contacts with no body and a zero
  Jacobian, about 20% of the contact rows there. They do not change the solution, but they distort the inputs summed
  over a body and the world. Filter them out before training again. Cause not known, possibly contacts between static
  shapes.

## First GNN for the row selection, against the MLP (2026-12-30)

**Correction (2026-12-30):** the test worlds of this section all turn; see "Balanced test worlds" at the end.

Does it help if the contact rows can exchange information before they are scored? On top of eca699b (not committed at
the time of writing), RTX 3090 (cuda:0). Script: `test_scripts/deflation/train_row_gnn.py`; it trains and evaluates all
networks below. Same teacher, loss, data, split and training as the MLP (previous section).

**Outcome**
- **No fewer iterations.** The GNN orders the rows much more like the teacher (79% of the row pairs, MLP 67%), but its
  top 8 rows are hardly better, and it needs as many iterations as the MLP with 8, 16 and 32 rows.
- It does not beat the control either (the same network without message passing).
- The ordering generalises: trained without TAROS, it orders 74% of the pairs on TAROS (MLP 60%). The iterations there
  are no better.

### Network

Rows send messages along row → body → body → row, the structure of A_F = J_F M̂ J_Fᵀ + C with
M̂ = M⁻¹ − M⁻¹J_Sᵀ A_SS⁻¹ J_S M⁻¹. With u_r = J_rᵀ / √(A_F)_rr, a row receives exactly Σ_{i≠r} s_ri² φ(h_i), without
forming A_F.
- **The body-body step is needed.** Rows without a shared body carry 44–82% of the squared coupling on flat, surface and
  stairs, 13–26% on ridge (48 systems per robot and scene).
- 17 inputs: the 15 of the MLP, plus log ρ and the log diagonal ratio from A_F. 32 numbers per row, 3 rounds, one score
  per row in one pass, 18,465 weights (MLP 1,601).
- **Control:** the GNN with 0 rounds and 91 numbers per row, 18,474 weights, same 17 inputs.
- Checks: the messages match the pairwise couplings within 6e-6; the scores do not depend on row order, padding or the
  sign of a friction row. On 105 systems the GNN can be overfitted to 97% of the row pairs, near-copies left out.

### Results

8,820 held-out systems, networks trained on all robots, mean of 2 seeds, the engine's float32 solver (cap 26):

| | row pairs in order | top 8 found | it. 8 rows | 16 rows | 32 rows |
|---|---|---|---|---|---|
| ρ | 55% | 87.1% | 3.05 | 1.79 | **1.05** |
| MLP | 67% | 86.4% | 3.10 | 1.73 | 1.11 |
| control | 70% | 86.5% | 3.12 | 1.71 | 1.08 |
| **GNN** | **79%** | 87.0% | 3.09 | 1.73 | 1.11 |
| teacher | 100% | 100% | **2.28** | **1.54** | 1.39 |

The teacher stops ranking when no gain is left, so it does not use all 32 rows.

Iterations saved by the GNN (95% interval, resampling the 294 test worlds):

| rows | over MLP | over control | over ρ |
|---|---|---|---|
| 8 | +0.02 [−0.03, +0.06] | +0.04 [−0.01, +0.08] | −0.03 [−0.10, +0.03] |
| 16 | +0.01 [−0.02, +0.04] | −0.01 [−0.03, +0.01] | +0.06 [+0.01, +0.13] |
| 32 | +0.00 [−0.02, +0.02] | −0.03 [−0.05, −0.00] | −0.06 [−0.09, −0.03] |

The intervals cover the choice of test worlds, not the training seed. The script prints about 50 more comparisons per
robot and driving solver; single ones that exclude zero there are expected by chance.

### Why a better order does not help

- **It hardly changes which rows are picked:** the top 8 contain 86–87% of the teacher's first 8 with every method. The
  better order is mostly within the picked rows or far down the list, where it does not matter.
- **Near-copies are part of it.** About 1.2 of the 8 picks of every network are near-copies (s² > 0.9) of a better
  pick, 0.5 for the teacher. A one-pass network gives almost identical rows almost identical scores.

Test with the saved networks: skip a row that is a near-copy of one already picked. Mean iterations, plain / skipped:

| | 8 rows | 16 rows |
|---|---|---|
| ρ | 3.05 / 2.79 | 1.79 / 2.12 |
| MLP | 3.11 / 2.84 | 1.74 / 2.07 |
| control | 3.12 / 2.84 | 1.71 / 2.06 |
| GNN | 3.09 / **2.76** | 1.72 / 2.09 |
| teacher | 2.28 / 2.49 | 1.55 / 2.04 |

- With 8 rows, skipping helps every method except the teacher. The GNN is then ahead of the MLP (+0.09 [+0.04, +0.13])
  and the control (+0.08 [+0.04, +0.12]), but not clearly of ρ (+0.03 [−0.04, +0.10]).
- With 16 rows, skipping hurts everyone: a near-copy can still be a good pick later. A fixed rule is not enough; the
  scores have to be updated after some picks, as the teacher does.
- Still 0.5 iterations behind the teacher with 8 rows, so near-copies are not the whole explanation.

This test is not in the repo.

### Limits

- Recorded systems, not rollouts, 2 seeds, no tuning of the network. Inference time was not measured.
- The contacts without a body (previous section) are still in the data. They send no messages, but count in the inputs
  summed over a body and the world.

**Next step:** two passes (pick, eliminate, compute the inputs again, pick the rest), for MLP and GNN alike. In the pilot
(`gnn_research.md`, section 3.3) the second pass helped more than message passing.

## GNN trained on row pairs, with one sorted input (2026-12-30)

**Correction (2026-12-30):** the test worlds of this section all turn; see "Balanced test worlds" at the end.

Can the GNN of the previous section get closer to the teacher's order without using the teacher's gain as an input? On
top of df843ef (not committed at the time of writing), RTX 3090 (cuda:0). Script:
`test_scripts/deflation/train_row_gnn.py`, network "pair GNN". Same teacher, data and split.

**Outcome**
- **84% of the row pairs in the teacher's order** (GNN 79%, MLP 67%).
- **Fewer iterations, unlike the first GNN:** 2.92 with 8 rows (GNN 3.09, ρ 3.04) and 1.67 with 16 (1.73, 1.78).
  With 32 rows ρ stays the best.
- On a robot it was not trained on, the order is not better than that of the first GNN.

### The two changes

1. **Loss on row pairs** (`pair_loss`). For two rows, the one the teacher picks earlier should get the higher score. All
   pairs of useful picks (gain > 0.01) count equally, near-copies included. The old loss weighted the picks by their gain
   and left out near-copies of rows already picked. The new loss is close to what "row pairs in order" measures, so part
   of the better percentage comes from training on the measure itself.
2. **One more input per row: its place in a sorted list.** Add up the squared couplings of a row to all other rows, sort
   the rows by this sum, and give each row its place, as ln(1 + place). The GNN already computes the sum for its
   messages, so A_F is still not formed. A sort separates rows whose sums are almost equal; a smooth network hardly can.

The network is otherwise the same (18,497 weights, GNN 18,465).

### Results

8,820 held-out systems, trained on all robots, mean of 2 seeds, the engine's float32 solver (cap 26):

| | row pairs in order | top 8 found | it. 8 rows | 16 rows | 32 rows |
|---|---|---|---|---|---|
| ρ | 55% | 87.1% | 3.04 | 1.78 | **1.04** |
| MLP | 67% | 86.4% | 3.11 | 1.73 | 1.11 |
| GNN | 79% | 87.0% | 3.09 | 1.73 | 1.10 |
| **pair GNN** | **84%** | **88.5%** | **2.92** | **1.67** | 1.17 |
| teacher | 100% | 100% | 2.28 | 1.54 | 1.39 |

Iterations saved by the pair GNN (95% interval, resampling the 294 test worlds; seeds not covered):

| rows | over GNN | over MLP | over ρ |
|---|---|---|---|
| 8 | +0.17 [+0.12, +0.22] | +0.19 [+0.13, +0.24] | +0.12 [+0.06, +0.18] |
| 16 | +0.05 [+0.03, +0.08] | +0.06 [+0.03, +0.10] | +0.11 [+0.05, +0.18] |
| 32 | −0.06 [−0.09, −0.03] | −0.05 [−0.08, −0.02] | −0.12 [−0.15, −0.09] |

**TAROS, trained without it:** 72% of the pairs in order (GNN 73%, MLP 60%), 3.38 iterations with 8 rows (GNN 3.64,
ρ 3.61).

**Which change does what** (experiment, not in the repo): the loss alone gives 82% and 2.98 iterations with 8 rows, both
changes 84% and 2.95 in the same run. Most of the saved iterations come from the loss.

### How close can the order get?

If the teacher's gains are disturbed by 0.1% noise at every pick, its order agrees with its own undisturbed order on 94%
of the pairs; with 1% noise, on 86%. Many rows are almost tied, so 100% is not a realistic target.

### Tried, but not used: inputs that contain the teacher's gain (not in the repo)

| extra inputs | pairs in order | it. 8 rows |
|---|---|---|
| place by the teacher's first-step gain | 87% | 2.81 |
| the same, plus the places after removing the first 1, 2, 4 and 8 rows of that list | 92% | 2.68 |

These run part of the teacher's search: the first two lists already contain its first two picks. The second variant needs
5 gain evaluations, the teacher 8 for 8 rows, with better picks (2.28). They show what is possible, not what the network
learned.

No clear help (validation worlds, one seed): row index, random numbers, the other rows of the same contact.

### Limits

- Recorded systems, not rollouts; 2 seeds. Inference time was not measured.
- The variants were chosen on validation worlds, but the errors of the first GNN were analysed on the test worlds before.
- The contacts without a body are still in the data.

**Next step:** better inputs that do not use the teacher's gain, above all for robots not seen in training.

## Balanced test worlds, and further GNN improvements (2026-12-30)

Experiments on top of 8ca1131, RTX 3090 (cuda:0). Scripts not in the repo. Full report, with everything that did not help:
`gnn_research.md`, section 4.

**The test set of the MLP and the GNNs contains only turning robots.** Every 4th world is held out (3, 7, 11, …), and in the
dataset all worlds with an odd number turn, all others drive straight. The iterations saved over ρ in the three sections above
therefore hold for turning only. On validation worlds of both kinds (iterations, one training run each):

| | pairs in order | 8 rows: straight | turning | both | 16 rows, both |
|---|---|---|---|---|---|
| ρ | 56% | 2.86 | 3.14 | 3.00 | 1.80 |
| pair GNN | 83% | 3.00 | 3.01 | 3.01 | 1.84 |
| best new version | **87%** | 2.91 | **2.76** | **2.84** | **1.74** |
| teacher | 100% | 2.69 | 2.36 | 2.53 | 1.65 |

- **The pair GNN is not better than ρ overall**, only when turning. Even the best new version does not beat ρ when driving
  straight, where the teacher itself saves little.
- **What improved the order** (83% → 87%, without the teacher's gain as an input): 64 numbers per row instead of 32, more
  rounds, sorting the rows by values the network learns, a learned weight for the couplings, and extra training systems made
  from recorded ones.
- **What did not:** four other losses, the teacher's gains as extra targets, a loss after every round, width 128.
- With 32 rows ρ needs 1.04 iterations, fewer than any of these networks.
- Not tested: the improvements combined, the final test worlds, an unseen robot, inference time.

**Next step:** change the split of both training scripts to straight and turning worlds, retrain, and run ρ 32 in the engine
before building more networks.
