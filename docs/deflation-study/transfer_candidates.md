# Transfer candidates: DPCR with a neural network in other simulators

Which three existing simulators are the best places to try DPCR with learned row selection, how it would be built there,
and why it could be worth it. Written 2026-12-30 from a web search, the upstream source code and an offline test. Nothing
has been implemented or timed in these simulators.

**Short answer**

| | Simulator | Solver today | What we would add | Main reason |
|---|---|---|---|---|
| 1 | **MuJoCo Warp** | nonlinear CG, preconditioned by M | k eliminated rows inside the preconditioner | widely used, and slow on large connected robots |
| 2 | **Kamino** (Newton), PADMM | Cholesky, or conjugate residual (CR) with Jacobi | DPCR as a new linear solver | closest to ostrich; one setup serves many solves |
| 3 | **Lodos-v2** | Newton with dense Cholesky | DPCR in its optional row-space solver | same matrix as our A, but likely a gain only in large scenes |

- **DPCR fits only where a linear system is solved inside the step.** This rules out projected solvers (Bullet's default
  solver, Kamino SCC, Newton's STEEL): a contact force that must stay in the friction cone cannot simply be eliminated.
- **The network is the unproven part.** Eliminating rows helps in the offline test; choosing them cleverly helps little so
  far. Build each candidate with a greedy or random choice first, and add the network only if greedy clearly beats random.

**Notation:** as in `gnn_research.md`. S = eliminated rows, F = the remaining rows, k = number of extra contact rows.

---

## 1. MuJoCo Warp (CG solver)

**How**
- MuJoCo solves for accelerations, not constraint forces. Its Hessian is H = M + Jᵀ R⁻¹ J over the active rows, with R the
  constraint regularization (our C).
- Eliminating rows S in our A is the same as preconditioning H with **M̂ = M + J_Sᵀ R_S⁻¹ J_S**. Checked on 243 recorded
  systems: the eigenvalues agree within 3e-10.
- M̂ needs only a small k × k Cholesky (Woodbury): M̂⁻¹g = M⁻¹g − M⁻¹J_Sᵀ (R_S + J_S M⁻¹ J_Sᵀ)⁻¹ J_S M⁻¹g. The middle matrix is
  our A_SS.
- **Where:** `_update_mgrad_cg` in `mujoco_warp/_src/solver.py`, which computes M⁻¹·grad with `smooth.solve_m`. Add the
  correction after that call. Joints need no rows here, so S holds contact rows only.
- **Network:** one score per active contact row, as in `train_row_gnn.py`. Run it once per step and keep S fixed during the
  CG loop. ρ must be replaced as an input: R = (1 − d)/d · Â, with impedance d and Â ≈ diag(J M⁻¹ Jᵀ), makes ρ almost equal
  for all rows.
- Start with pyramidal friction cones, where R is diagonal. Elliptic cones couple the rows of a contact.

**Why it is worth it**
- The [MJWarp docs](https://mujoco.readthedocs.io/en/latest/mjwarp/) call connected mechanisms beyond ~60 DoFs an active
  performance priority. Separate robots are already split up by its island solver.
- CG is the faster solver in large worlds: 2.0 ms against 21.5 ms for Newton with 64 G1 robots in one world
  ([unofficial benchmark](https://github.com/spinworks-tech/mujoco-scaling)). Our change speeds up exactly this solver.
- Fewer CG iterations offline (stairs, ridge and spike; relative tolerance 1e-6):

  | impedance d | M only (today) | + 16 greedy Kaporin rows |
  |---|---|---|
  | 0.95 (upper default) | 19.4 | 13.0 |
  | 0.99 | 26.6 | 15.0 |
  | 0.999 | 48.2 | 19.9 |

- [Genesis](https://genesis-world.readthedocs.io/en/latest/user_guide/theory/rigid_collision/rigid_constraint_model.html)
  also has a CG solver preconditioned by the mass matrix, so the method could carry over.

**Risks**
- The real CG is nonlinear and its active rows change between iterations; the test used fixed linear systems.
- On small robots Newton with Cholesky is probably still faster.

---

## 2. Kamino (PADMM solver, in Newton)

**How**
- Maximal coordinates and a constraint-space matrix, as in ostrich. Every PADMM iteration solves with
  P J M⁻¹ Jᵀ P + (η + ρ_ADMM) I, where P is a diagonal scaling and ρ_ADMM the penalty (not our stiffness ratio ρ).
- **Where:** a new `IterativeSolver` subclass in `kamino/_src/linalg/linear.py`, registered in `LinearSolverNameToType` next to
  `"CR"`. It factors joint + chosen contact rows once per step and runs CR on the rest, like `src/ostrich/optim/deflation.py`.
- **Also allow `unpenalized_bilateral_rows` for this solver.** Kamino removes the penalty from the joint rows to converge
  faster, but turns this off for iterative solvers. With the joint rows eliminated it should become usable.
- **Network, two options:**
  - *Row scores*, as in ostrich, computed once per step.
  - *Penalties*: predict one ρ_ADMM per row or world, to reduce the number of PADMM iterations. The solver already has a
    per-row factor (`rho_scale`). This is a new idea, not DPCR, and untested.

**Why it is worth it**
- **The setup is shared.** With the default fixed penalty the matrix stays the same for up to 200 PADMM iterations per step.
  In ostrich a selection pays for one solve only, which is why Kaporin and the MLP did not pay off.
- CR iterations offline (stairs, ridge and spike; relative tolerance 1e-3):

  | joint rows | Jacobi (today) | joints eliminated | + 16 greedy Kaporin rows |
  |---|---|---|---|
  | penalized (default for CR) | 7.8 | 7.2 | 4.8 |
  | **unpenalized** | 18.0 | 6.7 | **2.9** |

- Least work for us: Warp code, and ostrich already builds on Newton.

**Risks**
- With the default penalty the matrix is already well conditioned (κ ≈ 7), so the gain per solve is small.
- Shared setup helps plain Cholesky, the default, just as much. DPCR can only win where Cholesky is too large.
- PADMM is losing users: Isaac Lab [moved its Kamino presets to SCC](https://github.com/isaac-sim/IsaacLab/pull/9581), which is
  much faster. PADMM is still the default in Newton and documented as the more robust choice.
- Robots with closed loops have redundant joint rows, which make the joint block singular. They must be dropped first.

---

## 3. Lodos-v2 (row-space solver)

A GPU simulator for many worlds with detailed meshes, built on MuJoCo Warp's Newton solver
([paper](https://arxiv.org/abs/2611.08868), [code](https://github.com/martius-lab/lodos), MIT license, Warp). More detail:
`related_works.md`.

**How**
- With the option `row_space`, each Newton iteration solves with I + W G Wᵀ, where G = J M⁻¹ Jᵀ and WᵀW = R⁻¹ on the active rows
  (plus the curvature of the friction cone). If R is diagonal, this is our A with C = R, scaled by R^(-1/2) on both sides.
- **Where:** replace `RowSpaceNewton` in `lodos/cd/rowspace.py`, which uses a dense Cholesky. The solver calls it through a hook
  (`ctx.newton_solve`), so nothing else has to change. DPCR eliminates k contact rows and iterates on the rest; joints need no
  rows here.
- **Network:** one score per row, computed once per step, because G is formed once per step and only W changes between Newton
  iterations. ρ is again almost equal for all rows and must be replaced as an input.

**Why it is worth it**
- The matrix is already there in our form, so this is the most direct port of DPCR.
- Forming and factoring the Hessian was 78% of the solve on a pile of 20 armadillos (120 DoFs), before the authors optimised how it
  is formed. `row_space` helps only with clearly fewer rows than DoFs: 31 rows made the step 2.3× faster than the same contact
  groups without it, 94 rows made it slower. An iterative solver could move that limit.
- It has a hard-contact mode with Coulomb friction, like ostrich, and public benchmarks against MuJoCo Warp and Kamino.

**Risks**
- The matrix is already fairly well conditioned. The benchmark setting of the hard-contact mode corresponds to d ≈ 0.95 in the table
  of candidate 1 (19.4 → 13.0 iterations); the default setting leaves less to gain.
- Small scenes can run the whole solve in GPU shared memory, which DPCR will not beat.
- Its contact groups merge similar contacts, probably the same near-copies our selection has to avoid.
- New project with few users, and the paper calls its results preliminary.

**First test:** `row_space` with Cholesky, plain CG and DPCR on `shadow_walled_20_polytope` (20 Shadow hands), one contact per
group. Lodos has its smallest gain over MuJoCo Warp there (1.3×).

---

## What the network can add

MuJoCo-style matrices, d = 0.99, 16 rows, mean CG iterations (relative tolerance 1e-6, all 7 scenes):

| robot | no rows | random rows | scored once, no updates | greedy Kaporin (teacher) |
|---|---|---|---|---|
| Helhest | 15.7 | 10.9 | 12.2 | **10.1** |
| Jackal | 16.8 | 11.2 | 13.2 | **10.3** |
| TAROS | 42.2 | 22.5 | 29.6 | **20.5** |

- **Most of the gain comes from eliminating any 16 rows.** The teacher is only 7–9% better than random, and it limits what a
  network trained on it can be expected to reach.
- **Scoring all rows once is worse than random**, because it picks near-copies. Our MLP and GNN also score only once, so the
  two-pass version (`research_findings.md`, last section) is needed first.
- Larger robots may leave more room. This was not tested.
- The search found no learned preconditioner or deflation inside a rigid-body contact solver. It would probably be new, but this
  is not proof.

## Suggested first step

**MuJoCo Warp with a Jackal train of at least 9 modules** (about 66 DoFs in one connected mechanism).
1. Compare Newton, CG, CG + 16 random rows and CG + 16 greedy rows, by time at equal accuracy.
2. Stop if CG + rows does not beat both Newton and plain CG.
3. Train the network only if greedy clearly beats random.

This needs a current MuJoCo Warp in a separate environment; ours is 3.8.0.1.

## Limits of the evidence

- The candidate tables use 331 recorded ostrich systems (144 of them stairs, ridge and spike), the network table 243. All come
  from three wheeled robots, with matrices rebuilt offline in float64.
- Iteration counts only. Each iteration with eliminated rows costs more, and the setup is not included.
- The matrices are approximations: ostrich's J, M and right-hand side, and the exact diagonal instead of MuJoCo's Â.
- No systems were recorded from any of the three simulators.
- The scripts are not in the repo.
- Code read: MuJoCo Warp f2d09ae, Newton 5987163, Lodos e02ab69 (parts).
