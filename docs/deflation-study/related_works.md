# Related works

Papers close to DPCR with learned row selection: what they do, how they relate to us, and whether our method could be used
there. Started 2026-12-30. Notation as in `gnn_research.md`; the simulators we could target are in `transfer_candidates.md`.

| | Lodos-v2 | Minimal-coordinate preconditioning |
|---|---|---|
| Contact model | hard contact with exact Coulomb friction, or MuJoCo's soft contact | barrier (IPC), no penetration |
| Linear system | same form as our A, or its body-side version | body side (affine bodies) |
| Linear solver | dense Cholesky | CG, about 2 iterations |
| Learned part | none | none |
| **Could DPCR be used there?** | **yes, same matrix; a gain is likely only in large scenes** | no, nothing left to speed up |

---

## Lodos-v2

O. Beker, A. R. Geist, G. Martius, "Lodos-v2: An Efficient Primal Formulation of the Exact Frictional Contact Problem",
[arXiv:2611.08868](https://arxiv.org/abs/2611.08868), Nov 2026, an extended abstract with preliminary results. Code:
[martius-lab/lodos](https://github.com/martius-lab/lodos) (MIT, Warp). Read: the paper, plus parts of the code and docs
(commit e02ab69).

**What it does**
- A GPU simulator for many worlds with detailed meshes, built on MuJoCo Warp's Newton solver.
- Two modes: *MuJoCo mode* (MuJoCo's soft contact) and *exact mode* (the contact problem Kamino solves). The exact mode wraps the
  Newton solver in a few proximal rounds.
- **Contact groups:** many contacts of one body pair can share one unknown, so there are fewer rows.
- **Row space** (optional, off by default): solves the Newton system over the constraint rows instead of the DoFs.
- Reported speed-up: 1.5–37× over MuJoCo Warp, 1.2–206× over Kamino. In the scenes the authors analysed, much of the gain over
  MuJoCo Warp comes from collision detection and from handing fewer contacts to the solver, not from a better linear solver.

**How it relates to us**
- **The row-space matrix is our A.** It is I + W G Wᵀ with G = J M⁻¹ Jᵀ and WᵀW = R⁻¹ on the active rows (plus the curvature of
  the friction cone). If R is diagonal, this is our J M⁻¹ Jᵀ + C with C = R, scaled by R^(-1/2) on both sides.
- They factor it with a dense Cholesky in every Newton iteration. No Krylov method, deflation or learning is used there.
- Joints are in reduced coordinates, so there are no joint rows to eliminate. Only the contact-row part of DPCR would apply.

**Can DPCR be transferred?** Yes, and it is the closest match in structure we have found.
- **Where:** `RowSpaceNewton` in `lodos/cd/rowspace.py`. The solver calls it through a hook (`ctx.newton_solve`), so a DPCR class
  can take its place without changes to the rest of the solver.
- **Cheap setup:** G is already formed once per step and does not change between Newton iterations; only W does. Row scores
  could therefore be computed once per step. Whether the picks stay good is open: in ostrich they went stale within a step.
- **Second way in:** Lodos also contains MuJoCo Warp's CG solver, so candidate 1 of `transfer_candidates.md` should carry over.

**Is it worth it?** Only in large scenes.
- *For:* with 120–140 DoFs, forming and factoring the Hessian was most of the solve (78% on a pile of 20 armadillos), before
  they optimised how it is formed. Row space helps only if there are clearly fewer rows than DoFs: 31 rows for 120 DoFs made the
  step 2.3× faster than the same groups without it, 94 rows made it slower. An iterative solver could move that limit.
- *For:* their smallest gain over MuJoCo Warp is on the largest scene, 20 Shadow hands (1.3× on convex shapes).
- *Against:* small scenes run the whole solve inside GPU shared memory. DPCR will not beat that.
- *Against:* the matrix is already fairly well conditioned. All its eigenvalues are ≥ 1, and the benchmark setting R = 0.05 · (approximate
  diagonal of G) matches a MuJoCo impedance of about 0.95. There our offline test gave 19.4 CG iterations without extra rows and
  13.0 with 16 greedy ones. The default R is 20× larger, which leaves even less to gain.
- *Against:* contact groups merge similar contacts, probably the same near-copies our selection has to avoid.
- *For the network:* no new argument. Random rows were almost as good as greedy ones on such matrices.

**Verdict:** third candidate in `transfer_candidates.md`: same matrix, a ready hook, public benchmarks, and a hard-contact mode. It stays
behind MuJoCo Warp, which has far more users. First test: `row_space` with Cholesky, plain CG and DPCR on
`shadow_walled_20_polytope`, one contact per group.

**Also useful as a baseline:** its exact mode solves hard contact with Coulomb friction, like ostrich, so a speed comparison with
ostrich should include it.

---

## Minimal-coordinate preconditioning

"Fast and Intersection-free Simulation by Minimal-Coordinate Preconditioning for Articulated Manipulation",
[arXiv:2612.12431](https://arxiv.org/html/2612.12431), Dec 2026. Read: method, results and conclusion.

**What it does**
- Simulates articulated robots with **affine bodies** (12 DoFs each: rigid motion plus stretch) and barrier contact, so nothing
  penetrates. A large stiffness β keeps the bodies nearly rigid, which makes the Newton system badly conditioned.
- **Preconditioner:** split the unknowns into stretch and rigid motion. The stretch block is replaced by 2β·I, which costs nothing
  to invert. The rigid block, in joint coordinates, is factored exactly. Its size is only 6 + number of joints.
- They prove that the eigenvalues gather around 1 as β grows, so stiffer bodies need fewer iterations.
- **CG iterations:** 12.8 → 1.3 as β grows. At the largest β, Genesis's block-Jacobi needs 15.9 and plain Jacobi 301.5.
- **Friction:** a quadratic approximation, built once per step, cuts the Newton iterations with sticking contact from 16–60 to 3–4.
- **Speed:** 1.46M steps/s on a box with four hinges. MuJoCo Warp reaches 27.35M there, but penetrates by 12.5 mm.

**How it relates to us**
- **Same principle as DPCR:** solve a small, difficult block exactly and leave the rest to a Krylov method with a cheap diagonal.
- **Different choice of block:** theirs follows from the structure of the robot. Ours is part structure (joint and control rows) and
  part selection (contact rows).
- It supports what we found: a good structural split can remove the need for a clever selection.

**Can DPCR be transferred?** No. With 1–2 CG iterations left, extra rows or a network have nothing to save. There are also no hard
contact rows to select, because contact is a barrier force inside the Hessian.

**What we could take from it**
- **Cite it** as the closest non-learned "small exact block + CG" method for articulated robots with contact.
- **The friction idea targets our real bottleneck,** the Newton loop, which stays near its cap of 16 iterations with every linear
  solver. But its error grows with the step size: their sliding distance is off by 148 mm at 20 ms, our usual step, and by 4.8 mm at
  0.6 ms. It would need changes to fit ostrich's large steps.

---

## Limits

- Speed-ups and timings are the authors' own; nothing was run here.
- "20 Shadow hands is a good test" is a guess from its size and small speed-up. We have no profile of that scene.
- Our iteration counts come from recorded ostrich systems with rebuilt matrices (`transfer_candidates.md`), not from Lodos.
