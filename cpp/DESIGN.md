# ostrich_cpu: a C++ CPU engine alongside the Warp engine

Status (2026-12-08): M0, M1 and M3 done on branch `feat/cpp-engine`, meshes from M5. The forward
step (free and revolute joints, velocity/position control with the effort cap, contacts, isotropic
and anisotropic friction) and collision (infinite plane vs sphere, box and cylinder; box and
cylinder vs each other; triangle meshes vs box and cylinder) pass the parity suite against the
Warp engine. Helhest drives over stairs, a ramp and
boulders on the C++ engine alone (`examples/helhest/drive_cpu.py`) at about 0.25 ms per step
(§11). The adjoint (M4) is not started.

## 1. Why

The Warp engine is built for many worlds on a GPU. For one robot it is
latency-bound, not compute-bound. Helhest on flat ground, 1 world, dt = 10 ms,
default config, RTX A500 laptop (measured 2026-12-07):

| backend | per step |
|---|---|
| Warp GPU, CUDA graph | 4.5 ms |
| Warp GPU, no graph | 47 ms |
| Warp CPU | 46 ms |

One step is about 1300 kernel launches and copies, mostly the iterative linear
solver: about 120 conjugate-residual iterations per step summed over the Newton
iterations. With a graph, each node costs about 3.5 µs of launch and dependency
latency, while the actual arithmetic is negligible. Warp's CPU backend runs the
same 1300 launches serially, through Python.

A CPU engine written for small systems avoids that structure entirely.

Goals:
1. **Latency:** less than 0.5 ms per Helhest step on the laptop, single thread,
   for MPC on the Jetson. Estimated from about 90 constraint rows and a dense
   factorization per Newton iteration; to be confirmed in M2.
2. **Embeddable:** a plain C++17 library with no Python, Warp or CUDA, usable
   from ROS 2 nodes and helhest_stack.
3. **Direct solve:** factorize the Newton system instead of solving it
   iteratively. This avoids the conditioning problem of the iterative solver
   (κ(A) ~ 1e11, Jacobi was the best preconditioner found), and the adjoint can
   reuse the factorization.
4. **Double precision and determinism** throughout.

Non-goals:
- **Many-world throughput.** MPPI sampling, dataset generation and training stay
  on the Warp GPU engine.
- **Feature parity with everything.** Only what the target scenes need, added
  milestone by milestone.

## 2. Relationship to the Warp engine

- **The Warp engine is the reference.** The C++ engine implements the same
  equations: same unknowns, residuals, compliances and Newton loop. The exact
  current formulation, extracted from the code with file:line references, is in
  [`docs/forward_step_spec.md`](docs/forward_step_spec.md). `docs/theory` is out
  of date in several places; see §8 of the spec.
- **The contract is the parity tests (§7), not the code structure.** A physics
  change in one engine needs the matching change in the other in the same PR, or
  the parity tests fail.
- **Newton remains the authoring tool.** Scenes are built in Python with
  Newton/Ostrich as today and exported to a model file that the C++ engine loads
  (§5).
- **Separation:** `cpp/` is a self-contained CMake project. Nothing in it
  includes or imports the Python side. The exporter, the bindings' Python glue
  and the parity tests live on the Python side. If helhest_stack needs the
  library without this repo, `git subtree split --prefix=cpp` gives a separate
  repository with its full history.

## 3. Layout

```
cpp/
  CMakeLists.txt            # library, tests, bench; bindings optional (-DOSTRICH_CPU_PYTHON=ON)
  DESIGN.md
  docs/forward_step_spec.md
  include/ostrich_cpu/
    types.hpp               # Vec3, Quat, Transform, Spatial (Eigen, double)
    model.hpp               # Model, Body, Joint, Shape, State, Control, Contact; load_model()
    engine.hpp              # EngineConfig, Engine::step, StepInfo, RowLayout
    collision.hpp           # collide(model, body_q) -> contacts
  src/
    model_io.cpp            # load the exported model file
    constraints.hpp/.cpp    # per-row physics: dynamics helpers, joints, control, contact, friction
    engine.cpp              # assembly, Newton loop, best-iterate selection
    linear_solver.hpp/.cpp  # PCR (parity mode) and dense LDLT (direct mode)
    collision.cpp           # pair loop, plane vs sphere/box/cylinder (port of Newton), contact writer, FPS
    convex.hpp/.cpp         # Newton's general convex path: MPR, GJK, multi-contact manifold
    mesh.hpp/.cpp           # triangle mesh vs convex: AABB tree, per-triangle convex path, Newton's reduction
  python/bindings.cpp       # nanobind module `_ostrich_cpu`
  tests/                    # C++ unit tests: finite-difference checks of every row's Jacobian
  bench/bench_step.cpp      # per-step timing of contact-free exported models

src/ostrich/export/cpu_model.py   # Newton Model -> model file
tests/cpu_parity/                 # pytest parity tests; skipped if _ostrich_cpu is not built
```

Build:

```
cmake -S cpp -B cpp/build -G Ninja && cmake --build cpp/build && cpp/build/ostrich_cpu_tests
cmake -S cpp -B cpp/build-py -G Ninja -DOSTRICH_CPU_PYTHON=ON -DOSTRICH_CPU_TESTS=OFF \
      -DPython_EXECUTABLE=$(which python) && cmake --build cpp/build-py
pytest tests/cpu_parity
```

Dependencies, all via CMake `find_package` with a `FetchContent` fallback:
Eigen 3.4 (header-only), nlohmann/json (model file), doctest (unit tests),
nanobind (only for the Python module).

## 4. Data structures

- **Conventions copied from Newton/Warp:**
  - The pose is `[p; q]`, with p the body origin (not the COM) and the
    quaternion stored as (x, y, z, w).
  - Velocity is `[v; ω]`, with v the world-frame COM velocity and ω in the world
    frame.
  - The external wrench uses the same layout.

  Keeping the conventions identical makes state arrays interchangeable with the
  Warp engine without conversion.
- **Model:** plain structs in arrays (`std::vector<Body>`, `std::vector<Joint>`,
  `std::vector<Shape>`). Each body holds its mass, body-frame inertia and COM
  offset. Each joint holds its type, parent/child, parent/child transforms, axis,
  DOF mode, ke/kd, effort limit and compliance. Each shape holds its type, body,
  transform, size, μ, μ_perp, friction axis, margin/thickness and collision
  group.
- **One world per `Engine`.** Batches are several engines, run in parallel
  threads (M5). The Warp engine's global convergence test across worlds is not
  reproduced; parity tests use one world.
- **Constraint rows** use the Warp ordering: joint, control, contact normal,
  then friction interleaved per contact. They are sized to the active contacts,
  not to 128 slots; the parity glue maps between the two layouts.
- **The Jacobian is stored dense** (rows × 6·N_b). Helhest has 4 bodies and at
  most about 90 rows, so dense is the fastest representation. Sparse storage is
  an option only if a scene in scope ever exceeds about 30 bodies.
- **Scratch memory:** all buffers are allocated once in `Engine` and resized
  only when the contact count grows. No allocation per step.

## 5. Model file

A JSON file written by `src/ostrich/export/cpu_model.py` from a finalized
Newton `Model`. It holds the static model only: bodies, joints, shapes with
their materials and custom attributes (`mu_perp`, `friction_axis_local`),
gravity and the format version. Triangle meshes are stored once each (vertices
and indices) with, per mesh shape, the local AABB and voxel grid Newton's
contact reduction uses; the AABB tree is built when the model is loaded.
Heightfield data will need a format when they are added (M5). JSON is chosen because the model is
small, easy to diff and easy to inspect; it is loaded once.

States, controls and contact sets travel through the bindings as NumPy arrays
in the Warp layouts, so parity tests can feed the same arrays to both engines.

## 6. Solver

Each Newton iteration runs exactly as in spec §5.2: assemble R, Ĵ and the
diagonal C; solve the Schur system for Δλ; back-substitute Δu; take the full
step; recompute q from q⁻; store the iterate. Then best-iterate selection. There
are two linear-solver modes:

- **`parity`:** Jacobi-preconditioned conjugate residual with the Warp
  tolerances and iteration cap, in double precision. It exists to prove that the
  residuals, Jacobians and Newton loop are ported correctly, because only the
  arithmetic precision differs from Warp.
- **`direct` (the default once validated):** form A = Ĵ M⁻¹ Ĵᵀ + C + εI densely
  (M⁻¹ is block-diagonal, 6×6 per body) and factorize it with Eigen `LDLT`.
  Newton then takes exact steps, so the iterates differ from Warp's inexact ones.
  Parity in this mode is checked at the converged solution (§7), not iterate by
  iterate.

Porting hazards from spec §9 and how the port handles them:

| hazard | port |
|---|---|
| gyroscopic term has the wrong sign in the Warp engine | **decision needed (§10)** |
| gravity from world 0 only | irrelevant: one world per engine |
| warm starter output is overwritten (no effect) | not ported |
| contact count > 128 with FPS reads out of bounds | clamp, document |
| control row keeps Ĵ = J when the effort clamp saturates | reproduce |
| linear-system kernels zero λ for empty and gated rows | reproduce |
| λ_n is never projected | reproduce |

## 7. Parity tests

`tests/cpu_parity/` runs both engines step by step. Every step starts both from the Warp
engine's state, and the C++ engine gets the contacts the Warp engine used (after its contact
reduction), so each comparison isolates one step of the solver. Configurations are pinned
explicitly, because `examples/conf/engine/ostrich.yaml` differs from the dataclass defaults (spec
§7). `OSTRICH_CONTACT_FB_ALPHA` must be unset.

Scenes: Helhest turning on flat ground (isotropic friction), the same with anisotropic wheel
friction, Helhest with a binding 15 Nm effort cap, a box kicked into sliding, and a pendulum.

1. **Unit level (C++ only):** every row's Jacobian against central finite differences of its
   residual, with the pose moved by the engine's integrator; engine-level checks on scenes with
   known answers (free fall, torque-free tumble, sphere at rest, sliding at μg).
2. **First iteration** (`nr_max_iters = 1`): residuals, Jacobians, linear system and integrator,
   before friction acts. Agreement is ~1e-7, except on touchdown steps, where the single
   unconverged linear solve is ill-conditioned and float32 roundoff decides the last digits:
   there Warp on CPU and Warp on GPU differ by 6e-5 in velocity from identical inputs, and the
   C++ engine by 2.6e-4. Bound: velocity 5e-4 relative.
3. **Converged** (60 Newton iterations, tolerance 1e-7, PCR and direct): on the steps where the
   C++ engine converges, both engines reach the same root to ~1e-7 m and ~1e-6 in velocity. This
   is the test that covers friction exactly.
4. **Default config:** median velocity difference below 3e-4, outliers below 2 mm. Exact
   agreement is not achievable here (§11.2): when Newton does not converge in 16 iterations, both
   engines follow the same iterates until roundoff splits the sequence and then select different
   best iterates; Warp on CPU vs GPU splits the same way.
5. **Collision:** along 1.5 s Warp runs (Helhest turning; the sliding box; a dropped sphere,
   cylinder and box; boxes stacked on a static block and a cylinder lying on one; Helhest
   driving over a 6 cm step and a ramp), `collide()` reproduces the contacts Warp used: median
   difference ~1.5e-7, 95th percentile below 1.2e-4. The outliers are ill-defined contacts where
   float32 and double take different branches, each traced to its cause:
   - a cylinder resting almost exactly upright: Newton picks the deepest rim point by
     normalising a vector of length sin(tilt) ~ 3e-5, and Warp's point lands ~2 mm off the
     cylinder surface; the C++ point (double) lies on it;
   - a line contact (a cylinder lying on a face, a wheel on the step's edge): the extra
     "deepest" contact is the witness point, which can lie anywhere along the line (same gap and
     normal), up to a wheel's width (0.11 m) apart;
   - a wheel within ~1 mm of an edge: the normal comes from GJK witness points converged only to
     GJK's tolerance (~2e-5 m), so it is good to ~0.01 in both engines (exact 0.157, Warp
     0.158, C++ 0.166 in the case traced); MPR itself agrees to 1e-7;
   - a wheel flat on a face at Newton's 0.1 deg threshold for adding the deepest contact: one to
     three steps in 150 have an extra contact (Warp's run varies between runs, so which of these
     cases occur does too);
   - on a terrain mesh (Helhest over 6 m of bumps): the contact sets match on all 150 steps,
     median 4e-7, but every triangle under a wheel gives its own (often line) contact, and
     Newton's reduction keeps one contact per slot, so near-equal candidates can swap: ~0.3% of
     contacts differ by more than 1 cm. Of those beyond 1 mm, nearly all are separated contacts,
     i.e. GJK's tolerance as above.
6. **Trajectory, own collision:** Helhest drives a 3 s turn on each engine alone; the chassis
   stays within ~1.3 mm and 0.01 deg of the Warp run, with no growth. A full-speed brake into an
   in-place turn (the chassis spins through ~140 deg before settling) also stays within 0.7 mm.
   Over the step and up and off the ramp (pitch up to 26 deg): 3.6 mm after 3 s, 6 mm after 4 s,
   from a 0.06 deg heading difference picked up at the step edge, in one Warp run; over six
   runs Warp itself ends 0.4-15 mm and up to 1 deg from the (deterministic) C++ run, so the test
   bounds are twice that spread. Over the terrain mesh: ~2 cm
   and 0.4 deg after 6 m (3 s); Warp is not repeatable there either (two GPU runs end ~9 mm
   apart, GPU vs CPU ~8 mm).

## 8. Milestones

| | content | done when |
|---|---|---|
| M0 ✅ | CMake skeleton, model file + exporter, model loading, bindings | Helhest exported and loaded by the parity tests |
| M1 ✅ | dynamics, joints, control, contact, friction, Newton loop with `parity` PCR | parity levels 1–4 pass on all scenes with injected contacts |
| M2 | `direct` LDLT mode ✅, benchmark ✅ (laptop), Jetson build, CI job | per-step time on the Jetson vs the 4.5 ms baseline |
| M3 ✅ | plane vs box/cylinder/sphere, box/cylinder vs box/cylinder (MPR/GJK/manifold), FPS | levels 5 and 6 pass |
| M4 | adjoint gradients reusing the factorization | gradients match the Warp adjoint and central finite differences on the Helhest gradient test |
| M5 | triangle mesh vs box/cylinder ✅; heightfields, threaded batches | mesh: levels 5 and 6 pass on mesh terrain |

M1–M2 is the go/no-go point. If the direct mode does not beat the GPU graph by
a wide margin, we stop there.

## 9. Python and C++ API sketch

```cpp
auto model = ostrich_cpu::load_model("helhest.json");
ostrich_cpu::Engine engine(model, ostrich_cpu::EngineConfig{});
ostrich_cpu::State s = model.initial_state();
ostrich_cpu::Control c = model.control();      // c.joint_target_vel[...]
auto contacts = ostrich_cpu::collide(model, s);
engine.step(s, c, contacts, 0.01, s);          // in place allowed
```

```python
import ostrich_cpu
from ostrich.export.cpu_model import export_model
engine = ostrich_cpu.Engine(ostrich_cpu.load_model_json(export_model(newton_model)))
q, u = engine.step(q, u, target_vel, dt=0.01)                 # own collision
q, u = engine.step(q, u, target_vel, dt=0.01, contacts=c)     # injected Warp contacts
```

## 10. Decisions

1. **Gyroscopic sign:** the Warp engine had the wrong sign; fixed there first (PR #76), and the
   C++ engine implements the corrected h_d = M(u − u⁻) − dt(f + m g − ω×Iω).
2. **Dependencies:** Eigen 3.4, nlohmann/json, doctest and nanobind, taken from the system if
   present, otherwise fetched by CMake at pinned releases.

## 11. Findings so far

1. **Speed** (`bench/bench_step.cpp`; Helhest, 1 world, collision included, waiting for each step;
   laptop: Core Ultra 7 155H, RTX A500, performance profile, 2026-12-08). Median per step:

   | scene | C++ PCR | C++ direct | Warp + CUDA graph | Warp GPU, no graph | Warp CPU |
   |---|---|---|---|---|---|
   | turn, flat ground (6 contacts) | 0.14 ms | 0.17 ms | 8.7 ms* | 71 ms* | 59 ms* |
   | step and ramp (11 contacts) | 0.14 ms | 0.25 ms | 8.1 ms* | 62 ms* | 53 ms* |
   | bumpy terrain mesh (24 contacts) | 0.28 ms | 0.54 ms | 9.4 ms | | |
   | surface.obj, rigid_gap 0.5 (32 contacts) | 0.66 ms | 1.48 ms | 9.2 ms | | |

   \* on battery; an earlier mains-powered run gave 4.5 ms for the graph on flat ground, so the
   C++ engine is ~14-60x faster than the graph. Collision itself is 0.6 us (flat), 4.6 us
   (boxes), 0.12 ms (bumpy mesh) and 0.27 ms (surface.obj: the convex path runs for each of
   ~550 triangles per step within the 0.5 m gap) of these. p99 is 2-3x the median (steps that
   run all Newton iterations). The PCR mode never forms the Schur complement: A v is applied row
   by row (each row touches at most two bodies), which took surface.obj from 1.07 to 0.66 ms;
   the direct mode still builds and factors the dense matrix. What remains on surface.obj: about
   14 Newton iterations per step, each 15 us of linear solve and 2 x 7 us of row assembly.
2. **Newton does not converge on most steps, in either engine.** With the default 16 iterations,
   the median step runs all 16. With 60 iterations, double precision and an exact linear solve,
   Newton still stalls at ||R||^2 ~ 1e-5 through contact transitions (Helhest landing). The cause
   is the friction formulation: the friction weight w is a lagged, under-relaxed fixed point, not
   part of the Newton update. So the direct solver cannot reduce the iteration count, and the
   linear solver is not what limits accuracy or speed on small scenes. A friction update that
   converges would speed up both engines.
3. **Collision coverage.** An infinite plane against spheres, boxes and cylinders (Newton's
   closed-form functions), and boxes and cylinders against each other (Newton's general convex
   path: MPR, GJK fallback, 5-direction perturbed support sampling, polygon clipping, reduction
   to 4 points, back-projection, the deepest-point fallback, the cylinder rolling projection;
   ported with Warp's buffer aliasing in the clipping kept). Newton's filtered pair list
   (`Model.shape_contact_pairs`) is exported, so collision groups and joint filters need no C++
   logic. Any other pair yields no contacts while the shapes' bounding spheres are out of range
   and raises an error once they are in range, so contacts are never silently missing. Triangle
   meshes against boxes and cylinders follow Newton's mesh path: triangles from an AABB query
   (the convex shape's tight AABB grown by the gap), back faces skipped, the convex path per
   triangle (with Newton's triangle support and MPR start point), then Newton's global contact
   reduction (20 icosahedron normal bins x 6 spatial extremes + deepest, and 100 voxel depth
   slots) before the writer and FPS. Not yet: pairs Newton handles in closed form with spheres
   and capsules (sphere-box, capsule-box, ...), other convex types (cone, ellipsoid, convex
   mesh), mesh vs plane, mesh vs mesh (Newton's SDF path) and heightfields.
4. **Collision cost**: see 1; from Python, `collide()` adds ~0.02 ms of call overhead.
5. **Warp's results are roundoff-sensitive where Newton has not converged.** The same Warp step
   on CPU and on GPU differs by up to 2e-4 in velocity once friction is active.
