<!-- Extracted from the Warp engine source at main 9c8230e (2026-12-07) by reading the code, not the docs.
     Spot-checked: gyroscopic sign (dynamics_constraint.py:45-50) and the NR/linear defaults (engine_config.py).
     Re-check a section against the code before relying on it for a parity failure. -->

# Ostrich forward step: what the code does now (reference for the C++ port)

Scope: one call of `OstrichEngine.step(state_in, state_out, control, contacts, dt)` with the default
`OstrichEngineConfig()` dataclass. The scene has rigid bodies, a free joint, revolute joints in
velocity-control mode with an effort cap, and contacts with isotropic and anisotropic friction.
Source of truth: the code under `src/ostrich` on branch `feat/cpp-engine` (snapshot of 2026-12-07).
Line numbers are for that snapshot.

Paths below are relative to `/home/kuceral4/projects/ostrich/src/ostrich/` unless they start with
`newton/`. Those are relative to `/home/kuceral4/projects/ostrich/third_party/newton/newton/_src/`.

Arithmetic: every array and kernel is **float32**, including the dot products and reductions.
Warp on CPU runs a kernel's threads serially in tid order, so atomics and "atomic slot"
assignment are deterministic on CPU. On GPU they are not.

---------------------------------------------------------------------------------------------------

## 0. One-paragraph summary

Ostrich is a Newton–Raphson solve on the unknowns (u, λ). The pose q is **not** an independent
unknown. After every Newton update it is recomputed from the start-of-step pose by one explicit
semi-implicit Euler step, q = Integrate(q⁻, u), using G(q⁻) (`core/newton_step.py:22-54`). Each
iteration does the following:
1. Assemble the residual R = [h_d; h_j; h_ctrl; h_n; h_f] together with Ĵ and a diagonal C.
2. Solve the Schur system (Ĵ M⁻¹ Ĵᵀ + C + 1e-6·I) Δλ = (Ĵ M⁻¹ h_d − h_c)/dt with at most
   16 iterations of Jacobi-preconditioned conjugate residual (PCR), starting from x₀ = 0.
3. Back-substitute Δu = M⁻¹(dt·ĴᵀΔλ − h_d).
4. Take the full step (no line search): u += Δu, λ += Δλ, then recompute q.
5. Evaluate ‖R‖² at the new point and store the iterate.

Contacts are position-level with a scaled, ε-smoothed Fischer–Burmeister (FB) function. Friction is
velocity-level, v_t + w·λ_t = 0. The weight w comes from a lagged fixed point that uses λ of the
previous iteration. It is under-relaxed with θ = 0.5 and gated on μ·λ_n(prev iter) > 1e-6.
λ starts at 0 every step. The cross-step warm starter runs, but its output is overwritten before use
(§5.1). The loop runs at least 2 and at most 16 iterations. At the end, the iterate with the smallest
‖R‖² among iterations ≥ 2 is restored and copied out.

---------------------------------------------------------------------------------------------------

## 1. Unknowns and their layout

### 1.1 Indexing

All engine arrays are batched as `[world, ...]`. Per world there are:
- N_b bodies, the per-world body count (`core/model.py:202`);
- N_J joints;
- N_C = `contacts.max_per_world` = **128** contact slots, allocated in full (`core/engine_config.py:405`,
  `core/base_engine.py:126`).

Global bodies and global joints are rejected (`core/model.py:193-198`). Global shapes, such as a
shared terrain, are allowed and are broadcast into every world's shape table.

### 1.2 Body pose q_i (warp `transform`, 7 floats)

- Layout `[p_x, p_y, p_z, q_x, q_y, q_z, q_w]`. The quaternion is stored (x, y, z, w) with the scalar
  **last** (`mechanics/kinematic_mapping.py:30-36`).
- p is the world position of the **body origin**. It is not the centre of mass (COM).
  R(q) maps body to world.
- The COM in world frame is x_com = p + R(q)·c, where c = `model.body_com` (body-frame COM offset).

### 1.3 Body velocity u_i (warp `spatial_vector`, 6 floats)

- Layout `[v_x, v_y, v_z, ω_x, ω_y, ω_z]`: "top" = linear, "bottom" = angular.
- v is the linear velocity **of the COM, in world frame**.
- ω is the angular velocity **in world frame**.
- This is Newton's convention (`newton/sim/state.py:113-117`). Integration confirms it: v moves the COM
  (`mechanics/pose_integration.py:78-91`), and the quaternion rate is q̇ = ½[0, ω] ⊗ q, a left
  multiplication, i.e. world-frame ω (`mechanics/kinematic_mapping.py:119-133`).
- External wrench f_ext = `state_in.body_f` uses the same layout: `[force (world, at COM), torque (world)]`
  (`newton/sim/state.py:130-136`).

### 1.4 Constraint vector λ

`data._constr_force` holds `num_constraints = N_j + N_ctrl + N_C + 2·N_C` floats per world
(`core/engine_dims.py:56-61`). The blocks are in this order:

| block | offset | size | content |
|---|---|---|---|
| joint | 0 | N_j = Σ rows(joint type) | per joint, in joint index order, `joint_constraint_offsets` (`core/model.py:83-121`) |
| control | N_j | N_ctrl = number of revolute/prismatic joints whose first-DOF `joint_dof_mode` ≠ 0 | one row per such joint, in joint order (`core/model.py:124-168`) |
| contact normal | N_j+N_ctrl | N_C (=128) | slot c, the c-th contact of this world after reduction |
| friction | N_j+N_ctrl+N_C | 2·N_C | slots 2c (along t1) and 2c+1 (along t2), interleaved per contact |

Rows per joint type (`core/model.py:88-99`; kernel row counts `constraints/joint_constraint.py:123-131`):
- PRISMATIC(0): 5
- REVOLUTE(1): 5, as rows [0,1,2] = linear along world X, Y, Z, then rows [3,4] = angular about the two
  hinge-orthogonal directions b1, b2
- BALL(2): 3
- FIXED(3): 6
- **FREE(4): 0**
- DISTANCE(5): 1, allocated but never activated
- D6(6): 6, allocated but never activated
- CABLE(7): 0

Control rows: 1 per revolute or prismatic joint whose `joint_dof_mode[qd_start]` ≠ NONE. Contacts: 1
normal row and 2 friction rows per slot. Free bodies contribute nothing to λ.

Units: λ is a **force** (N, or N·m for angular joint rows and revolute control rows). The
dynamics residual multiplies it by dt.

### 1.5 Residual vector R

R has length 6·N_b + num_constraints:
- `R = [h_d (6 floats per body, body order, [lin; ang]) ; h_j ; h_ctrl ; h_n ; h_f]`
  (`core/engine_data.py:111-114`, `core/data_views.py` sync).
- h_d is also kept as an N_b-long `spatial_vector` array. `sync_to_float` copies it into the first
  6·N_b floats.
- The merit used everywhere is ‖R‖₂², a plain sum of squares over all entries (`tiled.py:247-254`). No
  row is weighted. Inactive or unused rows are 0.

### 1.6 Other per-step state

- `body_pose_prev = q⁻`, `body_vel_prev = u⁻` (copied from `state_in`).
- `constr_force_prev_iter` = λ at the start of the current Newton iteration ("λ_prev").
- `friction_w[w, c]`: a vec2 holding the persistent relaxed friction weight per contact.
- `constr_active_mask`, `constr_body_idx[row] = (body_a, body_b)`, with −1 meaning world.
- `J_values[row] = (J_a, J_b)`, two spatial vectors.
- `C_values[row]`: the diagonal compliance.

---------------------------------------------------------------------------------------------------

## 2. Load phase (`load_data`, `core/base_engine.py:289-339`; `core/engine.py:44-59`)

What is read:
- `ext_force ← state_in.body_f` (`base_engine.py:303`).
- `joint_target_pos ← control.joint_target_pos`, `joint_target_vel ← control.joint_target_vel`.
- `body_pose_prev ← state_in.body_q`, `body_vel_prev ← state_in.body_qd`.
- Contacts, converted per world (§6).
- Contact reduction: **FPS with K = 8 per body pair is ON by default** (§6.3).
- `constr_force_prev_iter ← 0`, `friction_w ← 0` (`base_engine.py:328, 332`).
- Warm starter `apply(...)` (enabled by default). It writes `constr_force_prev_iter`, and that write is
  overwritten before anyone reads it (§5.1).

Then in `engine.step` (`core/engine.py:49-59`):
- `body_pose ← state_in.body_q` (**not integrated**: iteration 0 is linearised at q₀ = q⁻ with u₀ = u⁻),
- `body_vel ← state_in.body_qd`,
- `λ ← 0`. `warm_start.seed_iterate` is False, so there is no seeding.

What is **not** precomputed:
- There is no ũ (unconstrained velocity). Gravity and external force sit inside h_d (§3.1).
- There is no cached world inertia across iterations. R·I·Rᵀ is recomputed from the current iterate pose
  in every kernel that needs it (`mechanics/mass.py:21-33`). `world_inv_inertia` is recomputed at the
  start of every `compute_linear_system` (`core/linear_system.py:156-167`), using the iterate pose.
- Contact geometry is not cached. Lever arms, frames and effective masses are recomputed in every kernel
  call from q⁻ (§3.4, §3.5). They are constant across the Newton loop because q⁻ is constant.

Static model data used:
- `body_mass`, `body_inv_mass`;
- `body_inertia` and `body_inv_inertia` (body frame, about the COM);
- `body_com`;
- `joint_type/parent/child/X_p/X_c/axis/qd_start/enabled`;
- `joint_target_ke/kd`, `joint_effort_limit`;
- custom attributes `joint_dof_mode` (default NONE) and `joint_compliance` (default −1, meaning "use the
  global value"), added by `core/model_builder.py:17-35`;
- shape tables `shape_material_mu`, `friction_axis_local` (default (0,0,0)), `mu_perp` (default −1),
  `mu_stiction_scale`/`v_stribeck`/`stribeck_lateral_only` (default −1, meaning OFF), and `shape_body`
  (`core/model.py:281-290`, `core/model_builder.py:72-124`).

Gravity: `g = model.gravity[0]`, i.e. **world 0's gravity is used for every world**
(`constraints/dynamics_constraint.py:40`).

---------------------------------------------------------------------------------------------------

## 3. Residual blocks as implemented

Common notation:
- h = dt.
- For body i: mᵢ (mass), Wᵢ = mᵢ⁻¹, and I_i^b (body-frame inertia).
- I_i(q) = R(q) I_i^b R(q)ᵀ (world inertia at pose q) and I_i⁻¹(q) = R I_i^{b,−1} Rᵀ.
- M(q)·u := [m v; I(q) ω] (`compute_spatial_momentum`, `mechanics/mass.py:10-18`), and M⁻¹ likewise
  with Wᵢ and I⁻¹.
- J_a, J_b denote the per-body 6-vectors of a row. A row's value is J·u = J_a·u_a + J_b·u_b, a plain
  6-dot. A body index of −1 contributes nothing.
- Each constraint kernel exists twice: a "constraint" version used to build the linear system (it writes
  R, J, C and the mask) and a "residual" version (it writes R only). Both call the same `*_core`
  function, so they produce identical residuals for identical inputs. The only exceptions are the
  side-effect differences in §3.4.6 and §3.5.7.

### 3.1 Dynamics h_d (`constraints/dynamics_constraint.py:6-50`, plus atomic adds from every constraint)

For each body i, evaluated at the current iterate (q, u):

    h_d,i = M(q)(u_i − u⁻_i) − h·( f_ext,i + [m_i g; 0] + [0; s_gyro·(ω_i × (I_i(q) ω_i))] )
            − h · Σ_rows  J_row,i · λ_row

- s_gyro = 1 (`relaxation.gyro=True`).
- The world inertia uses the **iterate pose q**, not q⁻.
- **Sign:** at the time of extraction the gyroscopic term was *added* to the applied wrench, the
  wrong sign (Euler: I ω̇ = τ − ω × Iω). Fixed in PR #76; both engines now use −ω × Iω.
- The gyroscopic term is evaluated at the iterate ω. It has no Jacobian (§4).
- For contact-normal rows, J_row is the **FB-scaled Ĵ** (§3.4.4). For joints, control and friction it is
  the plain J.

### 3.2 Kinematics / integration (`mechanics/pose_integration.py:6-38`, called by `core/newton_step.py:43-54`)

There is no kinematic residual. After every Newton update, q is overwritten:

    x_com⁻ = p⁻ + R(r⁻) c
    x_com⁺ = x_com⁻ + h v⁺
    r̃     = r⁻ + (h/2) · Q(r⁻) ω⁺          (G evaluated at q⁻, not q⁺)
    r⁺     = r̃ / ‖r̃‖
    p⁺     = x_com⁺ − R(r⁺) c

Q(r)ω written out (scalar w, vector (x, y, z); `kinematic_mapping.py:119-133`):

    Δx = ( w ω₁ + z ω₂ − y ω₃) · h/2
    Δy = (−z ω₁ + w ω₂ + x ω₃) · h/2
    Δz = ( y ω₁ − x ω₂ + w ω₃) · h/2
    Δw = (−x ω₁ − y ω₂ − z ω₃) · h/2

This equals (h/2)·[0, ω] ⊗ r⁻ (a Hamilton product with the world-frame ω on the left). Normalisation
uses `wp.normalize`, which returns 0 for zero length. That case cannot occur here.

### 3.3 Joint constraints (position level, soft) (`constraints/joint_constraint.py:11-163`, `constraints/joint_kinematics.py`)

Joint frames at the iterate pose (`joint_kinematics.py:5-26`):
- Child: X_wc = q_c ∘ X_c, pos_c = translation(X_wc), r_c = pos_c − (q_c applied to com_c).
- Parent: the same with X_p. If parent = −1, q_p = identity and com_p = 0, so pos_p = translation(X_p).

The row error and Jacobian for a revolute joint depend on the row index k:

- Rows k = 0, 1, 2 (linear, along world axis e_k; `joint_kinematics.py:43-74`):
  - error = (pos_c − pos_p)[k];
  - J_c = (e_k, r_c × e_k);
  - J_p = (−e_k, −(r_p × e_k)).
- Rows k = 3, 4 (angular orthogonal; `joint_kinematics.py:116-147`):
  - (b1, b2) = `orthogonal_basis(axis_local)` (§3.6);
  - a_c = R(X_wc)·axis_local;
  - β_p = R(X_wp)·b_{k−3};
  - error = a_c · β_p;
  - ρ = a_c × β_p;
  - J_c = (0, ρ), J_p = (0, −ρ).
  - `axis_local = joint_axis[qd_start]`, expressed in the joint frame.

(The fixed, ball and prismatic rows are in `joint_kinematics.py:77-113, 150-183`.)

Residual and system terms per active row (`joint_constraint.py:301-315`):

    h_j = (error + κ λ_j) / h
    adds −h·J_p λ_j to h_d[parent] (if parent ≥ 0) and −h·J_c λ_j to h_d[child]
    Ĵ = (J_p, J_c)    (plain J)
    C_j = κ / h²

- κ = `joint_compliance[joint]` if it is ≥ 0, otherwise `compliance.joint` = **1e-5** (`joint_constraint.py:100-102`).
- Disabled joints (`joint_enabled == 0`) are skipped. Their rows keep their mask value, which is 0 from
  initialisation.
- The mask is written each linear-system build: 1 for each row < row_count.

### 3.4 Contact normal (position level, scaled smoothed FB) (`constraints/contact_constraint.py:48-138`)

#### 3.4.1 Per-contact inputs

From §6 (all per slot c):
- shape indices s0, s1, mapped to bodies b0 = shape_body[s0] and b1 = shape_body[s1]; −1 means
  static/world;
- body-local points P0, P1 (Newton `rigid_contact_point0/1`);
- normal n, which is **Newton's normal negated**, so n points from shape 1 toward shape 0;
- thicknesses t0, t1 (Newton `rigid_contact_margin0/1` = effective radius + shape margin).

For a static side, the pose is identity, W = 0 and I⁻¹ = 0.

#### 3.4.2 Gap: current iterate pose

    p0 = q0 ⊙ P0 − t0 n,  p1 = q1 ⊙ P1 + t1 n           (⊙ = transform_point)
    a  := signed_dist = n · (p0 − p1)                     (> 0 separated)

With Newton's construction this equals Newton's surface gap d (`newton/sim/collide.py:76-135`).

#### 3.4.3 Jacobian: previous pose q⁻, not the iterate

    p0⁻ = q0⁻ ⊙ P0 − t0 n,   ℓ0 = p0⁻ − (q0⁻ ⊙ com0),   J0 = ( n,  ℓ0 × n)    (if b0 ≥ 0)
    p1⁻ = q1⁻ ⊙ P1 + t1 n,   ℓ1 = p1⁻ − (q1⁻ ⊙ com1),   J1 = (−n,  ℓ1 × (−n)) (if b1 ≥ 0)
    W_n = J0 M0⁻¹(q⁻) J0ᵀ + J1 M1⁻¹(q⁻) J1ᵀ              (utils.compute_effective_mass, uses q⁻ rotation)
    β   = h² · W_n                                        ("precond", contact_constraint.py:109)

#### 3.4.4 FB function (`mechanics/complementarity.py:22-47`)

The constants:
- α = `CONTACT_FB_ALPHA` = 1.0. It is read from the env var `OSTRICH_CONTACT_FB_ALPHA` at import
  (`contact_constraint.py:9`).
- ε² = `compliance.contact_fb_smooth_eps_sq` = **1e-8**.

    A = α a,  B = β λ_n,  ρ = √(A² + B² + ε²)
    φ  = A + B − ρ
    ∂φ/∂a = α (1 − A/ρ),   ∂φ/∂λ = β (1 − B/ρ)

#### 3.4.5 Residual and system terms (`contact_constraint.py:130-136`)

    Ĵ_n  = (∂φ/∂a) · (J0, J1)
    h_n  = φ / h
    h_d[b0] += −h Ĵ_n,0 λ_n ;  h_d[b1] += −h Ĵ_n,1 λ_n     ← the FB factor ∂φ/∂a also scales the force in h_d
    C_n  = (∂φ/∂λ + κ_n) / h²,   κ_n = compliance.contact = 1e-6

Properties of this formulation:
- κ_n appears **only in C** (a Newton-step damper). It is absent from h_n.
- The velocities u, u⁻ are passed to the kernel but **not used**. There is no restitution: the shape
  restitution array is loaded (`core/model.py:282`) and never read.
- There is no clamping or projection of λ_n anywhere. A negative λ_n is possible at intermediate
  iterates.
- At the solution, A·B = ε²/2 (soft complementarity).

#### 3.4.6 Mask and side effects

In the linear-system kernel only (`contact_constraint.py:289-308`): slots with c ≥ contact_count[w], or
with s0 == s1, get mask 0, and **λ_n is written to 0**, along with h_n, J and C. Valid slots get mask 1
and `constr_body_idx = (b0, b1)`.

Every detected contact gets an active row, including separated ones out to the Newton detection gap.
The FB function drives their λ to about 0.

### 3.5 Friction (velocity level, lagged-w fixed point) (`constraints/friction_constraint.py:197-509`, kernels `517-964`)

Inputs per contact:
- the current iterate u, λ_t = (λ_1, λ_2);
- **λ_prev** = `constr_force_prev_iter`, i.e. λ at the start of the current Newton iteration (both the
  friction pair and λ_n,prev);
- q⁻ (for all geometry);
- `friction_w` (w_prev, a vec2).

#### 3.5.1 Gate (`friction_constraint.py:597, 821`)

The contact is inactive if

    max(μ_s0, μ_s1) · λ_n,prev ≤ load_gate = 1e-6

It is also inactive if c ≥ count or s0 == s1. Bilateral-patch skipping is not default. When inactive:
- the residual kernel writes h_f = 0 for both rows;
- the linear-system kernel additionally writes mask 0, J = 0, C = 0 and **λ_t := 0**;
- **`friction_w` is not touched**, so it keeps its value.

Because λ = 0 at step start, every contact is gated in **iteration 0**, in both the linear system and
the residual (§5).

#### 3.5.2 Frame and coefficients (`resolve_friction_frame`, `friction_constraint.py:79-156`)

Aniso flags: aniso_k = (‖axis_local_k‖² > 1e-6) AND (body_k ≥ 0). An axis on a static shape is ignored.

**Isotropic case (neither shape aniso):**
- (t1, t2) = orthogonal_basis(n) (§3.6);
- μ_x = μ_y = (μ0 + μ1)/2.

**Otherwise (shape 0 takes precedence if both are aniso):**
- axis_w = R(q_k⁻)·axis_local_k;
- μ_along = μ_k;
- μ_perp = mu_perp_k if it is ≥ 0, else μ_k;
- μ_other = μ of the other shape;
- τ = axis_w − (axis_w·n) n.

If ‖τ‖² < 1e-8, use the isotropic basis with μ_x = μ_y = (μ_along + μ_other)/2. Otherwise:

    t1 = τ/‖τ‖,  t2 = n × t1,  μ_x = (μ_along + μ_other)/2,  μ_y = (μ_perp + μ_other)/2

#### 3.5.3 Jacobians at q⁻ (`friction_constraint.py:446-466`)

The same lever arms as the normal row: r0 = p0⁻_adj − com0_w⁻ and r1 = p1⁻_adj − com1_w⁻, with the
±t·n offsets.

    J_t1,0 = ( t1,  r0×t1),  J_t2,0 = ( t2,  r0×t2)
    J_t1,1 = (−t1, −r1×t1),  J_t2,1 = (−t2, −r1×t2)
    v_t = (J_t1·u, J_t2·u)    (iterate u)
    r   = ½ (W_t1 + W_t2),   W_tk = J_tk M⁻¹(q⁻) J_tkᵀ   ("precond", no h² factor)

#### 3.5.4 Stribeck

Off by default: the shape sentinels are −1, so `resolve_stribeck_params` returns (−1, −1) and the branch
at `friction_constraint.py:269-281` is skipped. When on, it is applied as
μ ← μ·(1 + (s−1)·exp(−‖v_t‖/v_s)) before the branch below.

#### 3.5.5 Raw weight

Constants: ε = 1e-8 and denom_eps = 1e-6·h. FB₀(a, b; 1, r) = a + r b − √(a² + r²b²), with no ε
inside (`complementarity.py:4-19`).

**Isotropic branch, taken iff μ_x == μ_y (exact float equality; `friction_constraint.py:299-331`):**

    d   = h v_t;          ‖d‖ε = √(d·d + 1e-8)
    P   = ‖h λ_prev,t‖    (no ε)
    L   = μ · h · λ_n,prev
    c   = min(P, L);      g = L − c
    φf  = FB₀(‖d‖ε, g; 1, r)
    w_x = w_y = clamp( r (‖d‖ε − φf) / (r c + φf + 1e-6 h),  0, 1e5 )

The denominator uses the **cone-clamped** c = min(P, L), not P. This is the "Coulomb-cone bound fix".
At sliding it gives |λ_t| = μ λ_n.

**Anisotropic branch, taken iff μ_x != μ_y (`friction_constraint.py:333-379`):**

    μ̂_x = max(μ_x, 1e-6),  μ̂_y = max(μ_y, 1e-6)
    d̃   = (μ̂_x h v_t,x,  μ̂_y h v_t,y);     ‖d̃‖ε = √(d̃·d̃ + 1e-8)
    P̃   = ‖(h λ_prev,1 / μ̂_x,  h λ_prev,2 / μ̂_y)‖
    L̃   = h λ_n,prev
    c̃   = min(P̃, L̃);  g̃ = L̃ − c̃;  φ̃ = FB₀(‖d̃‖ε, g̃; 1, r)
    w̃   = clamp( r (‖d̃‖ε − φ̃) / (r c̃ + φ̃ + 1e-6 h), 0, 1e5 )
    w_x = w̃ / μ̂_x²,   w_y = w̃ / μ̂_y²

The branch is a hard switch on exact equality. Do **not** merge the two branches; they are not a
continuous limit of each other in the FB transition region. The isotropic branch is the original solver,
bit for bit.

#### 3.5.6 Under-relaxation (`friction_constraint.py:487-488`)

θ = `nr.w_relaxation` = **0.5**:

    w_used = (1 − θ) w_prev + θ w_raw      (per component)
    friction_w[c] ← w_used                 (written by BOTH the linear-system and residual kernels)

So the relaxation sequence advances **twice per Newton iteration**: once in `compute_linear_system`
and once in `compute_residual`. A gated call leaves it unchanged. `friction_w` is zeroed at every step
start, so the first active call gives w_used = 0.5·w_raw. It is never restored by best-iterate
backtracking. That does not matter for the output.

#### 3.5.7 Residual and system terms (`friction_constraint.py:490-495`)

    h_f,1 = v_t,x + w_x,used λ_1,    h_f,2 = v_t,y + w_y,used λ_2         (NOT divided by h)
    h_d[b0] += −h (J_t1,0 λ_1 + J_t2,0 λ_2);  h_d[b1] += −h (J_t1,1 λ_1 + J_t2,1 λ_2)
    Ĵ_f = J_t (plain)
    C_f,k = w_k,used / h + κ_f,    κ_f = compliance.friction = 1e-6   (κ_f only in C, not divided by h²)

### 3.6 `orthogonal_basis(a)` (`mechanics/geometry.py:4-19`)

Pick the unit vector e along the axis with the smallest |a_k|. Ties go to x if |a_x| ≤ |a_y| and
|a_x| ≤ |a_z|, otherwise to y if |a_y| ≤ |a_z|, otherwise to z. Then b1 = normalize(a × e) and
b2 = a × b1. The same basis is used for the revolute b1/b2 (with a = axis_local) and the isotropic
friction t1/t2 (with a = n).

### 3.7 Control constraint, revolute in TARGET_VELOCITY mode (`constraints/control_constraint.py:9-346`)

The row is active iff the joint is enabled, the type is revolute or prismatic,
`joint_dof_mode[qd_start]` ≠ 0, and child ≥ 0. JointMode values are NONE = 0, TARGET_POSITION = 1 and
TARGET_VELOCITY = 2 (`core/types.py`).

Revolute, at the iterate (q, u). If parent = −1, u_p = 0.

    a_w = R(X_wp) · axis_local                       (parent joint frame rotation)
    q̇_j = (ω_c − ω_p) · a_w                          (control_constraint.py:30-36)
    J_c = (0, a_w),  J_p = (0, −a_w)
    e   = q̇_j − v*                                   (v* = joint_target_vel[qd_start])
    if E > 0 and ke > 1e-6:  e = clamp(e, −E/ke, +E/ke)      (E = joint_effort_limit[qd_start])
    α   = 1/(h·ke) if h·ke > 1e-6 else 1e8
    h_ctrl = e + α λ_c h       (= e + λ_c/ke)
    h_d[p] += −h J_p λ_c ;  h_d[c] += −h J_c λ_c
    Ĵ_ctrl = (J_p, J_c),   C_ctrl = α          (NOT α/h or α/h²)

What these formulas imply:
- At the solution, λ_c = −ke·clamp(q̇_j − v*, ±E/ke), so |λ_c| ≤ E. This is how the effort limit caps
  the torque: the **error is clamped**, not λ.
- kd is unused in velocity mode.
- Newton's default `effort_limit` is 1e6 (`newton/sim/builder.py:459`), so the cap normally never binds.
- When the clamp is active, ∂h_ctrl/∂u is really 0, but the code still uses Ĵ = J. The linearisation is
  inexact there.
- With ke = 0 (Newton's default `target_ke`, `builder.py:456`), α = 1e8, so the drive is effectively off
  and nothing is clamped.

(TARGET_POSITION, for reference only: the error is the angle-wrapped (q_j − q*)/h, and
α = 1/(h²ke + h kd), or 1e8. The angle comes from q_j = 2·atan2(vec(q_rel)·axis, q_rel.w) with
q_rel = q_p⁻¹ q_c; `control_constraint.py:17-28, 132-157`.)

---------------------------------------------------------------------------------------------------

## 4. The linear system (`core/linear_system.py:17-388`, `optim/system_operator.py`, `optim/preconditioner.py`)

### 4.1 Derivation and what is dropped

Generic row form: h_c(u, λ) with ∂h_c/∂u ≈ Ĵ and ∂h_c/∂λ = c′ (diagonal), and
h_d = M(u − u⁻) − h·(…) − h Ĵᵀλ. The Newton step solves

    M Δu − h Ĵᵀ Δλ = −h_d
    Ĵ Δu + c′ Δλ   = −h_c

Eliminating Δu = M⁻¹(h Ĵᵀ Δλ − h_d) and dividing by h gives

    (Ĵ M⁻¹ Ĵᵀ + c′/h + reg·I) Δλ = (Ĵ M⁻¹ h_d − h_c) / h

So the stored C = c′/h:

| block | h_c | c′ = ∂h_c/∂λ | stored C |
|---|---|---|---|
| joint | (err + κλ)/h | κ/h | κ/h² |
| control | e + αλh | αh | α |
| normal | φ/h | (∂φ/∂λ)/h (+κ_n/h damper) | (∂φ/∂λ + κ_n)/h² |
| friction | v_t + wλ | w (+κ_f h damper) | w/h + κ_f |

Everything **dropped** from the true Jacobian:
- ∂M/∂q, ∂(gyro)/∂u, and the dependence of Ĵ on q, u and λ (no second-order or "curvature" terms).
- Friction: ∂w/∂u and ∂w/∂λ, since w is lagged and treated as constant.
- Control: the clamp derivative.

There is no explicit "h·∂c/∂q·G" term. The joint and contact J are velocity Jacobians in closed form,
built so that dc ≈ h·J·Δu under q = q⁻ + h G(q⁻) u. That is why every position-level residual is
divided by h. Note also:
- Joint J uses the **iterate** pose; contact and friction J use **q⁻**.
- M⁻¹ in the operator, the preconditioner, the right-hand side (RHS) and the back-substitution uses
  `world_inv_inertia` from the **iterate** pose.
- The FB effective mass β uses q⁻.

### 4.2 RHS (`linear_system.py:17-65`)

For active rows:

    b_i = ( Σ_{k∈{a,b}, body_k≥0} J_i,k · M_k⁻¹(q) h_d,k  −  h_c,i ) / h

Inactive rows get b_i = 0.

### 4.3 Operator (`system_operator.py:36-124`)

    (A x)_i = mask_i · ( Ĵ_i · M⁻¹ Ĵᵀ x  +  (C_i + reg) x_i ),     reg = linear.regularization = 1e-6

Inactive rows contribute nothing to Ĵᵀx and give (Ax)_i = 0.

### 4.4 Jacobi preconditioner (`preconditioner.py:9-80`)

    P_i⁻¹ = 1 / ( Ĵ_i M⁻¹ Ĵ_iᵀ + C_i + reg + 1e-6 )     (active rows)
    (P⁻¹ x)_i = mask_i · P_i⁻¹ x_i                    (inactive → 0)

Note the extra +1e-6 on top of reg. `P_inv_diag` is not cleared for inactive rows, but it is masked on
application.

### 4.5 PCR solve (`optim/pcr_solver.py:180-305`)

x₀ = 0 (`base_engine.py:459`); the solver uses iters = 16, tol = 1e-5 and atol = 1e-5.

    r = b − A x;  z = P⁻¹ r;  Az = A z;  p = z;  Ap = Az;  ρ = z·Az;  b² = b·b
    repeat:
        ρ_old = ρ
        y  = P⁻¹ Ap
        α  = ρ_old / (y·Ap)   if y·Ap > FLT_MIN(1.1754944e-38) else 0
        x += α p;  r −= α Ap;  z −= α y
        Az = A z;  ρ = z·Az
        β  = ρ/ρ_old          if ρ_old > FLT_MIN else 0
        p  = z + β p;  Ap = Az + β Ap
        it += 1
        stop if (for ALL worlds) r·r ≤ max(atol², tol²·b²)  or  it ≥ 16

Stopping and output:
- At least one iteration always runs. There is no early exit on the initial residual.
- The convergence test is over all worlds: every world keeps iterating while any world is unconverged.
- The solver returns the **last** x, not the best one.
- r is the unpreconditioned residual b − Ax.

### 4.6 Back-substitution (`linear_system.py:68-117, 355-388`)

    Δu_i = M_i⁻¹(q) ( h · Σ_rows Ĵ_row,i Δλ_row  −  h_d,i )

All rows contribute to the sum Σ. Inactive rows have Δλ = 0, because the PCR never moves them: P⁻¹ and A
both mask them.

---------------------------------------------------------------------------------------------------

## 5. The Newton loop (`core/base_engine.py:420-516`)

### 5.1 Initial guess and warm start

- q₀ = q⁻, u₀ = u⁻, λ₀ = 0, friction_w = 0.
- `warm_start.enabled = True` by default, so `ContactWarmStarter.apply` writes contact λ_n/λ_t seeds into
  `constr_force_prev_iter` (`collision/warm_start.py:664-747`). However:
  - `seed_iterate = False`, so λ₀ stays 0 (`core/engine.py:52-59`);
  - the very first action of every Newton iteration is `constr_force_prev_iter ← constr_force`
    (`base_engine.py:445`), which overwrites the seeds with 0 before any kernel reads them.

  **With default config the warm starter has no effect on the forward result.** A port can omit it.
  `snapshot()` (`base_engine.py:521`) only fills its own buffers.

### 5.2 Iteration k = 0, 1, … (one `nr_loop_step`, `base_engine.py:428-490`)

    λ_prev ← λ_k                                   (base_engine.py:445)
    compute_linear_system at (q_k, u_k, λ_k, λ_prev):
        world_inv_inertia(q_k); h_d ← dynamics; joint; control; contact; friction
        (kernel order: dynamics, joint, control, contact, friction; h_d by atomic adds;
         friction_w advanced once; λ_n of empty slots and λ_t of gated contacts set to 0)
        b ← RHS (§4.2)
    P⁻¹ ← Jacobi(§4.4)
    Δλ ← PCR(A, b), x₀ = 0                         (§4.5)
    Δu ← back-substitution (§4.6)
    u_{k+1} = u_k + Δu;  λ_{k+1} = λ_k + Δλ;  q_{k+1} = Integrate(q⁻, u_{k+1})     (full step)
    R_{k+1} = compute_residual(q_{k+1}, u_{k+1}, λ_{k+1}; λ_prev = λ_k)              (friction_w advanced again)
    E_{k+1} = ‖R_{k+1}‖²
    candidate slot k ← (q_{k+1}, u_{k+1}, λ_{k+1}, R_{k+1}, E_{k+1})                  (HistoryGroup, index = iter_count before increment)
    iter_count = k+1
    keep_running = (any world: E_{k+1} > atol²) OR (k+1 < backtrack_min_iter);  forced 0 if k+1 ≥ max_iters

Notes on the loop:
- **Line search is OFF by default** (`linesearch.enabled = False`, `engine_config.py:315`), so the step is
  always the full Newton step (`base_engine.py:480-484`).
- For reference only, the line search would evaluate 64 candidate step sizes α for (u, λ):
  - 32 log-spaced values in [1e-6, 0.05];
  - 32 linear values in [0.9, 1.1];
  - sorted, with the value closest to 1 forced to exactly 1.
  It would integrate q for each and pick the argmin of ‖R(α)‖² (`core/engine_data.py:15-39`,
  `core/linesearch.py`). Its batched friction kernels ignore θ.
- Convergence test: per world, E > atol² with atol = `nr.atol` = **1e-3**, i.e. ‖R‖² ≤ 1e-6
  (`base_engine.py:43-52, 249-276`). A single global iteration count covers all worlds.
- Iterations: min 2 (`backtrack_min_iter`), max **16** (`nr.max_iters`).
- In iteration 0 every friction row is gated: λ_prev = 0, so μ·λ_n,prev = 0 ≤ 1e-6. This holds for both
  the linear system and the residual R₁. Friction first acts in iteration 1, i.e. in R₂ and the system
  built at k = 1.

### 5.3 Best-iterate backtracking (`core/backtracking.py:12-95`, `core/reductions.py:29-62`)

Let n = iter_count (the number of iterations run, 2 ≤ n ≤ 16) and k_min = `backtrack_min_iter` = **2**.

- If n ≤ k_min (only possible as n = 2): pick slot n−1.
- Otherwise: pick k* = argmin over slots s ∈ [k_min, n) of E_{s+1}, using strict `<`, so the first
  minimum wins on ties.

Slots 0 and 1 (iterates 1 and 2) are never chosen when n > 2. Then (q, u, λ, R, E) are restored from slot
k*, per world.

### 5.4 Output (`core/engine.py:68-69`)

`state_out.body_q ← q_{k*+1}` and `state_out.body_qd ← u_{k*+1}`. Nothing else is written: no joint_q,
no joint_qd, no body_f, no contact forces. λ, R and E of the chosen iterate stay in `engine.data`.

---------------------------------------------------------------------------------------------------

## 6. Collision input and contact reduction

### 6.1 What `model.collide(state)` produces and the engine reads

`newton/sim/collide.py:63-143` and `newton/sim/contacts.py:153-182`. Per contact, the engine reads only
these fields (`core/contacts.py:144-176`):

| Newton field | meaning | used as |
|---|---|---|
| `rigid_contact_count[0]` | total count | loop bound |
| `rigid_contact_shape0/1` | shape A/B (global flat index, −1 none) | s0, s1 (remapped to per-world column) |
| `rigid_contact_point0/1` | **body-frame** points: A's core point = c − n_AB(½d_raw + r_effA), B's = c + n_AB(½d_raw + r_effB), each mapped by the inverse body pose at collide time | P0, P1 |
| `rigid_contact_normal` | unit normal **A→B**, world | **negated** → n (B→A) (`core/contacts.py:83`) |
| `rigid_contact_margin0/1` | r_eff + shape `margin` (ShapeConfig default 0) | t0, t1 |

The engine ignores `rigid_contact_offset0/1` (Newton's friction-anchor offsets), the per-contact
stiffness/damping/friction, and `rigid_contact_point_id`.

Detection criterion (upstream): a contact is written iff Newton's gap d ≤ gap_A + gap_B. The shape gap
defaults to `builder.rigid_gap` = **0.1 m** (`newton/sim/builder.py:1165, 5575`). So contacts up to
about 0.2 m apart reach the engine as active normal rows. The order of Newton's contacts is
GPU-scheduling dependent unless `CollisionPipeline(deterministic=True)` is set (default False,
`newton/sim/collide.py:480`).

**Port recommendation:** take Newton's Contacts as input rather than re-implementing collision.

### 6.2 Batching (`core/contacts.py:25-100`)

Contacts are distributed to worlds through an atomic per-world slot counter, in Newton's order on CPU.
- Contacts with s0 == s1 are dropped.
- A contact with both shapes global is dropped.
- When a world overflows max_per_world (128), the slot is dropped **but `contact_count[w]` is still
  incremented**, so count can exceed 128. The constraint kernels are safe because they launch over 128
  slots. The FPS kernel loops `range(count)` and would read out of bounds. **Clamp count to 128 in the
  port.**

### 6.3 Contact reduction: FPS, ON by default (`collision/config.py:42-43`, `collision/fps.py`)

`policy = "fps"`, K = `max_per_pair` = **8**. It runs once per step after batching, using q⁻
(`body_pose_prev`):

1. Group contacts by the **ordered** body pair (b0, b1), with −1 meaning static. Different shapes on the
   same body pair fall into the same group.
2. For each contact compute, after thickness offsets:
   - depth_j = n·(p1_w − p0_w), with p0_w = q0⁻⊙P0 − t0 n and p1_w = q1⁻⊙P1 + t1 n
     (= −signed_dist, positive when penetrating);
   - midpoint m_j = ½(p0_w + p1_w).
3. Seed: the deepest contact in the group, ties to the smaller index.
4. Repeat up to K−1 times: pick the unpicked contact maximising min over picked k of ‖m_j − m_k‖², ties
   to the smaller index.
5. Compaction: survivors are moved to the front of the slot arrays, in ascending original index order on
   CPU (atomic slot assignment, nondeterministic on GPU), and `contact_count` is set to the survivor
   count.

Groups with ≤ K contacts keep all of them. Restricting a C++ port to `policy="none"` changes results
whenever a pair has more than 8 contacts.

---------------------------------------------------------------------------------------------------

## 7. Default numerical constants

### OstrichEngineConfig dataclass defaults

| constant | value | where |
|---|---|---|
| nr.max_iters | 16 | engine_config.py:106 |
| nr.backtrack_min_iter (k_min, also the min NR iteration count) | 2 | :107 |
| nr.atol (on ‖R‖, compared squared) | 1e-3 | :108 |
| nr.w_relaxation θ | 0.5 | :120 |
| linear.max_iters (PCR) | 16 | :150 |
| linear.tol (relative, on ‖r‖/‖b‖) | 1e-5 | :151 |
| linear.atol | 1e-5 | :152 |
| linear.preconditioner_type | "jacobi" | :153 |
| linear.regularization (added to A diag and to the Jacobi diag) | 1e-6 | :154 |
| Jacobi extra stabiliser | +1e-6 | preconditioner.py:50 |
| compliance.joint κ (unless per-joint `joint_compliance` ≥ 0) | 1e-5 | :182 |
| compliance.contact κ_n (C only) | 1e-6 | :188 |
| compliance.friction κ_f (C only, added as-is) | 1e-6 | :189 |
| compliance.contact_fb_smooth_eps_sq ε² | 1e-8 | :196 |
| CONTACT_FB_ALPHA α (env `OSTRICH_CONTACT_FB_ALPHA`) | 1.0 | contact_constraint.py:9 |
| relaxation.friction / contact / gyro | cone / complementarity / True | :246-248 |
| relaxation.friction_load_gate | 1e-6 | :262 |
| linesearch.enabled | False | :315 |
| warm_start.enabled / seed_iterate | True / False (no effect, §5.1) | :365, :384 |
| contacts.max_per_world | 128 | :405 |
| contacts.reduction | fps, K = 8 | collision/config.py:42-43 |

### Hard-coded constants

| constant | value | where |
|---|---|---|
| friction ‖d‖ smoothing ε | 1e-8 | friction_constraint.py:295 |
| friction denominator ε | 1e-6·dt | :297 |
| friction w clamp | [0, 1e5] | :328-329, 370-371 |
| aniso μ floor | 1e-6 | :338 |
| aniso axis-length² threshold | 1e-6 | :109 |
| aniso tangent-length² threshold | 1e-8 | :145 |
| control: denominator threshold / α fallback | 1e-6 / 1e8 | control_constraint.py:154-157, 167-170 |
| control: ke threshold for the effort clamp | 1e-6 | :163 |
| PCR denormal guard | 1.1754944e-38 | pcr_solver.py:13 |

### Newton defaults that matter

| constant | value | where |
|---|---|---|
| rigid_gap | 0.1 | newton/sim/builder.py:1165 |
| ShapeConfig.margin | 0 | :254 |
| JointDofConfig.effort_limit | 1e6 | :459 |
| target_ke / target_kd | 0 / 0 | :456-457 |
| custom joint_dof_mode | NONE | core/model_builder.py:17 |
| custom joint_compliance | −1 | :27 |
| mu_perp | −1 | :82 |
| friction_axis_local | 0 | :72 |
| Stribeck sentinels | −1 | :95-124 |

**Caution: the Hydra YAML used by the examples is NOT the dataclass default.** See
`/home/kuceral4/projects/ostrich/examples/conf/engine/ostrich.yaml`:

| setting | YAML | dataclass |
|---|---|---|
| nr.backtrack_min_iter | 4 | 2 |
| nr.atol | 1e-5 | 1e-3 |
| linear.max_iters | 26 | 16 |
| linear.tol, linear.atol | 1e-3 | 1e-5 |
| compliance.joint | 6e-10 | 1e-5 |
| compliance.friction | 1e-8 | 1e-6 |
| contacts.max_per_world | 256 | 128 |

Parity tests should pin the config explicitly.

---------------------------------------------------------------------------------------------------

## 8. Where the code deviates from docs/theory

1. **No kinematic residual or backward Euler.** The docs (`non-linear-system.md`, h_kin =
   q⁺ − q⁻ − hG(q⁺)u⁺, and `numerical-solution.md` Steps 4/6, Δq = hGΔu, q += αΔq) describe q as an
   unknown updated by Δq. In the code, q is always recomputed as semi-implicit Euler with **G(q⁻)**, then
   normalised (§3.2). The initial iterate q₀ = q⁻ is not consistent with u₀.
2. **Residual scaling.** The docs give h_b = c + Σλ, h_n = φ(c, λ), and A = ĴM⁻¹Ĵᵀ + C with
   b = ĴM⁻¹h_d − h_c. The code divides position-level rows by h, uses C = c′/h, and divides the RHS by
   h. The back-substitution is Δu = M⁻¹(**h**ĴᵀΔλ − h_d), not M⁻¹(ĴᵀΔλ − h_d).
3. **Contact FB.** The docs use the plain FB φ(c, λ) = c + λ − √(c² + λ²). The code uses a scaled,
   smoothed FB: α = 1, β = h²·W_n with W_n evaluated at q⁻, and +ε² = 1e-8 under the root. The residual
   is φ/h. There is an extra Newton-only damper κ_n = 1e-6 in C. The FB derivative ∂φ/∂a also scales the
   normal force inside **h_d**. The Jacobian uses q⁻ lever arms while the gap uses the iterate pose.
4. **Restitution / velocity-level contacts.** The docs offer a velocity-level alternative with
   restitution and Baumgarte. Only the position-level FB exists (plus the non-default "equality" rung).
   Restitution is not implemented.
5. **Friction.** The docs' W = (|Jᵀu| − φ_f)/(‖λ_f‖ + φ_f), with φ_f(|Jᵀu|, μλ_n − ‖λ_f‖) at the current
   iterate, is wrong in several respects. The code:
   - works at the impulse level (h·v_t, h·λ);
   - uses a preconditioned FB(·, ·; 1, r) with r = mean tangential inverse effective mass;
   - uses **λ_prev** (start-of-iteration λ) for λ_n and ‖λ_t‖;
   - normalises the denominator by the cone-clamped min(‖λ_t,prev‖, μλ_n,prev) instead of ‖λ_f‖;
   - adds 1e-6·h to the denominator and clamps w to [0, 1e5];
   - has an anisotropic elliptical-cone branch with combine rules;
   - under-relaxes w (θ = 0.5) with a persistent buffer advanced twice per iteration;
   - gates on max(μ)·λ_n,prev > 1e-6, so there is no friction in iteration 0;
   - adds κ_f = 1e-6 to C only;
   - uses the averaged combine rule μ = (μ0 + μ1)/2.
   The docs also say friction is "isotropic"; anisotropic is supported.
6. **Control.** The docs say C_ctrl = α, with error definitions matching for position and velocity. The
   docs do **not** mention the effort-limit clamp on the velocity error (§3.7), the α = 1e8 fallback when
   ke ≈ 0, or that the clamp derivative is ignored. The docs' generic form J u + Cλ + b is accurate for
   velocity mode only up to the clamp.
7. **Best-iterate backtracking.** The docs give k_min = 5 by default; the code default is **2**, and the
   YAML uses 4. The docs say every iterate x_k is a candidate; the code stores *post-update* iterates,
   and for n > 2 slots 0 and 1 are excluded. The docs also omit that k_min doubles as a forced minimum
   iteration count.
8. **Line search.** It is described in the docs as an optional Step 5. That is accurate, and it is off by
   default. The docs omit that its batched kernels ignore w_relaxation.
9. **PCR.** `linear-solver.md` says it "returns the best iterate found so far" at max iterations; the code
   returns the last iterate. The docs show symmetric P^{1/2}AP^{1/2}; the code is standard left-
   preconditioned CR with P⁻¹ = 1/(A_ii + reg + 1e-6). The convergence test is ‖r‖² ≤ max(atol²,
   tol²‖b‖²), batched over all worlds.
10. **Mass matrix notation.** The docs use M̃ = GᵀMG on n_u. The code uses the plain block diagonal
    [mI, I_world(q_iterate)] per body. The dynamics include gravity, external wrench and a gyroscopic
    term ω × Iω whose sign appears **opposite** to Euler's equations (it is added to the applied
    torque). The docs mention no gyroscopic term at all.
11. **Joint residual.** The docs' "position-level, c + Σλ = 0" matches in spirit, but the residual is
    (c + κλ)/h with κ = 1e-5 default (soft joints), and C = κ/h². The revolute "hinge axes collinear"
    rows are a_c·(R_p b_k) = 0 for the two parent-frame orthogonal directions b1, b2 from
    `orthogonal_basis`.
12. **Contact reduction and warm start** are not in the theory docs. FPS (K = 8 per body pair) is on by
    default. The warm starter is on, but it is a no-op for the forward result (§5.1).

---------------------------------------------------------------------------------------------------

## 9. Ambiguities and porting hazards (flagged, not guessed)

- **Gyroscopic sign** (`dynamics_constraint.py:45, 50`): was h_d = M(u−u⁻) − h(f + m g + ω×Iω), a sign
  error; fixed in PR #76 (tests/test_gyroscopic.py).
- **Gravity per world:** only `model.gravity[0]` is used.
- **Overflowed contact_count** (> 128) with FPS reads beyond the arrays (§6.2). Behaviour is undefined in
  the original; clamp in the port and expect mismatch only in that overflow case.
- **Order dependence.** h_d is accumulated by atomic adds in kernel order: dynamics, then joints by
  joint, control, contacts by slot, friction by slot. PCR dots and ‖R‖² are float32 sums. On a CPU Warp
  device these are serial and deterministic. Exact bitwise parity therefore requires matching the
  summation order (Warp's tile reductions sum in tiles of 256). Otherwise expect float32-roundoff-level
  differences, which the min-residual selection and the FB/w nonlinearity can amplify into a different
  chosen iterate.
- **Convergence across worlds is global** in both NR and PCR. A single-world port matches a multi-world
  run only if every world converges at the same iteration.
- **The control row uses Ĵ = J even when the effort clamp is saturated**, so its linearisation
  is inconsistent there.
- **λ_n is never projected.** A negative λ_n gates friction off for the next iteration.
- **Linear-system side effects.** The linear-system kernels write λ = 0 for empty normal slots and gated
  friction rows (`contact_constraint.py:291, 303`; `friction_constraint.py:765-766, 791-792, 824-825`).
  This is part of the iterate and should be reproduced.
- **D6/DISTANCE joints** allocate rows that stay inactive (out of scope).
- **`OSTRICH_CONTACT_FB_ALPHA`** env var changes α at import. Parity runs must leave it unset.
