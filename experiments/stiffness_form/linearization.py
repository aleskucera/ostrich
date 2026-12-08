"""How much does the symmetric Newton linearisation cost?

One residual F(x), x = (u, λ): the engine's own residual (compute_linear_system
writes it into data.res) with the friction weight W evaluated at the CURRENT
iterate (prev_iter := λ, nr.w_relaxation = 1), so F has no iteration lag and
F(x) = 0 is the discrete NCP. Inactive constraint rows get F_i = λ_i.

Newton x ← x − A⁻¹ F(x) from the engine's starting point (u_prev, λ = 0),
solved densely (no PCR), with three matrices A:

  sym           the engine's matrix [[M, −dt Jᵀ], [J, dt (C + reg)]]: W frozen,
                no dW/du, dW/dλ, no gyroscopic derivative, plus the contact
                damper (compliance.contact/dt) and regularisation.
  exact+damper  central-difference Jacobian of F plus the SAME diagonal damper
                and regularisation as sym. sym vs this = the cost of the
                symmetric approximation alone.
  exact         central-difference Jacobian of F alone, least-squares solve
                (redundant coplanar contacts make it singular).

Each with a full step and with backtracking on ‖F‖ (halve up to 10 times).
Float32 kernels limit the attainable ‖F‖ and the FD Jacobian accuracy.

Run: PYTHONPATH=src python experiments/stiffness_form/linearization.py
"""

import dataclasses
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import newton
import numpy as np
import warp as wp
from ostrich.core.engine import OstrichEngine
from ostrich.core.engine_config import OstrichEngineConfig
from ostrich.core.linear_system import compute_linear_system
from ostrich.core.logging_config import LoggingConfig
from ostrich.mechanics import integrate_body_pose_kernel

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE))
import box_on_plane  # noqa: E402
import box_stack  # noqa: E402

wp.init()

DT = 0.01
NEWTON_ITERS = 30
TOL = 1e-3  # engine nr.atol
OUT = HERE / "results"


@wp.kernel
def _set_force(body_f: wp.array(dtype=wp.spatial_vector), f: wp.spatial_vector):
    body_f[wp.tid()] = f


class Problem:
    """F(x), the engine's symmetric matrix, and an FD Jacobian at one timestep."""

    def __init__(self, engine):
        self.e = engine
        cfg = engine.config
        self.cfg = dataclasses.replace(cfg, nr=dataclasses.replace(cfg.nr, w_relaxation=1.0))
        d = engine.dims
        self.Nu, self.Nc, self.Nb = d.N_u, d.N_c, d.N_b
        self.N = self.Nu + self.Nc
        reg = cfg.linear.regularization
        # Diagonal the engine adds to dt*C that is not part of the residual's derivative.
        damp = np.full(self.Nc, DT * reg)
        damp[d.slice_n] += cfg.compliance.contact / DT
        damp[d.slice_f] += DT * cfg.compliance.friction
        self.damp = damp

    def _load(self, x):
        e, d = self.e, self.e.dims
        u = x[: self.Nu].reshape(1, self.Nb, 6).astype(np.float32)
        lam = x[self.Nu :].reshape(1, self.Nc).astype(np.float32)
        e.data.body_vel.assign(u)
        e.data._constr_force.assign(lam)
        e.data._constr_force_prev_iter.assign(lam)
        wp.launch(
            integrate_body_pose_kernel,
            dim=(d.N_w, d.N_b),
            inputs=[e.data.body_vel, e.data.body_pose_prev, e.ostrich_model.body_com, DT],
            outputs=[e.data.body_pose],
        )
        compute_linear_system(e.ostrich_model, e.ostrich_contacts, e.data, self.cfg, d)

    def F(self, x):
        self._load(x)
        F = self.e.data._res.numpy()[0].astype(np.float64)
        mask = self.e.data.constr_active_mask.full.numpy()[0]
        inactive = mask == 0.0
        F[self.Nu :][inactive] = x[self.Nu :][inactive]
        return F, mask

    def A_sym(self, x):
        self._load(x)
        data, m = self.e.data, self.e.ostrich_model
        Nu = self.Nu
        J = data.J_values.full.numpy()[0]  # (Nc, 2, 6)
        C = data.C_values.full.numpy()[0]
        bidx = data.constr_body_idx.full.numpy()[0]
        mask = data.constr_active_mask.full.numpy()[0]
        mass = m.body_mass.numpy()[0]
        Iinv = data.world_inv_inertia.numpy()[0]
        A = np.zeros((self.N, self.N))
        for b in range(self.Nb):
            A[6 * b : 6 * b + 3, 6 * b : 6 * b + 3] = mass[b] * np.eye(3)
            A[6 * b + 3 : 6 * b + 6, 6 * b + 3 : 6 * b + 6] = np.linalg.inv(Iinv[b])
        reg = self.cfg.linear.regularization
        for c in range(self.Nc):
            r = Nu + c
            if mask[c] == 0.0:
                A[r, r] = 1.0
                continue
            for s in range(2):
                b = bidx[c, s]
                if b >= 0:
                    A[6 * b : 6 * b + 6, r] += -DT * J[c, s]
                    A[r, 6 * b : 6 * b + 6] += J[c, s]
            A[r, r] += DT * (C[c] + reg)
        return A

    def A_fd(self, x):
        A = np.zeros((self.N, self.N))
        _, mask = self.F(x)
        for j in range(self.N):
            if j >= self.Nu and mask[j - self.Nu] == 0.0:
                A[j, j] = 1.0
                continue
            h = 1e-3 * max(1.0, abs(x[j]))
            xp, xm = x.copy(), x.copy()
            xp[j] += h
            xm[j] -= h
            A[:, j] = (self.F(xp)[0] - self.F(xm)[0]) / (2 * h)
        return A

    def A_fd_damped(self, x):
        A = self.A_fd(x)
        _, mask = self.F(x)
        idx = self.Nu + np.nonzero(mask)[0]
        A[idx, idx] += self.damp[idx - self.Nu]
        return A


def newton_solve(prob, x0, variant, backtrack):
    x = x0.copy()
    Fx, _ = prob.F(x)
    hist = [np.linalg.norm(Fx)]
    for _ in range(NEWTON_ITERS):
        if variant == "sym":
            A = prob.A_sym(x)
            dx = np.linalg.solve(A, -Fx)
        elif variant == "exact+damper":
            dx = np.linalg.solve(prob.A_fd_damped(x), -Fx)
        else:
            dx = np.linalg.lstsq(prob.A_fd(x), -Fx, rcond=1e-10)[0]
        t = 1.0
        x_new = x + dx
        F_new, _ = prob.F(x_new)
        if backtrack:
            for _ in range(10):
                if np.linalg.norm(F_new) < hist[-1]:
                    break
                t *= 0.5
                x_new = x + t * dx
                F_new, _ = prob.F(x_new)
        x, Fx = x_new, F_new
        hist.append(np.linalg.norm(Fx))
    return np.array(hist), x


def iters_to_tol(h):
    hit = np.nonzero(h <= TOL)[0]
    return int(hit[0]) if len(hit) else None


VARIANTS = ["sym", "exact+damper", "exact"]


def analyse(engine, s_in, ctrl, contacts):
    engine.load_data(s_in, ctrl, contacts, DT)
    prob = Problem(engine)
    u0 = s_in.body_qd.numpy().reshape(-1).astype(np.float64)
    x0 = np.concatenate([u0, np.zeros(prob.Nc)])
    out = {}
    for bt in (False, True):
        for v in VARIANTS:
            h, x = newton_solve(prob, x0, v, bt)
            out[(v, bt)] = (h, x)
    return out


def scenario_runs():
    """Yield (scenario, step, model builder args) with analysis hooks."""
    S = box_on_plane.SETTLE_STEPS
    box = box_on_plane.build_model()
    yield "box settle", box, None, 60, [1, 5, 40]
    for name in ("stick", "slide", "spin"):
        yield f"box {name}", box, box_on_plane.SCENARIOS[name], S + 50, [S, S + 10, S + 40]
    for name, masses in box_stack.PROFILES.items():
        yield f"stack {name}", box_stack.build_model(masses), None, 160, [1, 10, 50, 150]


def main():
    OUT.mkdir(exist_ok=True)
    results = {}
    for scen, model, force, n_steps, at in scenario_runs():
        engine = OstrichEngine(model=model, sim_steps=n_steps, config=OstrichEngineConfig(),
                               logging_config=LoggingConfig())
        s_in, s_out = model.state(), model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, s_in)
        ctrl = model.control()
        for k in range(n_steps):
            if force is not None and k >= box_on_plane.SETTLE_STEPS:
                wp.launch(_set_force, dim=model.body_count,
                          inputs=[s_in.body_f, wp.spatial_vector(*force)])
            contacts = model.collide(s_in)
            if k in at:
                r = analyse(engine, s_in, ctrl, contacts)
                results[(scen, k)] = r
                xs = r[("sym", True)][1]
                xe = r[("exact+damper", True)][1]
                row = []
                for bt in (False, True):
                    for v in VARIANTS:
                        h = r[(v, bt)][0]
                        it = iters_to_tol(h)
                        row.append(f"{'—' if it is None else it:>3}/{h[-1]:7.1e}")
                print(f"{scen:13s} step {k:3d} | " + " | ".join(row)
                      + f" | Δx(sym,exact+d)={np.abs(xs - xe).max():.1e}", flush=True)
            engine.step(s_in, s_out, ctrl, contacts, DT)
            s_in, s_out = s_out, s_in

    # Plot: one panel per scenario, backtracking variants, every analysed step
    scens = list(dict.fromkeys(s for s, _ in results))
    fig, axes = plt.subplots(2, (len(scens) + 1) // 2, figsize=(4 * ((len(scens) + 1) // 2), 7),
                             sharey=True)
    colors = {"sym": "C0", "exact+damper": "C1", "exact": "C2"}
    for ax, scen in zip(axes.flat, scens):
        for (s, k), r in results.items():
            if s != scen:
                continue
            for v in VARIANTS:
                ax.semilogy(r[(v, True)][0], color=colors[v], alpha=0.7,
                            label=v if k == min(kk for ss, kk in results if ss == scen) else None)
        ax.axhline(TOL, color="k", lw=0.5, ls="--")
        ax.set_title(scen)
        ax.set_xlabel("Newton iteration")
    axes.flat[0].set_ylabel("‖F‖")
    axes.flat[0].legend()
    for ax in axes.flat[len(scens):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "linearization.png", dpi=120)
    json.dump({f"{s}|{k}|{v}|{'bt' if bt else 'full'}": h.tolist()
               for (s, k), r in results.items() for (v, bt), (h, _) in r.items()},
              open(OUT / "linearization.json", "w"))
    print(f"\nsaved {OUT / 'linearization.png'}")


if __name__ == "__main__":
    main()
