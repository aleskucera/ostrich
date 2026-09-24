"""Per-mode enumeration of contested contacts in Ostrich's adjoint (tier 1b).

Per step t of the backward pass, the exact bundled Jacobian under an injected
xy position noise w ~ N(0, s^2 I) is  A_t^bar = sum_m P(m) A_t(m)  over contact
modes m (active / separated per contact).  For a rigid shift w the margin of
contact c moves linearly, m_c(w) = m_c + g_c . w, so the mode of every w is
known in closed form from the converged step; P(m) is integrated by 2-D
Gauss-Hermite quadrature over w (no simulator draw).  One HARD adjoint solve
per distinct mode, weighted by P(m).  Forward pass untouched.

Modes of the backward pass:
  hard        the engine's adjoint (reference behaviour)
  enum        per-mode enumeration as above
  perstep_mc  the fair referee for `enum`: per step, N draws of w, re-solve
              the step forward from the shifted previous state, hard adjoint
              with the same incoming gradient, average (Suh et al.'s per-step
              bundled Jacobian by Monte Carlo)
"""
import argparse
import dataclasses
import json
import os
import pathlib
import sys
import time

import numpy as np
import warp as wp

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import bundled_gradient as bg  # noqa: E402
from ostrich import AdjointConfig, LoggingConfig, WarmStartConfig  # noqa: E402

ALPHA = float(os.environ.get("OSTRICH_CONTACT_FB_ALPHA", "1.0"))


# ----------------------------- small numpy geometry --------------------------
def quat_rotate(q, v):
    u, s = q[:3], q[3]
    return 2.0 * np.dot(u, v) * u + (s * s - np.dot(u, u)) * v + 2.0 * s * np.cross(u, v)


def quat_to_mat(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def tf_point(T, p):
    return T[:3] + quat_rotate(T[3:], p)


IDENT = np.array([0, 0, 0, 0, 0, 0, 1.0], dtype=np.float32)


class ModeEnumSim(bg.box2.HelhestJuniorBoxFinalPoseOptimizer):
    backward_mode = "hard"
    sigma = 0.05
    draws_per_step = 32
    quad_n = 9
    max_contested = 8
    max_modes = 16
    rng = np.random.default_rng(7)

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._q0_nominal = self.states[0].body_q.numpy().copy()
        self.diag = []
        self._scratch_in = self.model.state()
        self._scratch_out = self.model.state()
        self._scratch_contacts = self.model.collide(self._scratch_in)
        # EngineData.friction_w (damped friction weight, nr.w_relaxation=0.5)
        # is rewritten by every friction-kernel call and is NOT in the
        # trajectory buffer, so the engine's backward pass linearizes friction
        # with a stale weight. Save it per step in the forward and restore it
        # before each adjoint solve (disable with fw_restore=False to
        # reproduce the engine's default behaviour).
        self.fw_restore = True
        self._fw = [wp.zeros_like(self.solver.data.friction_w)
                    for _ in range(self.clock.total_sim_steps)]
        x, wgt = np.polynomial.hermite.hermgauss(self.quad_n)
        X, Y = np.meshgrid(x, x)
        WX, WY = np.meshgrid(wgt, wgt)
        self._quad_nodes = np.stack([X.ravel(), Y.ravel()], 1) * np.sqrt(2.0)  # for unit sigma
        self._quad_w = (WX * WY).ravel() / np.pi

    # ---- contact margins of the converged step i (numpy replica of compute_contact_core) ----
    def contact_margins(self, i):
        tr, dims, model = self.trajectory, self.solver.dims, self.solver.ostrich_model
        cnt = int(tr.contact_count.numpy()[i, 0])
        n_all = tr.contact_normal.numpy()[i, 0, :cnt]
        p0_all = tr.contact_point0.numpy()[i, 0, :cnt]
        p1_all = tr.contact_point1.numpy()[i, 0, :cnt]
        t0_all = tr.contact_thickness0.numpy()[i, 0, :cnt]
        t1_all = tr.contact_thickness1.numpy()[i, 0, :cnt]
        s0_all = tr.contact_shape0.numpy()[i, 0, :cnt]
        s1_all = tr.contact_shape1.numpy()[i, 0, :cnt]
        fn_all = tr._constr_force.numpy()[i, 0, dims.offset_n:dims.offset_n + cnt]
        pose_cur = tr.body_pose.numpy()[i + 1, 0]
        pose_prev = tr.body_pose.numpy()[i, 0]
        shape_body = model.shape_body.numpy()[0]
        com = model.body_com.numpy()[0]
        m_inv = model.body_inv_mass.numpy()[0]
        I_inv = model.body_inv_inertia.numpy()[0]
        dt = float(self.clock.dt)
        margin = np.zeros(cnt); gvec = np.zeros((cnt, 2))
        for c in range(cnt):
            n = n_all[c]; b0 = int(shape_body[s0_all[c]]); b1 = int(shape_body[s1_all[c]])
            if s0_all[c] == s1_all[c]:
                continue
            T0 = pose_cur[b0] if b0 >= 0 else IDENT
            T1 = pose_cur[b1] if b1 >= 0 else IDENT
            p0_adj = tf_point(T0, p0_all[c]) - t0_all[c] * n
            p1_adj = tf_point(T1, p1_all[c]) + t1_all[c] * n
            sd = float(np.dot(n, p0_adj - p1_adj))
            jmj = 0.0
            for b, sgn, pl, th in ((b0, 1.0, p0_all[c], -t0_all[c]), (b1, -1.0, p1_all[c], t1_all[c])):
                if b < 0:
                    continue
                Tp = pose_prev[b]
                padj_prev = tf_point(Tp, pl) + th * n
                lever = padj_prev - tf_point(Tp, com[b])
                jlin = sgn * n; jang = np.cross(lever, jlin)
                R = quat_to_mat(Tp[3:]); Iw = R @ I_inv[b] @ R.T
                jmj += m_inv[b] * np.dot(jlin, jlin) + jang @ Iw @ jang
            precond = dt * dt * jmj
            margin[c] = precond * fn_all[c] - ALPHA * sd
            shift = 1.0 if (b0 >= 0 and b1 < 0) else (-1.0 if (b1 >= 0 and b0 < 0) else 0.0)
            gvec[c] = -ALPHA * shift * n[:2]
        return cnt, margin, gvec

    def quadrature_modes(self, cnt, margin, gvec):
        """Distinct active sets over the injected-noise quadrature and their weights."""
        gn = np.linalg.norm(gvec, axis=1)
        z = np.where(gn > 1e-9, np.abs(margin) / (self.sigma * np.maximum(gn, 1e-9)), np.inf)
        contested = np.where(z < 4.0)[0]
        if len(contested) > self.max_contested:
            contested = contested[np.argsort(z[contested])[:self.max_contested]]
        full = self.solver.dims.contact_count
        if len(contested) == 0:
            return [(np.zeros(full, np.int32), 1.0)], 0
        modes = {}
        for node, wq in zip(self._quad_nodes * self.sigma, self._quad_w):
            act = (margin[contested] + gvec[contested] @ node) > 0.0
            key = tuple(act.tolist())
            modes[key] = modes.get(key, 0.0) + wq
        items = sorted(modes.items(), key=lambda kv: -kv[1])[:self.max_modes]
        tot = sum(w for _, w in items)
        out = []
        for key, w in items:
            ovr = np.zeros(full, np.int32)
            ovr[contested] = np.where(np.array(key), 1, 2)
            out.append((ovr, w / tot))
        return out, len(contested)

    # ---- gradient bookkeeping ----
    def _grad_arrays(self):
        d = self.solver.data
        return [d.body_vel_prev.grad, d.body_pose_prev.grad, d.joint_target_vel.grad,
                d.joint_target_pos.grad, d.ext_force.grad]

    def _read_grads(self):
        return [a.numpy().copy() for a in self._grad_arrays()]

    def _write_grads(self, accs):
        for a, acc in zip(self._grad_arrays(), accs):
            wp.copy(a, wp.array(acc, dtype=a.dtype, device=a.device))

    def _load(self, i):
        tr, data = self.trajectory, self.solver.data
        tr.load_step(i, data, self.solver.ostrich_contacts)
        if self.fw_restore:
            wp.copy(data.friction_w, self._fw[i])

    def _backward_hard(self, i):
        tr, data = self.trajectory, self.solver.data
        self._load(i)
        data.zero_gradients()
        self.solver.step_backward()
        tr.save_gradients(i, data)
        tr.save_pose_gradients(i, data)

    def _backward_enum(self, i):
        tr, data = self.trajectory, self.solver.data
        self._load(i)
        cnt, margin, gvec = self.contact_margins(i)
        modes, n_cont = self.quadrature_modes(cnt, margin, gvec)
        accs = None
        for k, (ovr, wgt) in enumerate(modes):
            if k > 0:
                self._load(i)
            data.zero_gradients()
            wp.copy(data.contact_mode_override, wp.array(ovr[None, :], dtype=wp.int32, device=data.device))
            self.solver.step_backward()
            g = self._read_grads()
            accs = [wgt * x for x in g] if accs is None else [a + wgt * x for a, x in zip(accs, g)]
        data.contact_mode_override.zero_()
        self._write_grads(accs)
        tr.save_gradients(i, data)
        tr.save_pose_gradients(i, data)
        self.diag.append({"step": i, "contested": int(n_cont), "modes": len(modes),
                          "top_weight": float(modes[0][1])})

    def _backward_perstep_mc(self, i):
        tr, data = self.trajectory, self.solver.data
        q_nom = self.states[i].body_q.numpy().copy()
        draws = self.rng.standard_normal((self.draws_per_step, 2)) * self.sigma
        accs = None
        for w in draws:
            q = q_nom.copy(); q[:, 0] += w[0]; q[:, 1] += w[1]
            wp.copy(self._scratch_in.body_q, wp.array(q, dtype=wp.transform, device=data.device))
            wp.copy(self._scratch_in.body_qd, self.states[i].body_qd)
            wp.copy(self._scratch_in.body_f, self.states[i].body_f)
            self.collision_pipeline.collide(self._scratch_in, self._scratch_contacts)
            self.solver.step(state_in=self._scratch_in, state_out=self._scratch_out,
                             control=self.controls[i], contacts=self._scratch_contacts, dt=self.clock.dt)
            wp.copy(data.body_pose_grad, tr.body_pose.grad[i + 1])
            wp.copy(data.body_vel_grad, tr.body_vel.grad[i + 1])
            data.zero_gradients()
            self.solver.step_backward()
            g = self._read_grads()
            accs = [x / self.draws_per_step for x in g] if accs is None else [a + x / self.draws_per_step for a, x in zip(accs, g)]
        self._load(i)
        self._write_grads(accs)
        tr.save_gradients(i, data)
        tr.save_pose_gradients(i, data)

    def _forward_backward(self):
        self.trajectory.zero_grad()
        for i in range(self.clock.total_sim_steps):
            self.collision_pipeline.collide(self.states[i], self.contacts)
            self.solver.step(state_in=self.states[i], state_out=self.states[i + 1],
                             control=self.controls[i], contacts=self.contacts, dt=self.clock.dt)
            self.trajectory.save_step(i, self.solver.data, self.solver.ostrich_contacts)
            wp.copy(self._fw[i], self.solver.data.friction_w)
        self.tape.reset()
        with self.tape:
            self.compute_loss()
        self.tape.backward(self.loss)
        fn = {"hard": self._backward_hard, "enum": self._backward_enum,
              "perstep_mc": self._backward_perstep_mc}[self.backward_mode]
        for i in range(self.clock.total_sim_steps - 1, -1, -1):
            fn(i)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["hard", "enum", "perstep_mc", "traj_mc"], default="enum")
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--repeats", type=int, default=8)
    ap.add_argument("--draws-per-step", type=int, default=32)
    ap.add_argument("--horizon-s", type=float, default=4.0)
    ap.add_argument("--dt", type=float, default=0.08)
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--ic-y", type=float, default=0.21)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--belief-sigma", type=float, default=0.0,
                    help="tier-1 belief clamp width (m) in the adjoint (AdjointConfig.belief_sigma=(w, w, 0)); use with --mode hard")
    ap.add_argument("--no-fw-restore", action="store_true",
                    help="do not restore the per-step friction weight in the backward pass (engine default behaviour)")
    ap.add_argument("--no-warm-start", action="store_true",
                    help="disable the cross-step contact warm start in every arm (the per-step re-solve cannot reproduce it)")
    args = ap.parse_args()

    ic = {"xy": [0.0, args.ic_y], "yaw": 0.0}
    target = {"xy": [3.0, 0.0], "yaw": 0.0}
    weights = {"track": 1.0, "pos": 1.0, "yaw": 0.5, "vel": 0.3, "smooth": 1e-3, "reg": 1e-5}
    params = bg.box2.initial_spline(args.K, bg.box2.NUM_WHEEL_DOFS, args.seed, "distance-aware",
                                    target["xy"], args.horizon_s, noise_std=0.0)
    sim_cfg, rc, ec = bg.box2.make_configs(args.horizon_s, args.dt)
    sim_cfg = dataclasses.replace(sim_cfg, use_cuda_graph=False)
    if args.no_warm_start:
        ec = dataclasses.replace(ec, warm_start=WarmStartConfig(enabled=False))
    if args.belief_sigma > 0:
        ec = dataclasses.replace(ec, adjoint=AdjointConfig(belief_sigma=(args.belief_sigma, args.belief_sigma, 0.0)))
    ModeEnumSim.backward_mode = "hard" if args.mode == "traj_mc" else args.mode
    ModeEnumSim.sigma = args.sigma
    ModeEnumSim.draws_per_step = args.draws_per_step
    sim = ModeEnumSim(sim_cfg, rc, ec, LoggingConfig(), ic_xy=ic["xy"], ic_yaw=ic["yaw"],
                      target_xy=target["xy"], target_yaw=target["yaw"], weights=weights, K=args.K)
    sim.fw_restore = not args.no_fw_restore
    grads, losses, times = [], [], []
    rng = np.random.default_rng(1234)
    for r in range(args.repeats):
        sim.diag = []
        t0 = time.perf_counter()
        off = tuple(rng.standard_normal(2) * args.sigma) if args.mode == "traj_mc" else (0.0, 0.0)
        l, g, xy = bg.loss_and_grad(sim, params, offset_xy=off)
        times.append(time.perf_counter() - t0)
        grads.append(g); losses.append(l)
        extra = ""
        if args.mode == "enum" and sim.diag:
            nm = np.array([d["modes"] for d in sim.diag]); nc = np.array([d["contested"] for d in sim.diag])
            extra = f" modes/step mean={nm.mean():.2f} max={nm.max()} contested>0 in {int((nc > 0).sum())}/{len(nc)} steps"
        print(f"[{args.mode} s={args.sigma}] repeat {r}: loss={l:.5f} |g|={np.linalg.norm(g):.5f} ({times[-1]:.0f}s){extra}", flush=True)
    grads = np.array(grads)
    gm = grads.mean(0)
    spread = float(np.linalg.norm(grads.std(0, ddof=1)) / np.sqrt(len(grads)) / np.linalg.norm(gm)) if len(grads) > 1 else float("nan")
    print(f"RESULT {args.mode} sigma={args.sigma}: |g|={np.linalg.norm(gm):.5f} spread={spread:.3f} mean time {np.mean(times):.0f}s", flush=True)
    if args.out:
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump({"args": vars(args), "grads": grads.tolist(), "grad_mean": gm.tolist(),
                   "spread": spread, "losses": losses, "times": times,
                   "diag_last": sim.diag if args.mode == "enum" else None}, open(args.out, "w"), indent=1)
        print("saved", args.out)
    sim.close()


if __name__ == "__main__":
    main()
