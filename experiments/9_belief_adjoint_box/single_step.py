"""Single-step check of per-mode enumeration against per-step Monte Carlo.

At a contested step i (same incoming adjoint), compare
  enum:  sum_m P(m) g_m     (one hard adjoint per enumerated mode)
  mc:    mean_k g(w_k)      (forward re-solve from the shifted previous state + hard adjoint)
on the outgoing gradients, and report the enumerated contacts' margins, mode
weights, and the empirical activation frequency of the same face contacts in
the draws.
"""
import sys, pathlib, dataclasses, json
import numpy as np, warp as wp
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import mode_enum as me
import bundled_gradient as bg
from ostrich import LoggingConfig

sigma = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
ndraw = int(sys.argv[2]) if len(sys.argv) > 2 else 64
steps = [int(x) for x in sys.argv[3:]] if len(sys.argv) > 3 else None
ic = {"xy": [0.0, 0.21], "yaw": 0.0}; target = {"xy": [3.0, 0.0], "yaw": 0.0}
weights = {"track": 1.0, "pos": 1.0, "yaw": 0.5, "vel": 0.3, "smooth": 1e-3, "reg": 1e-5}
params = bg.box2.initial_spline(10, 3, 0, "distance-aware", target["xy"], 4.0, noise_std=0.0)
sim_cfg, rc, ec = bg.box2.make_configs(4.0, 0.08)
sim_cfg = dataclasses.replace(sim_cfg, use_cuda_graph=False)
me.ModeEnumSim.backward_mode = "hard"; me.ModeEnumSim.sigma = sigma
sim = me.ModeEnumSim(sim_cfg, rc, ec, LoggingConfig(), ic_xy=ic["xy"], ic_yaw=ic["yaw"],
                     target_xy=target["xy"], target_yaw=target["yaw"], weights=weights, K=10)
bg.loss_and_grad(sim, params)   # fills the buffer incl. incoming adjoints for every step
tr, data, dims = sim.trajectory, sim.solver.data, sim.solver.dims
shape_body = sim.solver.ostrich_model.shape_body.numpy()[0]

def cls(n):
    ax = int(np.argmax(np.abs(n))); return "xyz"[ax] + ("+" if n[ax] > 0 else "-")

def face_key(s0, s1, n):
    b0, b1 = shape_body[s0], shape_body[s1]; body = b0 if b0 >= 0 else b1
    other = "box" if (s0 == 1 or s1 == 1) else "gnd"
    return f"b{body}:{other}:{cls(n)}"

def outgoing():
    return np.concatenate([data.body_vel_prev.grad.numpy().ravel(), data.body_pose_prev.grad.numpy().ravel(),
                           data.joint_target_vel.grad.numpy().ravel()])

def cmp(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30)), float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))

if steps is None:
    steps = []
    for i in range(sim.clock.total_sim_steps):
        sim._load(i); cnt, m, g = sim.contact_margins(i)
        modes, nc = sim.quadrature_modes(cnt, m, g)
        if nc > 0: steps.append(i)
    print("contested steps:", steps)
rng = np.random.default_rng(3)
for i in steps:
    sim._load(i); cnt, margin, gvec = sim.contact_margins(i)
    modes, nc = sim.quadrature_modes(cnt, margin, gvec)
    s0 = tr.contact_shape0.numpy()[i, 0, :cnt]; s1 = tr.contact_shape1.numpy()[i, 0, :cnt]; nrm = tr.contact_normal.numpy()[i, 0, :cnt]
    fn = tr._constr_force.numpy()[i, 0, dims.offset_n:dims.offset_n + cnt]
    contested = sorted(set(int(c) for ovr, _ in modes for c in np.where(ovr[:cnt] > 0)[0]))
    print(f"\n=== step {i}: {cnt} contacts, {nc} contested, {len(modes)} modes")
    for c in contested:
        gn = np.linalg.norm(gvec[c]); p_act = float(np.mean([w for ovr, w in modes if ovr[c] == 1]) if any(ovr[c] == 1 for ovr, _ in modes) else 0.0)
        p_act = sum(w for ovr, w in modes if ovr[c] == 1)
        print(f"   contact {c:3d} {face_key(s0[c], s1[c], nrm[c]):14s} f_n={fn[c]:7.2f} margin={margin[c]:+.4f} m  z={margin[c]/(sigma*gn):+.2f}  P(active)={p_act:.2f}  nominal={'active' if margin[c] > 0 else 'separated'}")
    # --- enumeration ---
    g_hard = None; g_enum = None
    for k, (ovr, w) in enumerate(modes):
        sim._load(i); data.zero_gradients()
        wp.copy(data.contact_mode_override, wp.array(ovr[None, :], dtype=wp.int32, device=data.device))
        sim.solver.step_backward(); g = outgoing()
        g_enum = w * g if g_enum is None else g_enum + w * g
    data.contact_mode_override.zero_()
    sim._load(i); data.zero_gradients(); sim.solver.step_backward(); g_hard = outgoing()
    # --- per-step MC ---
    q_nom = sim.states[i].body_q.numpy().copy(); gs = []; act_freq = {}
    for k in range(ndraw):
        w = rng.standard_normal(2) * sigma
        q = q_nom.copy(); q[:, 0] += w[0]; q[:, 1] += w[1]
        wp.copy(sim._scratch_in.body_q, wp.array(q, dtype=wp.transform, device=data.device))
        wp.copy(sim._scratch_in.body_qd, sim.states[i].body_qd); wp.copy(sim._scratch_in.body_f, sim.states[i].body_f)
        sim.collision_pipeline.collide(sim._scratch_in, sim._scratch_contacts)
        sim.solver.step(state_in=sim._scratch_in, state_out=sim._scratch_out, control=sim.controls[i], contacts=sim._scratch_contacts, dt=sim.clock.dt)
        # empirical activation per face key
        oc = sim.solver.ostrich_contacts; c2 = int(oc.contact_count.numpy()[0])
        f2 = data._constr_force.numpy()[0, dims.offset_n:dims.offset_n + c2]
        keys = set(face_key(a, b, n) for a, b, n, f in zip(oc.contact_shape0.numpy()[0, :c2], oc.contact_shape1.numpy()[0, :c2], oc.contact_normal.numpy()[0, :c2], f2) if f > 1e-3)
        for key in keys: act_freq[key] = act_freq.get(key, 0) + 1
        wp.copy(data.body_pose_grad, tr.body_pose.grad[i + 1]); wp.copy(data.body_vel_grad, tr.body_vel.grad[i + 1])
        data.zero_gradients(); sim.solver.step_backward(); gs.append(outgoing())
    gs = np.array(gs); g_mc = gs.mean(0); se = np.linalg.norm(gs.std(0, ddof=1)) / np.sqrt(ndraw) / np.linalg.norm(g_mc)
    # zero-noise re-solve baseline
    wp.copy(sim._scratch_in.body_q, sim.states[i].body_q); wp.copy(sim._scratch_in.body_qd, sim.states[i].body_qd); wp.copy(sim._scratch_in.body_f, sim.states[i].body_f)
    sim.collision_pipeline.collide(sim._scratch_in, sim._scratch_contacts)
    sim.solver.step(state_in=sim._scratch_in, state_out=sim._scratch_out, control=sim.controls[i], contacts=sim._scratch_contacts, dt=sim.clock.dt)
    wp.copy(data.body_pose_grad, tr.body_pose.grad[i + 1]); wp.copy(data.body_vel_grad, tr.body_vel.grad[i + 1])
    data.zero_gradients(); sim.solver.step_backward(); g_re0 = outgoing()
    print(f"   empirical activation of face contacts over {ndraw} draws: " + ", ".join(f"{k}:{v/ndraw:.2f}" for k, v in sorted(act_freq.items()) if 'box' in k))
    print(f"   |hard|={np.linalg.norm(g_hard):.4f} |resolve0|={np.linalg.norm(g_re0):.4f} |enum|={np.linalg.norm(g_enum):.4f} |mc|={np.linalg.norm(g_mc):.4f} (mc se {se:.3f})")
    print(f"   hard vs resolve0: cos={cmp(g_hard, g_re0)[0]:+.4f} rel={cmp(g_hard, g_re0)[1]:.3f} | hard vs mc: cos={cmp(g_hard, g_mc)[0]:+.4f} rel={cmp(g_hard, g_mc)[1]:.3f} | enum vs mc: cos={cmp(g_enum, g_mc)[0]:+.4f} rel={cmp(g_enum, g_mc)[1]:.3f} | resolve0 vs mc: rel={cmp(g_re0, g_mc)[1]:.3f}")
sim.close()
