"""Which contacts carry force when, on the grazing nominal (diagnostic)."""
import sys, pathlib, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import bundled_gradient as bg
from ostrich import AdjointConfig
ic_y = float(sys.argv[1]) if len(sys.argv) > 1 else 0.21
ic = {"xy": [0.0, ic_y], "yaw": 0.0}; target = {"xy": [3.0, 0.0], "yaw": 0.0}
weights = {"track": 1.0, "pos": 1.0, "yaw": 0.5, "vel": 0.3, "smooth": 1e-3, "reg": 1e-5}
params = bg.box2.initial_spline(10, 3, 0, "distance-aware", target["xy"], 4.0, noise_std=0.0)
sim = bg.make_sim(4.0, 0.08, ic, target, weights, 10, AdjointConfig())
bg.loss_and_grad(sim, params)
tr = sim.trajectory; dims = sim.solver.dims
shape_body = sim.solver.ostrich_model.shape_body.numpy()[0]
T = sim.clock.total_sim_steps
cnt = tr.contact_count.numpy()[:, 0]
nrm = tr.contact_normal.numpy()[:, 0]
s0 = tr.contact_shape0.numpy()[:, 0]; s1 = tr.contact_shape1.numpy()[:, 0]
fn = tr._constr_force.numpy()[:, 0, dims.offset_n:dims.offset_f]
poses = tr.body_pose.numpy()[:, 0]
def cls(n):
    ax = np.argmax(np.abs(n)); return "xyz"[ax] + ("+" if n[ax] > 0 else "-")
print(f"bodies: {poses.shape[1]}, steps {T}; chassis x(t) at 0.5 s intervals:",
      np.round(poses[::6, 0, 0], 2))
for t in range(T):
    rows = []
    for c in range(cnt[t]):
        b0, b1 = shape_body[s0[t, c]], shape_body[s1[t, c]]
        body = b0 if b0 >= 0 else b1
        other = "box" if (s0[t, c] == 1 or s1[t, c] == 1) else "gnd"
        if fn[t, c] > 1e-3 or other == "box":
            rows.append(f"b{body}:{other}:{cls(nrm[t, c])}:{fn[t, c]:.1f}")
    if any("box" in r for r in rows):
        print(f"t={t:2d} x={poses[t+1,0,0]:.2f} y={poses[t+1,0,1]:.3f} z={poses[t+1,0,2]:.3f} | " + " ".join(rows))
print("shape ids: box is shape 1?", "shape_body:", shape_body)
