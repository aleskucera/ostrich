"""Batched forward rollouts of the box-obstacle task (exp 3 box2): N worlds,
each driven by its own spline parameters, forward only. The task loss is
recomputed per world in numpy with exactly the formula of
HelhestJuniorBoxFinalPoseOptimizer.compute_loss, so a zeroth-order bundled
gradient costs one batched rollout.

    python batched.py --validate [--cpu]   # world 0 must equal the original sim
"""
import argparse
import dataclasses
import importlib.util
import pathlib
import sys

import numpy as np
import warp as wp

if "--cpu" in sys.argv:
    wp.set_device("cpu")
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("box2", ROOT / "experiments/3_gradient_quality_box2/optimize_ostrich.py")
box2 = importlib.util.module_from_spec(_spec)
sys.path.insert(0, str(ROOT / "experiments/3_gradient_quality_box2"))
_spec.loader.exec_module(box2)

import newton  # noqa: E402
from ostrich import LoggingConfig  # noqa: E402
from ostrich.core.model_builder import OstrichModelBuilder  # noqa: E402
from examples.helhest_junior.replay_real import BOX_CENTER, BOX_HALF_EXTENTS  # noqa: E402

WHEELS = slice(box2.WHEEL_DOF_OFFSET, box2.WHEEL_DOF_OFFSET + box2.NUM_WHEEL_DOFS)
WEIGHTS = {"track": 1.0, "pos": 1.0, "yaw": 0.5, "vel": 0.3, "smooth": 1e-3, "reg": 1e-5}


def task_configs(horizon, dt, converged=False, cpu=False, fixed_iters=False):
    """fixed_iters: no early stopping (atol/tol 0), so every world runs the same
    number of Newton and linear iterations. Early stopping is decided across ALL
    worlds, which couples a world's result to its neighbours (0.5-2.4% loss)."""
    sim_cfg, rc, ec = box2.make_configs(horizon, dt)
    if converged:
        ec = dataclasses.replace(
            ec, nr=dataclasses.replace(ec.nr, max_iters=32, atol=1e-5, backtrack_min_iter=24),
            linear=dataclasses.replace(ec.linear, max_iters=32, tol=1e-5, atol=1e-5))
    if fixed_iters:
        ec = dataclasses.replace(ec, nr=dataclasses.replace(ec.nr, atol=0.0),
                                 linear=dataclasses.replace(ec.linear, tol=0.0, atol=0.0))
    if cpu:
        sim_cfg = dataclasses.replace(sim_cfg, use_cuda_graph=False)
    return sim_cfg, rc, ec


class BatchedBox:
    def __init__(self, n_worlds, ic, target, horizon=6.0, dt=0.08, K=10, converged=False, fixed_iters=True,
                 weights=WEIGHTS, mu_front=0.8, mu_rear=1.2, mu_rolling=0.7, terminal_tail_frac=0.10):
        self.N, self.dt, self.K = n_worlds, dt, K
        self.ic, self.target, self.weights = ic, target, weights
        self.T = int(round(horizon / dt))
        self.tail_frac = terminal_tail_frac
        _, _, ec = task_configs(horizon, dt, converged, fixed_iters=fixed_iters)
        b = OstrichModelBuilder()
        b.rigid_gap = 0.2
        ground_cfg = newton.ModelBuilder.ShapeConfig(mu=0.8, ke=150.0, kd=150.0, kf=500.0)
        b.add_ground_plane(cfg=ground_cfg)
        b.add_shape_box(body=-1, xform=wp.transform(wp.vec3(*BOX_CENTER), wp.quat_identity()),
                        hx=BOX_HALF_EXTENTS[0], hy=BOX_HALF_EXTENTS[1], hz=BOX_HALF_EXTENTS[2],
                        cfg=newton.ModelBuilder.ShapeConfig(mu=0.8, ke=150.0, kd=150.0, kf=500.0))
        q = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(ic["yaw"]))
        box2.create_helhest_junior_model(
            b, xform=wp.transform(wp.vec3(float(ic["xy"][0]), float(ic["xy"][1]), 0.5), q),
            control_mode="velocity", k_p=250.0, k_d=0.0, friction_left_right=mu_front,
            friction_rear=mu_rear, mu_rolling=mu_rolling)
        self.model = b.finalize_replicated(num_worlds=n_worlds)
        self.engine = ec.create_engine(self.model, sim_steps=self.T, logging_config=LoggingConfig(),
                                       differentiable_simulation=False)
        self.pipeline = newton.CollisionPipeline(self.model, requires_grad=False)
        self.s0 = self.model.state()
        self.contacts = self.model.collide(self.s0)
        self.bpw = self.model.body_count // n_worlds          # bodies per world; chassis = first
        self.dofs = self.model.joint_dof_count // n_worlds
        W, _ = box2.make_interp_matrix(self.T, K)
        self.Wi = W
        t_norm = np.arange(self.T + 1) / self.T
        self.ref = np.stack([ic["xy"][0] + t_norm * (target["xy"][0] - ic["xy"][0]),
                             ic["xy"][1] + t_norm * (target["xy"][1] - ic["xy"][1])], 1)

    def controls(self, params):
        """params (N, K, 3) -> per-step wheel targets (T, N, 3)."""
        return np.einsum("tk,nkd->tnd", self.Wi, params)

    def rollout(self, params, ic_offsets=None):
        """params (N, K, 3); ic_offsets (N, 2) optional rigid xy shift of each world.
        Returns chassis poses (T+1, N, 7) and wheel targets (T, N, 3)."""
        u = self.controls(params).astype(np.float32)
        s, o = self.model.state(), self.model.state()
        q = self.s0.body_q.numpy().copy()
        if ic_offsets is not None:
            for w in range(self.N):
                q[w * self.bpw:(w + 1) * self.bpw, :2] += ic_offsets[w]
        s.body_q.assign(q)
        s.body_qd.assign(self.s0.body_qd.numpy())
        control = self.model.control()
        jtv = np.zeros((self.N, self.dofs), np.float32)
        poses = [s.body_q.numpy()[::self.bpw].copy()]
        for t in range(self.T):
            jtv[:, WHEELS] = u[t]
            control.joint_target_vel.assign(jtv.reshape(control.joint_target_vel.shape))
            self.pipeline.collide(s, self.contacts)
            self.engine.step(s, o, control, self.contacts, self.dt)
            s, o = o, s
            poses.append(s.body_q.numpy()[::self.bpw].copy())
        return np.array(poses, dtype=np.float64), u.astype(np.float64)

    def loss(self, poses, u):
        """Per-world task loss, identical to HelhestJuniorBoxFinalPoseOptimizer.compute_loss."""
        w = self.weights
        Ts = poses.shape[0]
        xy = poses[:, :, :2]
        L = w["track"] / Ts * np.sum(np.sum((xy - self.ref[:, None, :]) ** 2, -1), 0)
        L += w["pos"] * np.sum((xy[-1] - np.asarray(self.target["xy"])) ** 2, -1)
        qx, qy, qz, qw = (poses[-1, :, i] for i in range(3, 7))
        yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        L += w["yaw"] * (1 - np.cos(yaw - self.target["yaw"]))
        tail = max(2, int(round(Ts * self.tail_frac)))
        start = Ts - 1 - tail
        v = (xy[start + 1:Ts] - xy[start:Ts - 1]) / self.dt
        L += w["vel"] / tail * np.sum(np.sum(v ** 2, -1), 0)
        L += w["smooth"] / (self.T - 1) * np.sum(np.sum(np.diff(u, axis=0) ** 2, -1), 0)
        L += w["reg"] / self.T * np.sum(np.sum(u ** 2, -1), 0)
        return L

    def metrics(self, poses):
        """Per-world final metrics, as HelhestJuniorBoxFinalPoseOptimizer.final_metrics."""
        T = self.T
        pT, pT1 = poses[T - 1], poses[T - 2]      # final_metrics reads trajectory index T-1 (= state T-1)
        pos_err = np.linalg.norm(pT[:, :2] - np.asarray(self.target["xy"]), axis=-1)
        speed = np.linalg.norm((pT[:, :2] - pT1[:, :2]) / self.dt, axis=-1)
        return pos_err, speed, (pos_err < 0.2) & (speed < 0.3)


def _validate(cpu):
    ic = {"xy": [0.03, 0.05], "yaw": 0.04}
    target = {"xy": [3.1, -0.1], "yaw": 0.1}
    params = box2.initial_spline(10, 3, 1042, "constant", target["xy"], 6.0, noise_std=0.2)
    sim_cfg, rc, ec = task_configs(6.0, 0.08, cpu=cpu)
    ref = box2.HelhestJuniorBoxFinalPoseOptimizer(sim_cfg, rc, ec, LoggingConfig(), ic_xy=ic["xy"], ic_yaw=ic["yaw"],
                                                   target_xy=target["xy"], target_yaw=target["yaw"],
                                                   weights=WEIGHTS, K=10)
    ref.spline_params = params.copy(); ref._apply_params(params)
    ref.diff_step(); wp.synchronize()
    L_ref = float(ref.loss.numpy()[0]); m_ref = ref.final_metrics()
    bb = BatchedBox(3, ic, target)
    P = np.stack([params, params + 0.3, params])
    poses, u = bb.rollout(P)
    L = bb.loss(poses, u)
    pe, sp, ok = bb.metrics(poses)
    print(f"original sim : loss {L_ref:.9f}  pos_err {m_ref['pos_error_m']:.6f}  speed {m_ref['terminal_speed_mps']:.6f}")
    print(f"batched w0   : loss {L[0]:.9f}  pos_err {pe[0]:.6f}  speed {sp[0]:.6f}")
    print(f"batched w2 (same params as w0): loss {L[2]:.9f};  w1 (+0.3): loss {L[1]:.6f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    if a.validate:
        _validate(a.cpu)
