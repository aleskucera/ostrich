"""All trials in one batch: W worlds of the box-obstacle scene, each with its
own start pose, target and spline parameters, forward only. On CUDA the whole
rollout is captured once as a graph and replayed (no per-step host syncs).

Each world's initial body poses come from a single-world builder placed at
that world's start, so a world is bit-identical to BatchedBox for the same
trial (checked by --validate on CPU). Fixed solver iteration counts keep the
worlds independent of each other (see batched.task_configs).
"""
import argparse
import pathlib
import sys

import numpy as np
import warp as wp

if "--cpu" in sys.argv:
    wp.set_device("cpu")
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import batched as B  # noqa: E402
import newton  # noqa: E402
from ostrich import LoggingConfig  # noqa: E402
from ostrich.core.model_builder import OstrichModelBuilder  # noqa: E402

box2 = B.box2


def _robot(builder, ic):
    q = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(ic["yaw"]))
    box2.create_helhest_junior_model(
        builder, xform=wp.transform(wp.vec3(float(ic["xy"][0]), float(ic["xy"][1]), 0.5), q),
        control_mode="velocity", k_p=250.0, k_d=0.0, friction_left_right=0.8, friction_rear=1.2, mu_rolling=0.7)


def _scene(builder, ic):
    builder.rigid_gap = 0.2
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.8, ke=150.0, kd=150.0, kf=500.0)
    builder.add_ground_plane(cfg=cfg)
    builder.add_shape_box(body=-1, xform=wp.transform(wp.vec3(*B.BOX_CENTER), wp.quat_identity()),
                          hx=B.BOX_HALF_EXTENTS[0], hy=B.BOX_HALF_EXTENTS[1], hz=B.BOX_HALF_EXTENTS[2], cfg=cfg)
    _robot(builder, ic)


class MultiBox:
    def __init__(self, ics, targets, horizon=6.0, dt=0.08, K=10, weights=B.WEIGHTS, terminal_tail_frac=0.10):
        """ics, targets: one dict per world ({"xy": [x, y], "yaw": a})."""
        self.W, self.dt, self.K, self.weights = len(ics), dt, K, weights
        self.T = int(round(horizon / dt))
        self.tail_frac = terminal_tail_frac
        _, _, ec = B.task_configs(horizon, dt, fixed_iters=True)
        template = OstrichModelBuilder()
        _scene(template, ics[0])
        self.model = template.finalize_replicated(num_worlds=self.W)
        self.bpw = self.model.body_count // self.W
        self.dofs = self.model.joint_dof_count // self.W
        # exact per-world initial body poses from a single-world builder at that start
        # (one builder per distinct start: each loads meshes and takes ~1 s)
        q0 = np.zeros((self.W * self.bpw, 7), np.float32)
        cache = {}
        for w, ic in enumerate(ics):
            key = (float(ic["xy"][0]), float(ic["xy"][1]), float(ic["yaw"]))
            if key not in cache:
                b = OstrichModelBuilder()
                _robot(b, ic)
                cache[key] = np.array([list(t) for t in b.body_q], np.float32)
            q0[w * self.bpw:(w + 1) * self.bpw] = cache[key]
        self.q0 = q0
        self.engine = ec.create_engine(self.model, sim_steps=self.T, logging_config=LoggingConfig(),
                                       differentiable_simulation=False)
        self.pipeline = newton.CollisionPipeline(self.model, requires_grad=False)
        self.states = [self.model.state() for _ in range(self.T + 1)]
        self.controls = [self.model.control() for _ in range(self.T)]
        self.states[0].body_q.assign(q0)
        self.contacts = self.model.collide(self.states[0])
        W_interp, _ = box2.make_interp_matrix(self.T, K)
        self.Wi = W_interp
        self.target_xy = np.array([t["xy"] for t in targets], np.float64)
        self.target_yaw = np.array([t["yaw"] for t in targets], np.float64)
        ic_xy = np.array([ic["xy"] for ic in ics], np.float64)
        t_norm = np.arange(self.T + 1) / self.T
        self.ref = ic_xy[None] + t_norm[:, None, None] * (self.target_xy - ic_xy)[None]     # (T+1, W, 2)
        self.graph = None

    def _forward(self):
        for i in range(self.T):
            self.pipeline.collide(self.states[i], self.contacts)
            self.engine.step(self.states[i], self.states[i + 1], self.controls[i], self.contacts, self.dt)

    def rollout(self, params, ic_offsets=None):
        """params (W, K, 3); ic_offsets (W, 2) optional extra xy shift per world.
        Returns chassis poses (T+1, W, 7) and wheel targets (T, W, 3), float64."""
        u = np.einsum("tk,wkd->twd", self.Wi, params).astype(np.float32)
        q = self.q0.copy()
        if ic_offsets is not None:
            q[:, :2] += np.repeat(np.asarray(ic_offsets, np.float32), self.bpw, axis=0)
        self.states[0].body_q.assign(q)
        self.states[0].body_qd.zero_()
        jtv = np.zeros((self.W, self.dofs), np.float32)
        for t in range(self.T):
            jtv[:, B.WHEELS] = u[t]
            self.controls[t].joint_target_vel.assign(jtv.reshape(self.controls[t].joint_target_vel.shape))
        if self.model.device.is_cuda:
            if self.graph is None:
                with wp.ScopedCapture() as cap:
                    self._forward()
                self.graph = cap.graph
            wp.capture_launch(self.graph)
        else:
            self._forward()
        wp.synchronize()
        poses = np.array([s.body_q.numpy()[::self.bpw] for s in self.states], np.float64)
        return poses, u.astype(np.float64)

    def loss(self, poses, u):
        """Per-world task loss (HelhestJuniorBoxFinalPoseOptimizer.compute_loss), per-world targets."""
        w = self.weights
        Ts = poses.shape[0]
        xy = poses[:, :, :2]
        L = w["track"] / Ts * np.sum(np.sum((xy - self.ref) ** 2, -1), 0)
        L += w["pos"] * np.sum((xy[-1] - self.target_xy) ** 2, -1)
        qx, qy, qz, qw = (poses[-1, :, i] for i in range(3, 7))
        yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        L += w["yaw"] * (1 - np.cos(yaw - self.target_yaw))
        tail = max(2, int(round(Ts * self.tail_frac)))
        start = Ts - 1 - tail
        v = (xy[start + 1:Ts] - xy[start:Ts - 1]) / self.dt
        L += w["vel"] / tail * np.sum(np.sum(v ** 2, -1), 0)
        L += w["smooth"] / (self.T - 1) * np.sum(np.sum(np.diff(u, axis=0) ** 2, -1), 0)
        L += w["reg"] / self.T * np.sum(np.sum(u ** 2, -1), 0)
        return L

    def metrics(self, poses):
        T = self.T
        pT, pT1 = poses[T - 1], poses[T - 2]
        pos_err = np.linalg.norm(pT[:, :2] - self.target_xy, axis=-1)
        speed = np.linalg.norm((pT[:, :2] - pT1[:, :2]) / self.dt, axis=-1)
        return pos_err, speed, (pos_err < 0.2) & (speed < 0.3)


def _validate():
    """CPU: every world must be bit-identical to BatchedBox for its trial."""
    import run_compare as rc
    rng = np.random.default_rng(3)
    trials = [rc.trial_task(k) for k in (0, 5)]
    ics, targets, P = [], [], []
    for ic, target, p0 in trials:
        for j in range(3):
            ics.append(ic); targets.append(target); P.append(p0 + (0 if j == 0 else rng.standard_normal(p0.shape) * 0.1))
    mb = MultiBox(ics, targets)
    Lm = mb.loss(*mb.rollout(np.array(P)))
    for n, (ic, target, _) in enumerate(trials):
        bb = B.BatchedBox(3, ic, target, fixed_iters=True)
        Lb = bb.loss(*bb.rollout(np.array(P[3 * n:3 * n + 3])))
        print(f"trial {n}: multi {np.round(Lm[3 * n:3 * n + 3], 9)}  single-trial {np.round(Lb, 9)}  "
              f"identical: {np.array_equal(Lm[3 * n:3 * n + 3], Lb)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    if ap.parse_args().validate:
        _validate()
