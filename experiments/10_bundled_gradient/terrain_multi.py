"""Terrain traversal (experiments/5_terrain_traversal, paper-batch settings)
for the bundled-gradient comparison.

make_task(seed): the original TerrainTraversalOptimizer, settled, with its
target episode run -- the reference simulator for the hard arm and the source
of the start state and target trajectory for every arm.
MultiTerrain: N worlds on the same (global) terrain mesh, forward only, CUDA
graph, per-world loss identical to TerrainTraversalOptimizer.compute_loss.
All engines use fixed solver iteration counts (worlds independent).

    python terrain_multi.py validate [--cpu]   # world 0 == original sim loss
    python terrain_multi.py noise              # GPU noise vs zeroth-order signal
"""
import dataclasses
import pathlib
import sys
import time
import types

import numpy as np
import warp as wp

if "--cpu" in sys.argv:
    wp.set_device("cpu")
HERE = pathlib.Path(__file__).resolve().parent
TT_DIR = HERE.parent / "5_terrain_traversal"
sys.path.insert(0, str(TT_DIR))
import optimize as TT  # noqa: E402
import newton  # noqa: E402
from ostrich import (ComplianceConfig, ContactsConfig, LinearSolverConfig, LinesearchConfig,  # noqa: E402
                     LoggingConfig, NewtonRaphsonConfig, OstrichEngineConfig, RenderingConfig, SimulationConfig)
from ostrich.core.model_builder import OstrichModelBuilder  # noqa: E402
from ostrich.simulation.sim_config import SyncMode  # noqa: E402

TASK = dict(duration=10.0, dt=0.08, K=10, perturb_sigma=1.5, curvature=3.0, roughness=2.0, terrain_freq=1.5,
            lr=0.1, lr_min_ratio=0.1)
WHEELS = slice(TT.WHEEL_DOF_OFFSET, TT.WHEEL_DOF_OFFSET + TT.NUM_WHEEL_DOFS)


def engine_config():
    """optimize.run_single's config, with fixed iteration counts (atol/tol 0)."""
    return OstrichEngineConfig(
        nr=NewtonRaphsonConfig(max_iters=14, backtrack_min_iter=10, atol=0.0),
        linear=LinearSolverConfig(max_iters=16, tol=0.0, atol=0.0, regularization=1e-6),
        compliance=ComplianceConfig(joint=6e-8, contact=1e-6, friction=1e-6),
        linesearch=LinesearchConfig(enabled=False),
        contacts=ContactsConfig(max_per_world=256))


def make_task(seed, iterations=100):
    """Settled original optimizer with target episode done and init params applied."""
    target_spline, init_spline = TT.generate_splines(seed, K=TASK["K"], sigma=TASK["perturb_sigma"],
                                                     wildness=TASK["curvature"])
    sim_config = SimulationConfig(duration_seconds=TASK["duration"], target_timestep_seconds=TASK["dt"], num_worlds=1,
                                  sync_mode=SyncMode.ALIGN_FPS_TO_DT,
                                  use_cuda_graph=wp.get_device().is_cuda)
    rc = RenderingConfig(vis_type="null", target_fps=30, usd_file=None, start_paused=False)
    sim = TT.TerrainTraversalOptimizer(sim_config, rc, engine_config(), LoggingConfig(), num_control_points=TASK["K"],
                                       target_spline=target_spline, init_spline=init_spline, terrain_seed=seed,
                                       roughness=TASK["roughness"], terrain_freq=TASK["terrain_freq"], lr=TASK["lr"],
                                       lr_min_ratio=TASK["lr_min_ratio"], check_grad=False, visualize=False)
    # train() preamble
    sim._settle()
    newton.eval_fk(sim.model, sim.model.joint_q, sim.model.joint_qd, sim.states[0])
    newton.eval_fk(sim.model, sim.model.joint_q, sim.model.joint_qd, sim.target_states[0])
    T = sim.clock.total_sim_steps
    sim.W, sim.W_col_sums = TT.make_interp_matrix(T, sim.K)
    sim._apply_spline_to_controls(sim._target_spline, sim.target_controls, T)
    sim.run_target_episode()
    sim.spline_params = sim._init_spline.copy().astype(np.float64)
    sim._apply_params(sim.spline_params)
    return sim


def hard_loss_grad(sim, params):
    sim.spline_params = params.copy()
    sim._apply_params(params)
    sim.diff_step()
    wp.synchronize()
    loss = float(sim.loss.numpy()[0])
    gv = sim.trajectory.joint_target_vel.grad.numpy()[:, 0, WHEELS]
    g = sim._contract(gv).copy()
    poses = sim.trajectory.body_pose.numpy()[:, 0, 0, :3]
    targets = sim.trajectory.target_body_pose.numpy()[:, 0, 0, :3]
    rmse = float(np.sqrt(np.mean(np.sum((poses - targets) ** 2, -1))))
    sim.trajectory.joint_target_vel.grad.zero_()
    sim.tape.zero()
    sim.loss.zero_()
    return loss, g, rmse


class MultiTerrain:
    def __init__(self, seed, n_worlds, task_sim):
        self.N, self.dt, self.K = n_worlds, task_sim.clock.dt, task_sim.K
        self.T = task_sim.clock.total_sim_steps
        fake = types.SimpleNamespace(builder=OstrichModelBuilder(), _terrain_seed=seed,
                                     _roughness=TASK["roughness"], _terrain_freq=TASK["terrain_freq"],
                                     simulation_config=types.SimpleNamespace(num_worlds=n_worlds))
        self.model = TT.TerrainTraversalOptimizer.build_model(fake)
        self.bpw = self.model.body_count // n_worlds
        self.dofs = self.model.joint_dof_count // n_worlds
        self.engine = engine_config().create_engine(self.model, sim_steps=self.T, logging_config=LoggingConfig(),
                                                    differentiable_simulation=False)
        self.pipeline = newton.CollisionPipeline(self.model, requires_grad=False)
        self.states = [self.model.state() for _ in range(self.T + 1)]
        self.controls = [self.model.control() for _ in range(self.T)]
        self.q0 = np.tile(task_sim.states[0].body_q.numpy(), (n_worlds, 1))
        self.qd0 = np.tile(task_sim.states[0].body_qd.numpy(), (n_worlds, 1))
        self.states[0].body_q.assign(self.q0)
        self.contacts = self.model.collide(self.states[0])
        self.Wi = task_sim.W
        self.target = task_sim.trajectory.target_body_pose.numpy()[:, 0, 0].astype(np.float64)   # (T+1, 7)
        self.w_traj, self.w_yaw, self.w_reg = task_sim.trajectory_weight, task_sim.yaw_weight, task_sim.regularization_weight
        self.graph = None

    def _forward(self):
        for i in range(self.T):
            self.pipeline.collide(self.states[i], self.contacts)
            self.engine.step(self.states[i], self.states[i + 1], self.controls[i], self.contacts, self.dt)

    def rollout(self, params):
        """params (N, K, 3) -> chassis poses (T+1, N, 7), wheel targets (T, N, 3)."""
        u = np.einsum("tk,nkd->tnd", self.Wi, params).astype(np.float32)
        self.states[0].body_q.assign(self.q0)
        self.states[0].body_qd.assign(self.qd0)
        jtv = np.zeros((self.N, self.dofs), np.float32)
        for t in range(self.T):
            jtv[:, WHEELS] = u[t]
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

    @staticmethod
    def _fwd(q):
        x, y, z, w = (q[..., i] for i in range(4))
        # rotate (1, 0, 0) by quaternion (x, y, z, w)
        return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], -1)

    def step_losses(self, poses, u):
        """Per-timestep loss terms, shape (T+1, N): state term t (position +
        heading at state t) plus the regularizer of control t-1 (control t-1
        first affects state t). Sums over t to loss_rmse's loss."""
        Ts = poses.shape[0]
        d = poses[:, :, :3] - self.target[:, None, :3]
        lt = self.w_traj / Ts * np.sum(d ** 2, -1)
        dot = np.sum(self._fwd(poses[:, :, 3:7]) * self._fwd(self.target[:, None, 3:7]), -1)
        lt += self.w_yaw / Ts * (1 - dot ** 2)
        lt[1:] += self.w_reg / Ts * np.sum(u ** 2, -1)
        return lt

    def loss_rmse(self, poses, u):
        """Per-world loss (compute_loss: 3D position + heading + reg) and 3D RMSE."""
        Ts = poses.shape[0]
        d = poses[:, :, :3] - self.target[:, None, :3]
        sq = np.sum(d ** 2, -1)                                   # (Ts, N)
        L = self.w_traj / Ts * sq.sum(0)
        dot = np.sum(self._fwd(poses[:, :, 3:7]) * self._fwd(self.target[:, None, 3:7]), -1)
        L += self.w_yaw / Ts * np.sum(1 - dot ** 2, 0)
        L += self.w_reg / Ts * np.sum(np.sum(u ** 2, -1), 0)
        return L, np.sqrt(sq.mean(0))


def _validate():
    sim = make_task(0)
    theta = sim.spline_params.copy()
    loss, _, rmse = hard_loss_grad(sim, theta)
    mt = MultiTerrain(0, 3, sim)
    rng = np.random.default_rng(0)
    L, R = mt.loss_rmse(*mt.rollout(np.stack([theta, theta + rng.standard_normal(theta.shape) * 0.3, theta])))
    print(f"original sim: loss {loss:.9f} rmse {rmse:.6f}")
    print(f"multi w0    : loss {L[0]:.9f} rmse {R[0]:.6f}   w2 (same params): loss {L[2]:.9f}   w1 (+noise): {L[1]:.6f}")


def _noise():
    sim = make_task(0)
    theta = sim.spline_params.copy()
    N = 32
    mt = MultiTerrain(0, N, sim)
    rng = np.random.default_rng(0)
    t0 = time.perf_counter()
    Ls, _ = mt.loss_rmse(*mt.rollout(np.stack([theta] * N)))
    t1 = time.perf_counter()
    Ls2, _ = mt.loss_rmse(*mt.rollout(np.stack([theta] * N)))
    t2 = time.perf_counter()
    noise = Ls.std()
    print(f"batch of {N}: first rollout (with capture) {t1 - t0:.1f}s, replay {t2 - t1:.1f}s; loss at theta {Ls.mean():.4f}")
    print(f"identical worlds: sd {noise:.2e}; across two replays: world0 {Ls[0]:.6f} vs {Ls2[0]:.6f}")
    for sigma in [0.1, 0.3, 1.0]:
        w = rng.standard_normal((N // 2, *theta.shape)) * sigma
        L, _ = mt.loss_rmse(*mt.rollout(np.concatenate([theta + w, theta - w])))
        diffs = L[:N // 2] - L[N // 2:]
        print(f"sigma={sigma}: signal sd {diffs.std():.2e}, signal/noise {diffs.std() / max(noise * 1.414, 1e-12):.1f}")


if __name__ == "__main__":
    {"validate": _validate, "noise": _noise}[sys.argv[1]]()
