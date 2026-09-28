"""Generate NeRD-style datasets for the Helhest Junior on flat ground or on a shared
heightfield terrain (--terrain-seed), with hard and smoothed one-step targets.

Phase 1 (trajectories, NeRD generate/trajectory_sampler.py; --command-mode drive and
--settle-steps give keyboard-like driving that starts after the robot has landed):
  - Random initial states: x, y, yaw uniform; small roll and pitch; a
    clearance above the ground (small drops); random base and wheel
    velocities.
  - Wheel TARGET velocities drawn fresh every step, uniform in +-v_max;
    drive gains drawn per trajectory (log-uniform).
  - Trajectories with NaN or |x| > 1e5 are dropped, as in NeRD.
Phase 2 (smoothed labels): for every transition (s_t, u_t), K copies of
  s_t with joint-consistent velocity noise (base angular, base linear, wheel
  spin; Gaussian with sd = scale * (sigma_omega, sigma_v, sigma_rate)) take one
  step with u_t. The label is the mean over the copies of the relative target
  w.r.t. the NOMINAL s_t (with its sd). With zero noise a copy equals the
  nominal state exactly, so hard and smoothed targets share the start.

The engine is Markov (no warm start) and uses fixed iteration counts (worlds
independent); see robot.engine_config.

HDF5 (group "data", time-major (T, N, ...) like NeRD):
  body_q (T,N,4,7), body_qd (T,N,4,6), next_body_q, next_body_qd (raw, pre/post step)
  states, next_states (T,N,19) generalized; controls (T,N,3) wheel targets;
  gains (T,N,3); target_hard (T,N,19);
  target_smooth (S,T,N,19), target_smooth_sd (S,T,N,19), one per noise scale;
  target_single (S,T,N,19): ONE noisy copy per transition (for training on
  noisy samples, where the network does the averaging).
  attrs: the config (json), slot definition, sigma scales.
  terrain (if any): terrain_H (nrow, ncol) dataset; attrs terrain_origin, terrain_cell, terrain_config.

    PYTHONPATH=src python generate.py --out data/flat_dt0.02_train.h5 --num-trajectories 1024 --seed 0
"""
import argparse
import dataclasses
import json
import math
import pathlib
import sys
import time
from dataclasses import dataclass

import h5py
import numpy as np
import torch
import warp as wp

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import representation as R  # noqa: E402
import robot  # noqa: E402
import terrain as TR  # noqa: E402


@dataclass
class GenConfig:
    num_trajectories: int = 256
    traj_len: int = 100
    dt: float = 0.02
    batch_worlds: int = 256          # trajectories simulated in parallel
    label_batch_worlds: int = 2048   # worlds per smoothing step (= samples x k_copies)
    k_copies: int = 32
    single_sample: bool = True       # also store one noisy copy per transition (K = 1) per scale
    sigma_scales: tuple = (0.5, 1.0, 2.0)
    sigma_omega: float = 0.1         # rad/s, base angular velocity
    sigma_v: float = 0.1             # m/s, base COM velocity
    sigma_rate: float = 1.0          # rad/s, wheel spin
    target_vel_max: float = 8.0      # rad/s wheel targets (~2.8 m/s at r = 0.35)
    gain_range: tuple = (100.0, 1000.0)
    xy_range: float = 2.0
    tilt_max: float = 0.3            # rad, roll and pitch
    clearance_max: float = 0.3       # m, lowest point above the ground
    lin_vel_max: float = 1.0
    ang_vel_max: float = 1.0
    wheel_rate_max: float = 8.0
    terrain_seed: int = -1           # -1: flat ground; else terrain.generate(TerrainConfig(seed=...))
    terrain_extent: float = 30.0     # terrain side length [m]; keep xy_range + travel inside half of it
    # wheel commands: "iid" = a fresh uniform target every step (NeRD); "drive" = keyboard-like
    command_mode: str = "iid"
    settle_steps: int = 0            # unrecorded zero-command steps before recording (the robot lands)
    hold_range: tuple = (0.5, 3.0)   # drive: seconds a (forward, turn) command is held
    forward_max: float = 8.0         # drive: rad/s
    turn_max: float = 5.0            # drive: rad/s, differential
    accel_range: tuple = (5.0, 40.0) # drive: wheel ramp limit per trajectory, rad/s^2 (drive.py: 10)
    p_random_wheels: float = 0.2     # drive: share of segments with independent uniform wheel targets
    seed: int = 0


class Robot:
    """Constants of the robot as torch tensors (float64, on the given device)."""

    def __init__(self, model, device, terrain=None):
        self.terrain = None if terrain is None else terrain.tensors(device)
        self.axis = torch.tensor(robot.WHEEL_AXIS, device=device)
        self.offsets = torch.tensor(robot.wheel_offsets(model), device=device)
        self.com = torch.tensor(robot.body_com(model)[0], device=device)
        cs = robot.contact_slots(model)
        self.slots = (torch.tensor(cs.body, device=device), torch.tensor(cs.point0, device=device),
                      torch.tensor(cs.thickness, device=device))
        self.is_wheel = torch.tensor(np.array(cs.kind) == "wheel", device=device)
        self.wheel_half_width = float(np.abs(cs.point0[np.array(cs.kind) == "wheel"][:, 1]).max())


def lowest_point(rb: Robot, body_q):
    """Height of the lowest robot point above the ground: the exact cylinder bottom for
    the wheels, the corners for the chassis boxes. On a terrain the wheel bottoms are
    measured against the height under the wheel centre."""
    _, _, depth, _ = R.contact_features(body_q, *rb.slots, rb.terrain)
    boxes = depth[..., ~rb.is_wheel].min(-1).values
    q_w = body_q[..., 1:, 3:]
    a_z = R.quat_rotate(q_w, rb.axis.expand_as(q_w[..., :3]))[..., 2].abs()      # axle tilt vs ground normal
    radius = rb.slots[2][rb.is_wheel][0]
    wheels = body_q[..., 1:, 2] - radius * torch.sqrt((1 - a_z ** 2).clamp(min=0)) - rb.wheel_half_width * a_z
    if rb.terrain is not None:
        wheels = wheels - R.height_normal(rb.terrain, body_q[..., 1:, 0], body_q[..., 1:, 1])[0]
    return torch.minimum(boxes, wheels.min(-1).values)


def sample_initial(cfg: GenConfig, rb: Robot, n: int, gen: torch.Generator, device):
    """n random joint-consistent initial states as raw bodies."""
    u = lambda *shape: torch.rand(*shape, generator=gen, dtype=torch.float64).to(device)
    s = torch.zeros(n, R.STATE_DIM, dtype=torch.float64, device=device)
    s[:, :2] = (2 * u(n, 2) - 1) * cfg.xy_range
    yaw, roll, pitch = (2 * u(n) - 1) * math.pi, (2 * u(n) - 1) * cfg.tilt_max, (2 * u(n) - 1) * cfg.tilt_max
    ex, ey, ez = (torch.eye(3, dtype=torch.float64, device=device)[i] for i in range(3))
    q = R.quat_mul(R.axis_angle_quat(ez, yaw), R.quat_mul(R.axis_angle_quat(ey, pitch), R.axis_angle_quat(ex, roll)))
    s[:, 3:7] = q
    s[:, 7:10] = (2 * u(n, 3) - 1) * math.pi
    s[:, 10:13] = (2 * u(n, 3) - 1) * cfg.ang_vel_max
    s[:, 13:16] = (2 * u(n, 3) - 1) * cfg.lin_vel_max
    s[:, 16:19] = (2 * u(n, 3) - 1) * cfg.wheel_rate_max
    bq, _ = R.bodies_from_generalized(s, rb.offsets, rb.axis, rb.com)
    s[:, 2] += u(n) * cfg.clearance_max - lowest_point(rb, bq)          # set a random clearance
    return R.bodies_from_generalized(s, rb.offsets, rb.axis, rb.com)


class Stepper:
    """One engine step for a batch of worlds with per-world state, controls and gains."""

    def __init__(self, n_worlds, dt, terrain=None):
        self.model = robot.build_model(n_worlds, terrain=terrain)
        self.pipeline = robot.collision_pipeline(self.model)
        self.engine = robot.create_engine(self.model, 1)
        self.n, self.dt = n_worlds, dt
        self.dofs = self.model.joint_dof_count // n_worlds
        self.a, self.b, self.control = self.model.state(), self.model.state(), self.model.control()

    def set_gains(self, gains):
        ke = self.engine.ostrich_model.joint_target_ke.numpy()                  # (W, dofs) view of the model
        ke[:, robot.WHEEL_DOFS] = gains
        self.engine.ostrich_model.joint_target_ke.assign(ke)

    def step(self, body_q, body_qd, targets):
        """Tensors (W, 4, 7), (W, 4, 6), (W, 3) -> next raw bodies (float64 torch, same device)."""
        dev = body_q.device
        self.a.body_q.assign(body_q.reshape(-1, 7).float().cpu().numpy())
        self.a.body_qd.assign(body_qd.reshape(-1, 6).float().cpu().numpy())
        jtv = np.zeros((self.n, self.dofs), np.float32)
        jtv[:, robot.WHEEL_DOFS] = targets.float().cpu().numpy()
        self.control.joint_target_vel.assign(jtv.reshape(self.control.joint_target_vel.shape))
        self.engine.step(self.a, self.b, self.control, self.model.collide(self.a, collision_pipeline=self.pipeline), self.dt)
        wp.synchronize()
        return (torch.tensor(self.b.body_q.numpy(), dtype=torch.float64, device=dev).reshape(self.n, 4, 7),
                torch.tensor(self.b.body_qd.numpy(), dtype=torch.float64, device=dev).reshape(self.n, 4, 6))


class DriveCommands:
    """Keyboard-like wheel targets for W trajectories: a (forward f, turn t) command, held
    for a random time, becomes wheel targets (f - t, f + t, f) as in drive.py (left, right,
    rear), then ramps there at a per-trajectory rate limit (decelerating twice as fast, as
    in drive.py). Segments draw straight runs, turns in place, stops, mixed commands, or
    (p_random_wheels) independent uniform wheel targets."""

    def __init__(self, cfg: GenConfig, W: int, gen: torch.Generator):
        self.cfg, self.W, self.gen = cfg, W, gen
        self.cmd = torch.zeros(W, 3, dtype=torch.float64)
        self.target = torch.zeros(W, 3, dtype=torch.float64)
        self.left = torch.zeros(W, dtype=torch.long)
        lo, hi = cfg.accel_range
        self.accel = lo + (hi - lo) * self._u(W)

    def _u(self, *shape):
        return torch.rand(*shape, generator=self.gen, dtype=torch.float64)

    def _resample(self, idx):
        c, n = self.cfg, len(idx)
        f = (2 * self._u(n) - 1) * c.forward_max
        t = (2 * self._u(n) - 1) * c.turn_max
        kind = self._u(n)                      # 0.25 straight, 0.15 turn in place, 0.1 stop, rest mixed
        t = torch.where(kind < 0.25, torch.zeros_like(t), t)
        f = torch.where((kind >= 0.25) & (kind < 0.5), torch.zeros_like(f), f)
        t = torch.where((kind >= 0.4) & (kind < 0.5), torch.zeros_like(t), t)
        target = torch.stack([f - t, f + t, f], -1)
        rand = self._u(n) < c.p_random_wheels
        target[rand] = (2 * self._u(int(rand.sum()), 3) - 1) * c.target_vel_max
        self.target[idx] = target.clamp(-c.target_vel_max, c.target_vel_max)
        h0, h1 = c.hold_range
        self.left[idx] = torch.round((h0 + (h1 - h0) * self._u(n)) / c.dt).long().clamp(min=1)

    def step(self):
        due = torch.nonzero(self.left <= 0).flatten()
        if len(due):
            self._resample(due)
        self.left -= 1
        up = self.target.abs() >= self.cmd.abs()
        limit = (self.accel * self.cfg.dt).unsqueeze(-1) * torch.where(up, 1.0, 2.0)
        self.cmd = self.cmd + (self.target - self.cmd).clamp(-limit, limit)
        return self.cmd.clone()


def terrain_config(cfg: GenConfig):
    return TR.TerrainConfig(seed=cfg.terrain_seed, extent=cfg.terrain_extent)


def make_terrain(cfg: GenConfig):
    return None if cfg.terrain_seed < 0 else TR.generate(terrain_config(cfg))


def simulate_trajectories(cfg: GenConfig, gen: torch.Generator, log=print):
    """Phase 1. Returns (data dict of (T, N, ...) tensors, Robot, the trajectory Stepper)."""
    device = torch.device("cpu")      # bookkeeping on CPU; the simulator runs on warp's default device
    terrain = make_terrain(cfg)
    traj = Stepper(cfg.batch_worlds, cfg.dt, terrain)
    rb = Robot(traj.model, device, terrain)
    T, W = cfg.traj_len, cfg.batch_worlds
    keep = {k: [] for k in ("body_q", "body_qd", "next_body_q", "next_body_qd", "controls", "gains")}
    n_done, n_drop, t0 = 0, 0, time.perf_counter()
    while n_done < cfg.num_trajectories:
        bq, bqd = sample_initial(cfg, rb, W, gen, device)
        lo, hi = np.log(cfg.gain_range[0]), np.log(cfg.gain_range[1])
        gains = torch.exp(lo + (hi - lo) * torch.rand(W, 1, generator=gen, dtype=torch.float64)).expand(W, 3).clone()
        traj.set_gains(gains.numpy())
        for _ in range(cfg.settle_steps):
            bq, bqd = traj.step(bq, bqd, torch.zeros(W, 3, dtype=torch.float64))
        commands = DriveCommands(cfg, W, gen) if cfg.command_mode == "drive" else None
        rec = {k: [] for k in keep}
        for t in range(T):
            if commands is None:
                u = (2 * torch.rand(W, 3, generator=gen, dtype=torch.float64) - 1) * cfg.target_vel_max
            else:
                u = commands.step()
            nbq, nbqd = traj.step(bq, bqd, u)
            for k, v in zip(rec, (bq, bqd, nbq, nbqd, u, gains)):
                rec[k].append(v)
            bq, bqd = nbq, nbqd
        rec = {k: torch.stack(v) for k, v in rec.items()}                         # (T, W, ...)
        ok = torch.isfinite(rec["next_body_q"]).flatten(2).all(-1).all(0) & \
            torch.isfinite(rec["next_body_qd"]).flatten(2).all(-1).all(0) & \
            (rec["next_body_q"][..., :3].abs().flatten(2).amax(-1).amax(0) < 1e5)
        take = min(int(ok.sum()), cfg.num_trajectories - n_done)
        idx = torch.nonzero(ok).flatten()[:take]
        for k in keep:
            keep[k].append(rec[k][:, idx])
        n_done += take
        n_drop += int((~ok).sum())
        log(f"  trajectories {n_done}/{cfg.num_trajectories} (dropped {n_drop}), {time.perf_counter() - t0:.0f}s")
    return {k: torch.cat(v, 1) for k, v in keep.items()}, rb, traj


def smooth_labels(flat: dict, s_flat, rb: Robot, stepper: "Stepper", K: int, scales, sd_base, gen, log=print):
    """Phase 2 for M transitions (flat dict of (M, ...) raw tensors, s_flat (M, 19) nominal states).
    stepper must have a multiple of K worlds. Returns mean and sd (len(scales), M, PRED_DIM)."""
    M = len(s_flat)
    per_batch = stepper.n // K
    smooth = torch.zeros(len(scales), M, R.PRED_DIM, dtype=torch.float64)
    smooth_sd = torch.zeros_like(smooth)
    t1 = time.perf_counter()
    for si, scale in enumerate(scales):
        for i0 in range(0, M, per_batch):
            i1 = min(i0 + per_batch, M)
            n = i1 - i0
            idx = torch.arange(i0, i1).repeat_interleave(K)
            idx = torch.cat([idx, idx[-1:].expand(per_batch * K - len(idx))])                 # pad the last chunk
            noise = torch.randn(len(idx), 9, generator=gen, dtype=torch.float64) * sd_base * scale
            bq, bqd = flat["body_q"][idx], flat["body_qd"][idx]
            bqd = R.perturb_body_velocities(bq, bqd, noise[:, 0:3], noise[:, 3:6], noise[:, 6:9], rb.axis, rb.com)
            stepper.set_gains(flat["gains"][idx].numpy())
            nbq, nbqd = stepper.step(bq, bqd, flat["controls"][idx])
            pred = R.state_to_prediction(s_flat[idx], R.generalized_state(nbq, nbqd, rb.axis))[: n * K].reshape(n, K, -1)
            smooth[si, i0:i1] = pred.mean(1)
            smooth_sd[si, i0:i1] = pred.std(1) if K > 1 else 0.0
        log(f"  smoothed labels, scale {scale}: done, {time.perf_counter() - t1:.0f}s")
    return smooth, smooth_sd


def generate(cfg: GenConfig, out_path: pathlib.Path, log=print):
    gen = torch.Generator().manual_seed(cfg.seed)
    data, rb, traj = simulate_trajectories(cfg, gen, log)
    T, N = data["body_q"].shape[:2]
    states = R.generalized_state(data["body_q"], data["body_qd"], rb.axis)
    next_states = R.generalized_state(data["next_body_q"], data["next_body_qd"], rb.axis)
    target_hard = R.state_to_prediction(states, next_states)
    K = cfg.k_copies                 # 0: hard labels only (plus the single noisy copy)
    terrain = make_terrain(cfg)
    flat = {k: v.reshape(T * N, *v.shape[2:]) for k, v in data.items()}
    sd_base = torch.tensor([cfg.sigma_omega] * 3 + [cfg.sigma_v] * 3 + [cfg.sigma_rate] * 3, dtype=torch.float64)
    smooth = None
    if K > 0:
        lab = Stepper((cfg.label_batch_worlds // K) * K, cfg.dt, terrain)
        smooth, smooth_sd = smooth_labels(flat, states.reshape(T * N, -1), rb, lab, K, cfg.sigma_scales, sd_base, gen, log)
    single = None
    if cfg.single_sample:
        single, _ = smooth_labels(flat, states.reshape(T * N, -1), rb, Stepper(cfg.label_batch_worlds, cfg.dt, terrain), 1,
                                  cfg.sigma_scales, sd_base, gen, log)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cs = robot.contact_slots(traj.model)
    with h5py.File(out_path, "w") as f:
        g = f.create_group("data")
        for k, v in data.items():
            g.create_dataset(k, data=v.numpy().astype(np.float32))
        g.create_dataset("states", data=states.numpy())
        g.create_dataset("next_states", data=next_states.numpy())
        g.create_dataset("target_hard", data=target_hard.numpy())
        if smooth is not None:
            g.create_dataset("target_smooth", data=smooth.reshape(len(cfg.sigma_scales), T, N, -1).numpy())
            g.create_dataset("target_smooth_sd", data=smooth_sd.reshape(len(cfg.sigma_scales), T, N, -1).numpy())
        if single is not None:
            g.create_dataset("target_single", data=single.reshape(len(cfg.sigma_scales), T, N, -1).numpy())
        g.attrs["config"] = json.dumps(dataclasses.asdict(cfg))
        g.attrs["sigma_scales"] = np.array(cfg.sigma_scales)
        g.attrs["slot_body"], g.attrs["slot_point0"], g.attrs["slot_thickness"] = cs.body, cs.point0, cs.thickness
        g.attrs["slot_kind"] = json.dumps(cs.kind)
        g.attrs["wheel_offsets"], g.attrs["chassis_com"] = robot.wheel_offsets(traj.model), robot.body_com(traj.model)[0]
        g.attrs["total_trajectories"], g.attrs["total_transitions"] = N, N * T
        if terrain is not None:
            g.create_dataset("terrain_H", data=terrain.H)
            g.attrs["terrain_origin"], g.attrs["terrain_cell"] = (terrain.x0, terrain.y0), terrain.cell
            g.attrs["terrain_config"] = json.dumps(dataclasses.asdict(terrain_config(cfg)))
    log(f"wrote {out_path}: {N} trajectories x {T} steps")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    for fld in dataclasses.fields(GenConfig):
        if isinstance(fld.default, bool):
            continue
        if fld.type in (int, float) or isinstance(fld.default, (int, float)):
            ap.add_argument("--" + fld.name.replace("_", "-"), type=type(fld.default), default=fld.default)
    ap.add_argument("--sigma-scales", type=float, nargs="+", default=list(GenConfig.sigma_scales))
    ap.add_argument("--command-mode", choices=["iid", "drive"], default=GenConfig.command_mode)
    ap.add_argument("--no-single", action="store_true", help="skip the single-noisy-copy labels")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    if a.cpu:
        wp.set_device("cpu")
    cfg = GenConfig(**{k: getattr(a, k) for k in (f.name for f in dataclasses.fields(GenConfig)) if hasattr(a, k)})
    cfg = dataclasses.replace(cfg, sigma_scales=tuple(a.sigma_scales), single_sample=not a.no_single)
    generate(cfg, pathlib.Path(a.out))
