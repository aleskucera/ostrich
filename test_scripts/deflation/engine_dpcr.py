"""In-engine DPCR experiments: the engine analogues of Figures 2, 3 and 4.

Everything runs through the engine's own solver (linear.deflation in
OstrichEngineConfig), on the scenes of engine_scenes.py. Variants:

    Jacobi PCR                  the engine today
    DPCR, explicit|triangular   joint/control rows eliminated, Jacobi on diag(A_F); E⁻¹
                                applied as a dense matrix or by triangular solves with the
                                Cholesky factor (linear.deflation_einv)
    DPCR + 8 rows, ...          also the 8 contact rows with the largest strength of connection
    DPCR + 8 rho rows, ...      the 8 contact rows with the largest raw rho = (A_rr - c_r)/c_r
    DPCR with rho-pivoted       joint/control rows, then contact rows by the rho-pivoted
      Cholesky                  Cholesky (linear.deflation="rho_pivoted", tau 1e2, <= 16 rows)

A triangular variant is reported as None where no triangular solve is available (e.g. on the CPU).

forward_budget   (Fig. 2)  production budget (cap 16): PCR iterations used per Newton solve
                           and per time step, share at the cap, relative residual
                           ‖b − A x‖/‖b‖ reached, Newton iterations per step. Newton solves
                           of the last 80% of steps.
forward_time     (Fig. 3)  GPU time per Newton iteration and per time step, at states sampled
                           along the rollout: the preconditioner phase (for DPCR: row
                           selection, A Z, Cholesky, L⁻¹ [, E⁻¹], diag(A_F)) and the PCR solve
                           from the engine's per-component profiler, counting only the Newton
                           iterations the production step runs, and the whole engine.step.
Both roll the scene out as production does (graph_rollout: one CUDA graph per step, Newton
loop in capture_while); the adjoint experiments keep the eager rollout (they save every step).
adjoint_errors   (Fig. 4)  relative error of trajectory gradients against the same backward
                           pass with dense float64 adjoint solves. Adjoint variants: Jacobi
                           PCR; DPCR (explicit / triangular E⁻¹), A_SS refactored at the saved
                           state or the forward factor reused (adjoint.reuse_deflation_factor).
adjoint_fd       (Fig. 4)  chain only: step-summed gradients against central finite
                           differences, tight forward pass.

Run (from the repo root), e.g.:
    PYTHONPATH=. .venv/bin/python test_scripts/deflation/engine_dpcr.py budget --scene terrain
    ... time --scene marv --worlds 64
    ... adjoint --scene chain
    ... fd
"""

import argparse
import dataclasses

import newton
import numpy as np
import warp as wp

from ostrich import LoggingConfig, OstrichEngineConfig
from ostrich.core.engine_config import (LinearSolverConfig, NewtonRaphsonConfig,
                                        ProfilingConfig)
from ostrich.profiling.engine_profiler import EngineProfiler
from ostrich.simulation.trajectory_buffer import TrajectoryBuffer
from test_scripts.deflation.adjoint_trajectory import dense_system
from test_scripts.deflation.engine_scenes import SCENES

VARIANTS = {
    "Jacobi PCR": LinearSolverConfig(),
    "DPCR, explicit": LinearSolverConfig(deflation="joint_control", deflation_einv="explicit"),
    "DPCR, triangular": LinearSolverConfig(deflation="joint_control", deflation_einv="triangular"),
    "DPCR + 8 rows, explicit": LinearSolverConfig(deflation="joint_control", deflation_strength_rows=8,
                                                  deflation_einv="explicit"),
    "DPCR + 8 rows, triangular": LinearSolverConfig(deflation="joint_control", deflation_strength_rows=8,
                                                    deflation_einv="triangular"),
    "DPCR + 8 rho rows, triangular": LinearSolverConfig(deflation="joint_control", deflation_strength_rows=8,
                                                        deflation_row_score="rho", deflation_einv="triangular"),
    "DPCR with rho-pivoted Cholesky": LinearSolverConfig(deflation="rho_pivoted", deflation_einv="triangular"),
}
TIGHT = dict(nr=NewtonRaphsonConfig(max_iters=20), tight_linear=dict(max_iters=200, tol=1e-8, atol=1e-8))
HELD_OUT = 0.2                     # drop the first 20% of steps (landing), as the study's held-out split
N_VEL_DRAWS = 4


def make_engine(model, scene, linear, differentiable=False, tight=False, profiling=ProfilingConfig()):
    kwargs = dict(linear=linear, profiling=profiling, **scene.engine_overrides)
    if tight:
        kwargs.update(nr=TIGHT["nr"], linear=dataclasses.replace(linear, **TIGHT["tight_linear"]))
    return OstrichEngineConfig(**kwargs).create_engine(
        model=model, sim_steps=scene.steps, logging_config=LoggingConfig(),
        differentiable_simulation=differentiable)


def make_engine_if_applicable(model, scene, linear, **kwargs):
    """make_engine, or None where the variant does not apply: triangular E⁻¹ needs a tile
    solve kernel (CUDA and libmathdx; in blocks from global memory for large k)."""
    try:
        return make_engine(model, scene, linear, **kwargs)
    except ValueError:
        if linear.deflation_einv != "triangular":
            raise
        return None


def set_targets(model, control, scene, step, offset=None, state=None):
    """Write the scene's targets for `step` (plus an optional per-DOF offset) into every world.
    scene.targets gives those of one world, (num_dofs,), or of each world, (num_worlds, num_dofs);
    with scene.feedback it also gets `state`, the state at the start of the step."""
    field = getattr(control, scene.control_field)
    args = (step, model.joint_dof_count // model.world_count)
    t = scene.targets(*args, state) if scene.feedback else scene.targets(*args)
    if offset is not None:
        t = t + offset
    t = np.broadcast_to(t, (model.world_count, t.shape[-1]))
    wp.copy(field, wp.array(t.reshape(field.shape), dtype=wp.float32, device=model.device))


def driver_for(model, scene):
    """Per-step poser of the scene's kinematic parts (MARV tracks); a no-op otherwise."""
    return scene.make_driver(model) if scene.make_driver is not None else (lambda step: None)


def rollout(model, engine, scene, buffer=None, offset=None, on_step=None):
    states = [model.state() for _ in range(scene.steps + 1)]
    newton.eval_fk(model, model.joint_q, model.joint_qd, states[0])
    control = model.control()
    drive = driver_for(model, scene)
    for i in range(scene.steps):
        drive(i)
        set_targets(model, control, scene, i, offset, state=states[i])
        states[i].clear_forces()
        engine.step(states[i], states[i + 1], control, model.collide(states[i]), scene.dt)
        if buffer is not None:
            buffer.save_step(i, engine.data, engine.ostrich_contacts)
        if on_step is not None:
            on_step(i)
    return states


@wp.kernel
def _max_count_kernel(count: wp.array(dtype=int), out_max: wp.array(dtype=int)):
    out_max[0] = wp.max(out_max[0], count[0])


class ContactOverflowCheck:
    """Tracks, inside the rollout graph, the fill of Newton's two contact buffers that all worlds
    share. When one is full, contacts are dropped (for the mesh contact reducer without a
    warning) and the bodies sink into the terrain, so `check` raises."""

    def __init__(self, model, contacts):
        reducer = getattr(model._collision_pipeline.narrow_phase, "global_contact_reducer", None)
        self.buffers = [("rigid contact", contacts.rigid_contact_count, contacts.rigid_contact_max, wp.zeros(1, dtype=int))]
        if reducer is not None:
            self.buffers.append(("mesh contact reducer", reducer.contact_count, reducer.capacity, wp.zeros(1, dtype=int)))

    def record(self):
        for _, count, _, out_max in self.buffers:
            wp.launch(_max_count_kernel, dim=1, inputs=[count, out_max])

    def check(self):
        for name, _, capacity, out_max in self.buffers:
            if (n := int(out_max.numpy()[0])) > capacity:
                raise RuntimeError(f"Newton's {name} buffer overflowed during the rollout ({n} > {capacity}): "
                                   "contacts were dropped. Give the model a larger CollisionPipeline.")


STATE_FIELDS = ("body_q", "body_qd", "joint_q", "joint_qd")      # BaseSimulator._copy_state


def graph_rollout(model, engine, scene, keep=(), after_step=None, step_ms=None):
    """The production loop (InteractiveSimulator with use_cuda_graph, steps_per_segment 1):
    clear_forces + collide + engine.step (Newton loop in capture_while, early exit) + copy of
    the new state into the current one, captured once as a CUDA graph and replayed once per
    step. The targets and kinematic poses are written between replays. `after_step()` is
    captured into the graph after engine.step. With a list `step_ms`, the GPU time of each
    step's engine.step (CUDA events in the graph) is appended to it. Returns {i: copy of the
    state at the start of step i} for i in `keep`."""
    cur, nxt = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, cur)
    control, drive = model.control(), driver_for(model, scene)
    contacts = model.collide(cur)                    # allocate the contact buffer outside the graph
    prof = engine.profiler                           # the per_component profiler would unroll
    engine.profiler = EngineProfiler("off", prof.n_iters, engine.device)   # max_iters, no early exit
    start, end = wp.Event(enable_timing=True), wp.Event(enable_timing=True)
    overflow = ContactOverflowCheck(model, contacts)
    with wp.ScopedCapture() as capture:
        cur.clear_forces()
        model.collide(cur, contacts)
        overflow.record()
        if step_ms is not None:
            wp.record_event(start)
        engine.step(cur, nxt, control, contacts, scene.dt)
        if step_ms is not None:
            wp.record_event(end)
        if after_step is not None:
            after_step()
        for f in STATE_FIELDS:
            wp.copy(getattr(cur, f), getattr(nxt, f))
    engine.profiler = prof
    kept = {}
    for i in range(scene.steps):
        if i in keep:
            kept[i] = model.state()
            for f in STATE_FIELDS:
                wp.copy(getattr(kept[i], f), getattr(cur, f))
        drive(i)
        set_targets(model, control, scene, i, state=cur)
        wp.capture_launch(capture.graph)
        if step_ms is not None:
            wp.synchronize_device()
            step_ms.append(wp.get_event_elapsed_time(start, end))
    overflow.check()
    return kept


# ---------------------------------------------------------------- Fig. 2: production budget

@wp.kernel
def _record_solve_kernel(iters: wp.array(dtype=int), r: wp.array2d(dtype=float), b: wp.array2d(dtype=float),
                         r_sq_history: wp.array2d(dtype=float), b_ref_sq: wp.array(dtype=float),
                         tol_sq: float, atol_sq: float, counters: wp.array(dtype=int),
                         out_iters: wp.array2d(dtype=int), out_world_iters: wp.array3d(dtype=int),
                         out_res: wp.array3d(dtype=float)):
    w = wp.tid()
    rr, bb = wp.float64(0.0), wp.float64(0.0)
    for i in range(r.shape[1]):
        rr += wp.float64(r[w, i]) * wp.float64(r[w, i])
        bb += wp.float64(b[w, i]) * wp.float64(b[w, i])
    # the first iteration at which this world passes PCR's own stopping test
    n = iters[0]
    target = wp.max(atol_sq, tol_sq * b_ref_sq[w])
    n_w = n
    for j in range(1, n):
        if r_sq_history[j, w] <= target:
            n_w = j
            break
    s, k = counters[0], counters[1]
    if s < out_res.shape[0] and k < out_res.shape[1]:
        out_res[s, k, w] = float(wp.sqrt(rr) / wp.max(wp.sqrt(bb), wp.float64(1e-30)))
        out_world_iters[s, k, w] = n_w
        if w == 0:
            out_iters[s, k] = n


@wp.kernel
def _next_solve_kernel(counters: wp.array(dtype=int)):
    counters[1] = counters[1] + 1


@wp.kernel
def _count_flag_kernel(flag: wp.array(dtype=int), valid: wp.array(dtype=int), total: wp.array(dtype=int)):
    w = wp.tid()
    if valid[0] != 0 and flag[w] != 0:
        total[w] = total[w] + 1


@wp.kernel
def _end_step_world_kernel(newton_count: wp.array(dtype=int), min_iters: int, atol_sq: float,
                           res_sq: wp.array2d(dtype=float), best: wp.array(dtype=int),
                           counters: wp.array(dtype=int), out_newton: wp.array2d(dtype=int),
                           out_res: wp.array2d(dtype=float)):
    # the first Newton iteration at which this world passes the engine's stopping test
    w = wp.tid()
    n_w = newton_count[0]
    for n in range(min_iters, newton_count[0]):
        if res_sq[n - 1, w] <= atol_sq:
            n_w = n
            break
    s = counters[0]
    if s < out_newton.shape[0]:
        out_newton[s, w] = n_w
        out_res[s, w] = wp.sqrt(res_sq[best[w], w])


@wp.kernel
def _end_step_kernel(newton_count: wp.array(dtype=int), counters: wp.array(dtype=int), out_newton: wp.array(dtype=int)):
    s = counters[0]
    if s < out_newton.shape[0]:
        out_newton[s] = newton_count[0]
    counters[0] = s + 1
    counters[1] = 0


@wp.kernel
def _count_active_kernel(mask: wp.array2d(dtype=float), counters: wp.array(dtype=int), out: wp.array2d(dtype=int)):
    w, i = wp.tid()
    s = counters[0]
    if s < out.shape[0] and mask[w, i] > 0.0:
        wp.atomic_add(out, s, w, 1)


class NewtonSolveRecorder:
    """Wraps engine.cr_solver.solve; records on the GPU, so that a CUDA graph replays it, for
    each Newton solve (the warm-start solves write to a different x and are skipped):

        iters        (steps, n)     linear iterations of the batch; -1 in unused slots
        world_iters  (steps, n, W)  ... after which each world had converged by itself
        res          (steps, n, W)  true relative residual ‖b − A x‖/‖b‖
        failures     (W,)           solves whose factor failed (DPCR with strength/rho rows: the
                                    world fell back to the joint/control rows; DPCR without them
                                    and Cholesky: not repaired)

    and, in end_step (captured after engine.step), for each step:

        newton       (steps,)       Newton iterations of the batch
        world_newton (steps, W)     ... after which each world had converged by itself
        step_res     (steps, W)     Newton residual of the iterate the engine accepted
        active       (steps, W)     n, the active rows of A in the last Newton iteration

    The batch runs until its slowest world has converged, so iters >= world_iters and
    newton >= world_newton."""

    def __init__(self, engine, steps):
        self.engine, self.orig = engine, engine.cr_solver.solve
        self._r = wp.zeros_like(engine.data.rhs)
        n, w = engine.config.nr.max_iters, engine.dims.N_w
        self._one = wp.ones(1, dtype=int)
        self.counters = wp.zeros(2, dtype=int)          # step, Newton solve within the step
        self.iters = wp.full((steps, n), -1, dtype=int)
        self.world_iters = wp.zeros((steps, n, w), dtype=int)
        self.res = wp.zeros((steps, n, w), dtype=float)
        self.failures = wp.zeros(w, dtype=int)
        self.newton = wp.zeros(steps, dtype=int)
        self.world_newton = wp.zeros((steps, w), dtype=int)
        self.step_res = wp.zeros((steps, w), dtype=float)
        self.active = wp.zeros((steps, w), dtype=int)
        engine.cr_solver.solve = self

    def __call__(self, A, b, x, preconditioner, iters, tol, atol, log=False):
        e, solver = self.engine, self.engine.cr_solver
        newton_solve = x.ptr == e.data.dconstr_force.full.ptr
        # log: the solver fills history_r_sq (no effect on the iterates)
        self.orig(A=A, b=b, x=x, preconditioner=preconditioner, iters=iters, tol=tol, atol=atol,
                  log=log or newton_solve)
        if not newton_solve:
            return
        e.A_op.matvec(x, b, self._r, -1.0, 1.0)        # r = b − A x
        b_ref_sq = solver.b_sq if e.deflation is None else solver.b_ref_sq
        wp.launch(_record_solve_kernel, dim=b.shape[0], inputs=[
            solver.iter_count, self._r, b, solver.history_r_sq, b_ref_sq, tol**2, atol**2, self.counters,
            self.iters, self.world_iters, self.res])
        wp.launch(_next_solve_kernel, dim=1, inputs=[self.counters])
        flag = None
        if e.direct is not None:
            flag, valid = e.direct.factor_failure, self._one
        elif e.deflation is not None and e.deflation.strength_rows > 0 and not e.deflation.kaporin:
            # strength_dropped is only written when a world failed (any_failure), else stale
            flag, valid = e.deflation.strength_dropped, e.deflation.any_failure
        elif e.deflation is not None:
            flag, valid = e.deflation.factor_failure, self._one
        if flag is not None:
            wp.launch(_count_flag_kernel, dim=b.shape[0], inputs=[flag, valid, self.failures])

    def end_step(self):
        d, nr = self.engine.data, self.engine.config.nr
        wp.launch(_end_step_world_kernel, dim=self.engine.dims.N_w, inputs=[
            d.iter_count, max(nr.backtrack_min_iter, 1), nr.atol**2, d.candidates_res_norm_sq, d.candidates_best_idx,
            self.counters, self.world_newton, self.step_res])
        mask = d.constr_active_mask.full
        wp.launch(_count_active_kernel, dim=mask.shape, inputs=[mask, self.counters, self.active])
        wp.launch(_end_step_kernel, dim=1, inputs=[d.iter_count, self.counters, self.newton])


def forward_budget(scene_name, num_worlds=1):
    """Per variant (None where it does not apply), over the Newton solves of the last 80% of
    steps: PCR iterations per Newton solve (p50, share at the cap), relative residual of the
    worst world (p50, p90), Newton iterations per step (mean), and PCR iterations per time
    step, i.e. summed over the step's Newton solves (p50, mean). These count what the batch
    ran. Per world: the linear and Newton iterations after which a world had converged by
    itself (world_iters_mean, world_newton_mean), the relative residual over all worlds and
    solves (world_res_p50, _p90), the accepted Newton residual (step_res_p50, _p90), the
    factor failures over the whole rollout (summed over worlds and solves) and the number of
    worlds that went non-finite; the active rows n of A (n_p10, n_p50, n_p90, n_max) and the
    rows k that DPCR factors (None for the other solvers). The rollout is the production CUDA graph."""
    scene = SCENES[scene_name]
    model, out = scene.build(num_worlds), {}
    for name, linear in VARIANTS.items():
        engine = make_engine_if_applicable(model, scene, linear)
        if engine is None:
            out[name] = None
            continue
        rec = NewtonSolveRecorder(engine, scene.steps)
        graph_rollout(model, engine, scene, after_step=rec.end_step)
        first = int(HELD_OUT * scene.steps)
        its, res, newton_its = rec.iters.numpy()[first:], rec.res.numpy()[first:], rec.newton.numpy()[first:]
        step_res, n = rec.step_res.numpy(), rec.active.numpy()[first:]
        done = its >= 0
        assert (done.sum(axis=1) == newton_its).all(), "a Newton solve was not recorded"
        r_its, w_res, r_res = its[done], res[done], res[done].max(axis=1)
        per_step = np.where(done, its, 0).sum(axis=1)
        out[name] = dict(iters_p50=float(np.median(r_its)), at_cap=float(np.mean(r_its >= linear.max_iters)),
                         res_p50=float(np.median(r_res)), res_p90=float(np.percentile(r_res, 90)),
                         newton_mean=float(np.mean(newton_its)), solves=int(done.sum()),
                         step_iters_p50=float(np.median(per_step)), step_iters_mean=float(np.mean(per_step)),
                         iters_mean=float(np.mean(r_its)),
                         world_iters_mean=float(np.mean(rec.world_iters.numpy()[first:][done])),
                         world_newton_mean=float(np.mean(rec.world_newton.numpy()[first:])),
                         world_res_p50=float(np.median(w_res)), world_res_p90=float(np.percentile(w_res, 90)),
                         step_res_p50=float(np.median(step_res[first:])),
                         step_res_p90=float(np.percentile(step_res[first:], 90)),
                         n_p10=float(np.percentile(n, 10)), n_p50=float(np.median(n)),
                         n_p90=float(np.percentile(n, 90)), n_max=int(n.max()),
                         k=engine.deflation.k if engine.deflation is not None else None,
                         factor_failures=int(rec.failures.numpy().sum()),
                         nonfinite_worlds=int((~np.isfinite(step_res)).any(axis=0).sum()))
    return out


# ---------------------------------------------------------------- Fig. 3: GPU time

TIMED_PHASES = ("preconditioner", "cr_solve", "linear_system")


def _graph_ms(graph, replays):
    """Mean ms per replay of `graph`: `replays` warm-up replays (the GPU clock ramps up),
    then `replays` timed ones between two CUDA events."""
    for _ in range(replays):
        wp.capture_launch(graph)
    start, end = wp.Event(enable_timing=True), wp.Event(enable_timing=True)
    wp.record_event(start)
    for _ in range(replays):
        wp.capture_launch(graph)
    wp.record_event(end)
    wp.synchronize_event(end)
    return wp.get_event_elapsed_time(start, end) / replays


def forward_time(scene_name, num_worlds=1, samples=5, replays=20, step_replays=100):
    """GPU time per Newton iteration and per time step, median over `samples` states along
    the rollout (None for a variant that does not apply). At each state:

        newton           Newton iterations n of the production step (capture_while, early exit)
        step_total       ms of that whole engine.step (CUDA graph, CUDA events)
        it_<phase>       ms per Newton iteration of preconditioner / cr_solve / linear_system:
                         per_component profiler (fixed unroll), only the first n unrolled
                         iterations counted, averaged over them
        step_<phase>     the same summed over the n iterations (= n * it_<phase>)

    and, over every step of the last 80% of the rollout itself, each run once from the warm
    start the previous step left (the replays above warm-start from their own last replay):

        rollout_ms_p50, rollout_ms_mean    ms of engine.step

    Each graph gets as many warm-up replays as timed ones."""
    scene = SCENES[scene_name]
    model, out = scene.build(num_worlds), {}
    at = sorted({int(f * (scene.steps - 1)) for f in np.linspace(HELD_OUT, 1.0, samples)})
    for name, linear in VARIANTS.items():
        engine = make_engine_if_applicable(model, scene, linear, profiling=ProfilingConfig(mode="per_component"))
        if engine is None:
            out[name] = None
            continue
        step_ms = []
        states = graph_rollout(model, engine, scene, keep=at, step_ms=step_ms)
        control = model.control()
        prof = engine.profiler
        prof_off = EngineProfiler("off", prof.n_iters, engine.device)
        drive = driver_for(model, scene)
        rows = []
        for i in at:
            drive(i)
            set_targets(model, control, scene, i, state=states[i])
            contacts = model.collide(states[i])
            scratch = model.state()
            engine.profiler = prof_off                   # production step: capture_while, no events
            with wp.ScopedCapture() as capture:
                engine.step(states[i], scratch, control, contacts, scene.dt)
            engine.profiler = prof
            step_total = _graph_ms(capture.graph, step_replays)
            n = int(engine.data.iter_count.numpy()[0])
            with wp.ScopedCapture() as capture:
                engine.step(states[i], scratch, control, contacts, scene.dt)
            for _ in range(replays):
                wp.capture_launch(capture.graph)
            prof.reset()
            for _ in range(replays):
                wp.capture_launch(capture.graph)
                prof.collect(num_slots=n)
            summary = prof.summary()
            per_it = {p: summary[p]["mean_ms"] for p in TIMED_PHASES}
            rows.append(dict(newton=n, step_total=step_total, **{f"it_{p}": v for p, v in per_it.items()},
                             **{f"step_{p}": n * v for p, v in per_it.items()}))
        out[name] = {key: float(np.median([r[key] for r in rows])) for key in rows[0]}
        step_ms = step_ms[int(HELD_OUT * scene.steps):]
        out[name].update(rollout_ms_p50=float(np.median(step_ms)), rollout_ms_mean=float(np.mean(step_ms)))
    return out


# ---------------------------------------------------------------- Fig. 4: adjoint

def backward(engine, buffer, scene, T, vel_seed, dense=False):
    """dL/d(control) at every step before T, for L = vel_seed · body velocities at T."""
    buffer.zero_grad()
    wp.copy(buffer.body_vel.grad[T], wp.array(vel_seed, dtype=wp.spatial_vector, device=engine.device))
    if dense:
        engine.cr_solver.solve = _dense_solve
    drive = driver_for(engine.model, scene)
    try:
        for i in range(T - 1, -1, -1):
            drive(i)                                     # joint_X_p of step i (not in the buffer)
            buffer.load_step(i, engine.data, engine.ostrich_contacts)
            engine.data.zero_gradients()
            engine.step_backward()
            buffer.save_gradients(i, engine.data)
            buffer.save_pose_gradients(i, engine.data)
    finally:
        if dense:
            del engine.cr_solver.solve
    g = getattr(buffer, scene.control_field).grad.numpy()[:T].reshape(T, -1)
    return g[:, list(scene.grad_dofs)].astype(np.float64)


def _dense_solve(A, b, x, preconditioner, iters, tol, atol, log=False):
    Ad, bd, act, _ = dense_system(A, b, 0)
    full = np.zeros(x.shape, dtype=np.float32)
    full[0, act] = np.linalg.solve(Ad.numpy(), bd.numpy())
    x.assign(full)


def _with_reuse(engine, reuse):
    adjoint = dataclasses.replace(engine.config.adjoint, reuse_deflation_factor=reuse)
    engine.config = dataclasses.replace(engine.config, adjoint=adjoint)


def _adjoint_cases():
    """(name, linear config, reuse forward factor) of the adjoint experiments: Jacobi PCR and
    DPCR on the joint/control rows, E⁻¹ explicit or triangular, A_SS refactored or reused."""
    cases = [("Jacobi PCR", VARIANTS["Jacobi PCR"], False)]
    for einv in ("explicit", "triangular"):
        cases += [(f"DPCR, {einv}", VARIANTS[f"DPCR, {einv}"], False),
                  (f"DPCR, {einv}, reused factor", VARIANTS[f"DPCR, {einv}"], True)]
    return cases


def adjoint_errors(scene_name, ends=None):
    """Relative gradient error vs. dense adjoint solves, per adjoint variant (None where it
    does not apply)."""
    scene = SCENES[scene_name]
    model = scene.build(1)
    ends = ends or (scene.steps // 2, scene.steps)
    out = {}
    for name, linear, reuse in _adjoint_cases():
        engine = make_engine_if_applicable(model, scene, linear, differentiable=True)
        if engine is None:
            out[name] = None
            continue
        buffer = TrajectoryBuffer(data=engine.data, contacts=engine.ostrich_contacts, dims=engine.dims,
                                  num_steps=scene.steps, device=model.device)
        rollout(model, engine, scene, buffer)
        _with_reuse(engine, reuse)
        rng, errs, its = np.random.default_rng(0), [], []
        shape = engine.data.body_vel_grad.numpy().shape
        for _ in range(N_VEL_DRAWS):
            seed = rng.standard_normal(shape).astype(np.float32)
            for T in ends:
                g = backward(engine, buffer, scene, T, seed)
                ref = backward(engine, buffer, scene, T, seed, dense=True)
                errs.append(np.linalg.norm(g - ref) / max(np.linalg.norm(ref), 1e-30))
        e = np.array(errs)
        out[name] = dict(p50=float(np.median(e)), p90=float(np.percentile(e, 90)), max=float(e.max()),
                         over10=float(np.mean(e > 0.1)), n=len(e))
    return out


def adjoint_fd(ends=(5, 10, 20, 30, 40), eps=(1e-2, 1e-3), max_spread=0.45):
    """Chain: step-summed adjoint gradients vs. central FD (tight forward pass).
    Returns {variant: relative errors of the gradients whose FD is usable}."""
    scene = SCENES["chain"]
    model = scene.build(1)
    dofs = list(scene.grad_dofs)
    rng = np.random.default_rng(0)
    seeds = [rng.standard_normal((1, model.body_count, 6)).astype(np.float32) for _ in range(N_VEL_DRAWS)]

    def losses(states):
        return {(k, T): float(np.sum(s * states[T].body_qd.numpy().reshape(s.shape[1:])))
                for k, s in enumerate(seeds) for T in ends}

    ref_engine = make_engine(model, scene, VARIANTS["Jacobi PCR"], tight=True)
    fd = {}
    for h in eps:
        grads = {}
        for j, dof in enumerate(dofs):
            offset = np.zeros(model.joint_dof_count, dtype=np.float32)
            offset[dof] = h
            lp, lm = losses(rollout(model, ref_engine, scene, offset=offset)), losses(rollout(model, ref_engine, scene, offset=-offset))
            for key in lp:
                grads.setdefault(key, np.zeros(len(dofs)))[j] = (lp[key] - lm[key]) / (2 * h)
        fd[h] = grads
    usable = [key for key in fd[eps[0]] if np.linalg.norm(fd[eps[0]][key]) > 0
              and np.linalg.norm(fd[eps[1]][key] - fd[eps[0]][key]) / np.linalg.norm(fd[eps[0]][key]) < max_spread]

    cases = _adjoint_cases() + [("exact adjoint", VARIANTS["Jacobi PCR"], None)]
    out = {}
    for name, linear, reuse in cases:
        engine = make_engine(model, scene, linear, differentiable=True, tight=True)
        buffer = TrajectoryBuffer(data=engine.data, contacts=engine.ostrich_contacts, dims=engine.dims,
                                  num_steps=scene.steps, device=model.device)
        rollout(model, engine, scene, buffer)
        if reuse is not None:
            _with_reuse(engine, reuse)
        # Gradients are taken at the production adjoint budget, as in the engine's backward pass.
        engine.config = dataclasses.replace(engine.config, linear=dataclasses.replace(
            engine.config.linear, max_iters=16, tol=1e-5, atol=1e-5))
        errs = []
        for k, T in usable:
            g = backward(engine, buffer, scene, T, seeds[k], dense=reuse is None).sum(0)
            f = fd[eps[0]][k, T]
            errs.append(np.linalg.norm(g - f) / np.linalg.norm(f))
        out[name] = np.array(errs)
    return out


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("experiment", choices=["budget", "time", "adjoint", "fd"])
    ap.add_argument("--scene", choices=list(SCENES), default="terrain")
    ap.add_argument("--worlds", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    with wp.ScopedDevice(args.device):
        if args.experiment == "budget":
            result = forward_budget(args.scene, args.worlds)
        elif args.experiment == "time":
            result = forward_time(args.scene, args.worlds)
        elif args.experiment == "adjoint":
            result = adjoint_errors(args.scene)
        else:
            result = {k: dict(n=len(v), p50=float(np.median(v)), max=float(v.max())) for k, v in adjoint_fd().items()}
    print(f"\n{args.experiment} / {args.scene}")
    for name, row in result.items():
        print(f"  {name:32s} " + ("n/a" if row is None else "  ".join(f"{k} {v:.3g}" for k, v in row.items())))


if __name__ == "__main__":
    main()
