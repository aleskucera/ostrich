"""Drive the Warp engine and the C++ engine (`_ostrich_cpu`) side by side.

Single-step parity: at every step both engines start from the Warp engine's state, and the C++
engine receives the contacts the Warp engine actually used (after its contact reduction). The
difference therefore measures the step map alone, not accumulated drift or collision differences.
"""

import pathlib
import sys

import newton
import numpy as np
import warp as wp
from ostrich.core.engine import OstrichEngine
from ostrich.core.engine_config import LinearSolverConfig
from ostrich.core.engine_config import NewtonRaphsonConfig
from ostrich.core.engine_config import OstrichEngineConfig
from ostrich.core.logging_config import LoggingConfig
from ostrich.export import export_model

BUILD_DIRS = [pathlib.Path(__file__).resolve().parents[2] / "cpp" / d for d in ("build-py", "build")]


def import_cpu_module():
    for d in BUILD_DIRS:
        if any(d.glob("_ostrich_cpu*.so")):
            sys.path.insert(0, str(d))
            break
    import _ostrich_cpu  # noqa: E402

    return _ostrich_cpu


def warp_config(nr_max_iters=16, nr_min_iters=2, nr_atol=1e-3, linear_max_iters=16, linear_tol=1e-5,
                linear_atol=1e-5):
    return OstrichEngineConfig(
        nr=NewtonRaphsonConfig(max_iters=nr_max_iters, backtrack_min_iter=nr_min_iters, atol=nr_atol),
        linear=LinearSolverConfig(max_iters=linear_max_iters, tol=linear_tol, atol=linear_atol),
    )


def cpu_config(cpu, wcfg: OstrichEngineConfig, solver="pcr"):
    c = cpu.EngineConfig()
    c.nr_max_iters = wcfg.nr.max_iters
    c.nr_min_iters = wcfg.nr.backtrack_min_iter
    c.nr_atol = wcfg.nr.atol
    c.w_relaxation = wcfg.nr.w_relaxation
    c.linear_max_iters = wcfg.linear.max_iters
    c.linear_tol = wcfg.linear.tol
    c.linear_atol = wcfg.linear.atol
    c.regularization = wcfg.linear.regularization
    c.joint_compliance = wcfg.compliance.joint
    c.contact_compliance = wcfg.compliance.contact
    c.friction_compliance = wcfg.compliance.friction
    c.contact_fb_eps_sq = wcfg.compliance.contact_fb_smooth_eps_sq
    c.friction_load_gate = wcfg.relaxation.friction_load_gate
    c.gyro = wcfg.relaxation.gyro
    c.linear_solver = cpu.LinearSolver.DIRECT if solver == "direct" else cpu.LinearSolver.PCR
    return c


class Pair:
    """A Warp engine and a C++ engine on the same single-world Newton model."""

    def __init__(self, model: newton.Model, wcfg: OstrichEngineConfig, solver="pcr"):
        self.cpu = import_cpu_module()
        self.model = model
        self.warp = OstrichEngine(model=model, sim_steps=1, config=wcfg, logging_config=LoggingConfig())
        self.cpp = self.cpu.Engine(self.cpu.parse_model(export_model(model)), cpu_config(self.cpu, wcfg, solver))
        self.state = model.state()
        self.next_state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, self.state)
        self.control = model.control()

    def contacts(self):
        c = self.warp.ostrich_contacts
        n = min(int(c.contact_count.numpy()[0]), c.max_contacts)
        f = lambda a: a.numpy()[0][:n]  # noqa: E731
        return dict(
            shape0=f(c.contact_shape0).astype(np.int32), shape1=f(c.contact_shape1).astype(np.int32),
            point0=f(c.contact_point0).astype(np.float64), point1=f(c.contact_point1).astype(np.float64),
            normal=f(c.contact_normal).astype(np.float64),
            thickness0=f(c.contact_thickness0).astype(np.float64),
            thickness1=f(c.contact_thickness1).astype(np.float64),
        )

    def warp_lambda(self, n_contacts):
        """Warp's constraint forces in the C++ row layout (contact slots trimmed to the count)."""
        lam = self.warp.data._constr_force.numpy()[0].astype(np.float64)
        nj = self.warp.ostrich_model.num_joint_constraints
        nc = self.warp.ostrich_model.num_control_constraints
        C = self.warp.dims.contact_count
        normal = lam[nj + nc: nj + nc + C][:n_contacts]
        friction = lam[nj + nc + C: nj + nc + 3 * C][: 2 * n_contacts]
        return np.concatenate([lam[: nj + nc], normal, friction])

    def step(self, dt):
        """One step of both engines from the current Warp state. Returns a dict of differences."""
        s = self.state
        body_q = s.body_q.numpy().astype(np.float64)
        body_qd = s.body_qd.numpy().astype(np.float64)
        body_f = s.body_f.numpy().astype(np.float64)
        tpos = self.control.joint_target_pos.numpy().astype(np.float64)
        tvel = self.control.joint_target_vel.numpy().astype(np.float64)

        contacts = self.model.collide(s)
        self.warp.step(s, self.next_state, self.control, contacts, dt)
        ct = self.contacts()
        q_c, qd_c, iters, chosen, energies = self.cpp.step(body_q, body_qd, body_f, tpos, tvel, dt=dt, **ct)

        q_w = self.next_state.body_q.numpy().astype(np.float64)
        qd_w = self.next_state.body_qd.numpy().astype(np.float64)
        lam_w = self.warp_lambda(len(ct["shape0"]))
        lam_c = np.asarray(self.cpp.constraint_force)

        # Quaternions q and -q are the same rotation.
        sign = np.where(np.sum(q_w[:, 3:] * q_c[:, 3:], axis=1) < 0, -1.0, 1.0)[:, None]
        out = dict(
            pos=np.max(np.abs(q_w[:, :3] - q_c[:, :3])),
            rot=np.max(np.abs(q_w[:, 3:] - sign * q_c[:, 3:])),
            vel=np.max(np.abs(qd_w - qd_c)) / max(1.0, np.max(np.abs(qd_w))),
            lam=np.max(np.abs(lam_w - lam_c)) / max(1.0, np.max(np.abs(lam_w))) if lam_w.size else 0.0,
            contacts=len(ct["shape0"]),
            cpp_iters=iters,
            warp_iters=int(self.warp.data.iter_count.numpy()[0]),
            cpp_chosen=chosen,
            warp_chosen=int(self.warp.data.candidates_best_idx.numpy()[0]),
            cpp_energies=np.asarray(energies),
            warp_energies=self.warp.data.candidates_res_norm_sq.numpy()[: iters, 0].astype(np.float64),
        )
        self.state, self.next_state = self.next_state, self.state
        return out
