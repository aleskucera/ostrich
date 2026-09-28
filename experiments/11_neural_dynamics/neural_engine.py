"""The trained network as a Newton/Ostrich solver.

NeuralSolver has the solver interface the Ostrich simulators call,
step(state_in, state_out, control, contacts, dt): it reads the raw bodies of
the Helhest Junior worlds, the wheel velocity targets (control.joint_target_vel)
and drive gains (model.joint_target_ke), builds the NeRD inputs exactly as in
training, and writes the predicted next bodies to state_out. The simulator's
contacts are ignored: the network computes its own contact features against
the ground plane or the given terrain.

CompareSolver steps Ostrich on every world, then each network overwrites its
own world, so the same commands drive all of them side by side. MultiSolver runs
several networks without Ostrich.

NeuralEngineConfig plugs either into an InteractiveSimulator.
"""
import pathlib
import sys
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch
import warp as wp

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import representation as R  # noqa: E402
import robot  # noqa: E402
from eval_models import load_model  # noqa: E402
from ostrich import EngineConfig  # noqa: E402

NUM_BODIES = 4


class NeuralSolver:
    def __init__(self, model, checkpoint, terrain=None, worlds=None, dt=0.02):
        """terrain: terrain.Terrain or None (ground plane). worlds: world indices the network
        drives (default all). dt: the timestep the network was trained at."""
        self.model, self.dt = model, dt
        self.device = torch.device(wp.device_to_torch(model.device))
        self.W = model.world_count
        assert model.body_count == NUM_BODIES * self.W, "expects one Helhest Junior (4 bodies) per world"
        self.dofs = model.joint_dof_count // self.W
        self.worlds = torch.arange(self.W, device=self.device) if worlds is None else torch.tensor(worlds, device=self.device)
        cs = robot.contact_slots(model)
        S = len(cs.body)
        t64 = lambda x: torch.tensor(np.asarray(x), dtype=torch.float64, device=self.device)
        self.axis = t64(robot.WHEEL_AXIS)
        self.offsets = t64(robot.wheel_offsets(model))
        self.com = t64(robot.body_com(model)[0])
        self.slots = (torch.tensor(cs.body, device=self.device), t64(cs.point0), t64(cs.thickness))
        self.terrain = None if terrain is None else terrain.tensors(self.device)
        dims = {"states": R.STATE_DIM, "contact_normals": 3 * S, "contact_points_1": 3 * S, "contact_depths": S,
                "controls": 6, "gravity_dir": 3}
        ck = torch.load(checkpoint, map_location=self.device)
        assert ck["config"].get("history", 1) == 1, "history models are not supported"
        self.net = load_model(ck, dims, self.device)

    def _per_world(self, arr, width):
        return wp.to_torch(arr).view(self.W, -1, width) if width else wp.to_torch(arr).view(self.W, -1)

    WARMUP = 3       # eager steps before the CUDA graph capture (torch needs a warm-up pass)

    @torch.no_grad()
    def step(self, state_in, state_out, control, contacts, dt):
        """On CUDA the step runs as a torch CUDA graph (one launch instead of ~150 small
        kernels: ~4 ms -> well under 1 ms on a laptop GPU), recaptured if the simulator
        hands over different state or control arrays."""
        if abs(dt - self.dt) > 1e-6:
            raise ValueError(f"the network was trained at dt = {self.dt} s, the simulator steps {dt} s")
        wp.synchronize_device(self.model.device)            # warp's stream wrote state_in / controls
        self._calls = getattr(self, "_calls", 0) + 1
        if self.device.type != "cuda" or self._calls <= self.WARMUP:
            self._compute(state_in, state_out, control)
        else:
            key = (id(state_in), id(state_out), id(control))
            if getattr(self, "_graph", None) is None or key != self._key:
                self._graph, self._key = torch.cuda.CUDAGraph(), key
                with torch.cuda.graph(self._graph):
                    self._compute(state_in, state_out, control)
            self._graph.replay()
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()   # before warp reads state_out

    def _compute(self, state_in, state_out, control):
        w = self.worlds
        bq = self._per_world(state_in.body_q, 7)[w].double()
        bqd = self._per_world(state_in.body_qd, 6)[w].double()
        u = self._per_world(control.joint_target_vel, 0)[w][:, robot.WHEEL_DOFS].double()
        g = self._per_world(self.model.joint_target_ke, 0)[w][:, robot.WHEEL_DOFS].double()
        s = R.generalized_state(bq, bqd, self.axis)
        inp = R.model_inputs(s, *R.contact_features(bq, *self.slots, self.terrain), u, g)
        pred = self.net({k: v.float() for k, v in inp.items()}).double()
        nbq, nbqd = R.bodies_from_generalized(R.prediction_to_state(s, pred), self.offsets, self.axis, self.com)
        self._per_world(state_out.body_q, 7)[w] = nbq.float()
        self._per_world(state_out.body_qd, 6)[w] = nbqd.float()


class MultiSolver:
    """Several networks, each driving its own worlds."""

    def __init__(self, solvers):
        self.solvers = solvers

    def step(self, state_in, state_out, control, contacts, dt):
        for s in self.solvers:
            s.step(state_in, state_out, control, contacts, dt)


class CompareSolver:
    """Ostrich on all worlds, then the networks overwrite their worlds.

    The Ostrich step (with its own collision pass into a private contacts buffer)
    runs in a CUDA graph: launched kernel by kernel it takes ~150 ms per step on a
    laptop GPU, captured ~13 ms. The graph is recaptured if the simulator hands
    over different state or control arrays."""

    WARMUP = 2       # uncaptured steps first: module loading cannot happen inside a capture

    def __init__(self, model, ostrich, neural: list):
        self.model, self.ostrich, self.neural = model, ostrich, neural
        self.contacts = model.contacts()
        self.graph, self.key, self.calls = None, None, 0

    def _ostrich_step(self, state_in, state_out, control, dt):
        self.model.collide(state_in, self.contacts)
        self.ostrich.step(state_in, state_out, control, self.contacts, dt)

    def step(self, state_in, state_out, control, contacts, dt):
        self.calls += 1
        key = (id(state_in), id(state_out), id(control), dt)
        if not wp.get_device(self.model.device).is_cuda or self.calls <= self.WARMUP:
            self._ostrich_step(state_in, state_out, control, dt)
        else:
            if self.graph is None or key != self.key:
                with wp.ScopedCapture(device=self.model.device) as cap:
                    self._ostrich_step(state_in, state_out, control, dt)
                self.graph, self.key = cap.graph, key
            wp.capture_launch(self.graph)
        for n in self.neural:
            n.step(state_in, state_out, control, contacts, dt)


@dataclass(frozen=True)
class NeuralEngineConfig(EngineConfig):
    checkpoints: tuple = ()        # one network per world (after Ostrich's world 0 when comparing)
    compare: bool = False          # world 0 = Ostrich, worlds 1.. = the networks
    ostrich_fixed_iterations: bool = True   # False: early stopping, ~4.6x cheaper (see robot.engine_config)
    terrain: Any = None            # terrain.Terrain or None
    dt: float = 0.02

    def create_engine(self, model, sim_steps: Optional[int] = None, logging_config=None,
                      differentiable_simulation=None):
        first = 1 if self.compare else 0
        assert model.world_count == first + len(self.checkpoints), "one world per network (+ Ostrich's)"
        nets = [NeuralSolver(model, ck, self.terrain, worlds=[first + i], dt=self.dt) for i, ck in enumerate(self.checkpoints)]
        if not self.compare:
            return MultiSolver(nets)
        ostrich = robot.engine_config(self.ostrich_fixed_iterations).create_engine(model, sim_steps=sim_steps, logging_config=robot.LoggingConfig(),
                                                      differentiable_simulation=False)
        return CompareSolver(model, ostrich, nets)
