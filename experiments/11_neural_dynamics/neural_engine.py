"""The trained network as a Newton/Ostrich solver.

NeuralSolver has the solver interface the Ostrich simulators call,
step(state_in, state_out, control, contacts, dt): it reads the raw bodies of
the Helhest Junior worlds, the wheel velocity targets (control.joint_target_vel)
and drive gains (model.joint_target_ke), builds the NeRD inputs exactly as in
training, and writes the predicted next bodies to state_out. The simulator's
contacts are ignored: the network computes its own contact features against
the ground plane or the given terrain.

CompareSolver steps Ostrich on every world, then overwrites the chosen worlds
with the network's prediction, so the same commands drive both side by side.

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

    @torch.no_grad()
    def step(self, state_in, state_out, control, contacts, dt):
        if abs(dt - self.dt) > 1e-6:
            raise ValueError(f"the network was trained at dt = {self.dt} s, the simulator steps {dt} s")
        wp.synchronize_device(self.model.device)            # warp's stream wrote state_in / controls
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
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()   # before warp reads state_out


class CompareSolver:
    """Ostrich on all worlds, then the network overwrites `neural.worlds`.

    The Ostrich step (with its own collision pass into a private contacts buffer)
    runs in a CUDA graph: launched kernel by kernel it takes ~150 ms per step on a
    laptop GPU, captured ~13 ms. The graph is recaptured if the simulator hands
    over different state or control arrays."""

    WARMUP = 2       # uncaptured steps first: module loading cannot happen inside a capture

    def __init__(self, model, ostrich, neural):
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
        self.neural.step(state_in, state_out, control, contacts, dt)


@dataclass(frozen=True)
class NeuralEngineConfig(EngineConfig):
    checkpoint: str = ""
    compare: bool = False          # world 0 = Ostrich, world 1 = network
    terrain: Any = None            # terrain.Terrain or None
    dt: float = 0.02

    def create_engine(self, model, sim_steps: Optional[int] = None, logging_config=None,
                      differentiable_simulation=None):
        if not self.compare:
            return NeuralSolver(model, self.checkpoint, self.terrain, dt=self.dt)
        assert model.world_count == 2, "compare mode needs two worlds"
        ostrich = robot.engine_config().create_engine(model, sim_steps=sim_steps, logging_config=robot.LoggingConfig(),
                                                      differentiable_simulation=False)
        return CompareSolver(model, ostrich, NeuralSolver(model, self.checkpoint, self.terrain, worlds=[1], dt=self.dt))
