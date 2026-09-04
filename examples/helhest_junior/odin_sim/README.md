# Odin sim — a virtual robot for the `helhest_stack` Odin pipeline

Stands in for the real Odin-1 driver so the whole perception → localization → planning → control
loop in [`helhest_stack`](../../../../helhest_stack) can be closed against ostrich's rigid-body
dynamics instead of hardware.

The point is **model mismatch**. `helhest_stack`'s own `WarpDriver` "reality" is the same kinematic
tripod its MPPI planner rolls out, so it can never produce slip the planner did not predict, tip
the robot, or high-centre it. Here, reality is a full contact simulation with three driven wheels
on a mesh terrain, and the planner still assumes a no-slip ICR model. That gap is the thing worth
testing.

The sensor is the *measured* Odin-1 ray table — 256×192 per-pixel directions recovered from the
real robot's `bags/in_speed_odin0`, including the device's permanently dead edge pixels — not a
datasheet cone.

## Running it — tmuxinator

The whole thing in one command, same shape as `helhest_stack`'s `odin-demo` with the bag pane
replaced by the simulator:

```bash
ln -s ~/projects/ostrich-odinsim/examples/helhest_junior/odin_sim/sim-demo.tmuxinator.yml \
      ~/.config/tmuxinator/sim-demo.yml

tmuxinator start sim-demo
WORLD=slalom tmuxinator start sim-demo
WORLD=pocket ODOM_DRIFT=3 tmuxinator start sim-demo      # punish the localization
VIEWER=true tmuxinator start sim-demo                    # + the GL reality window
TELEOP=1 tmuxinator start sim-demo                       # drive it yourself with IJKL
EXTRA='-p plan_actuate:=false' tmuxinator start sim-demo # plan but do not drive
```

Panes: **sim**, **elevation_node**, **rviz2**, and **drift** — a live `tf2_echo odin_gt
odin1_base_link`, i.e. the localization error as a number. Then `traj`, `shell`, `rqt` windows.

### On a box where the checkouts are not under `$HOME` (dasenka)

The same command, with nothing exported. Three things the template resolves per machine:

| | how |
|---|---|
| `helhest_stack`, `helhest-singularity` | siblings of this worktree, via the symlink's realpath — **not** `$HOME/projects`, which does not exist on dasenka (`$HOME` is `/home/kuceral4` there; the checkouts are in `/local/kuceral4/projects`) |
| `HELHEST_MOUNT` | the parent of that directory. `exec.sh` bind-mounts only what this names, and singularity mounts `$HOME` by itself — so without it nothing outside `$HOME` is visible in the container and every node dies on import |
| `DISPLAY` | over `ssh -X` (the `dasenka` block in `~/.ssh/config` forwards X11) `$DISPLAY` is `localhost:N`, a tunnel back to the laptop — rviz and the GL window would render *there*, and the viewer would never reach the 3090 it is pinned to. When `$DISPLAY` looks forwarded the panes are pointed at a local X socket **this user owns** instead: on dasenka that is Xvfb `:77`, the display `vnc-dasenka` shows you (`:0` is gdm's greeter and is not ours to draw on) |

Overrides for when the detection is wrong: `REPO`, `STACK`, `EXEC_SH`, `HELHEST_MOUNT`, and
`X_DISPLAY` — `X_DISPLAY=$DISPLAY` puts rendering back down the ssh tunnel.

So the whole flow on dasenka is `VIEWER=true tmuxinator start sim-demo`, then `vnc-dasenka` from
the laptop. Note `tmuxinator start` on a session that already exists only *attaches* to it, so a
session started with a different environment has to be killed first.

## Moving the robot

The robot is **goal-driven**: it only moves when `elevation_node` publishes `/cmd_joints`, which
only happens once it has a goal. Three ways to make it go:

1. **RViz** — click *2D Nav Goal* (shortcut `g`), then click-and-drag to set position and heading.
   The config's Fixed Frame is already `map`, which is what `elevation_node` expects.
2. **A goal on the command line**, from the `shell` window:
   ```bash
   ros2 topic pub -1 /goal_pose geometry_msgs/msg/PoseStamped \
     "{header: {frame_id: map}, pose: {position: {x: 8.0, y: 0.0}, orientation: {w: 1.0}}}"
   ```
3. **Drive it yourself** — `TELEOP=1` adds a `teleop` window: select it and hold a key.

   | | |
   |---|---|
   | `i` / `k` | forward / back |
   | `j` / `l` | turn left / right |
   | `space` | stop now |
   | `+` / `-` | speed scale |
   | `q` | quit (publishes zeros) |

   Same speeds and feel as `examples/helhest/lidar_teleop.py` — base 5.0 rad/s, turn 3.0,
   rear = mean(L, R), accel 10 rad/s² up and 20 down — except the keys travel over ROS, so the
   perception stack is live alongside and RViz shows what the robot sees as you drive.

   `TELEOP=1` forces `plan_actuate:=false`: the planner and the keyboard would otherwise both
   publish `/cmd_joints` and fight. Perception and planning still run and RViz still draws the
   plan; it just does not drive.

   **A terminal cannot see key releases**, so a held key is inferred from the terminal's own
   auto-repeat — each press extends a `--hold-time` deadline (0.6 s, sized to bridge the ~0.5 s
   delay before auto-repeat starts). Holding drives continuously, letting go coasts to a stop.
   Raise it if holding stutters; with key-repeat off entirely each tap gives a 0.6 s pulse.

Two things that make it look dead: `plan_wmin: 0.0` disables reverse, so it cannot back out of a
dead end (matters in `pocket`); and the planner routes over the accumulated map, so give it a
second or two of mapping before the first goal.

Measured on `pillars`: drift reads ~1 mm while parked and ~3.7 cm after driving out to the pillar
field at `ODOM_DRIFT=1`.

The config carries two `-p` overrides for the upstream bugs listed under *Known gaps*; both should
be deleted once `helhest_stack` is fixed.

## Running it manually

Everything runs inside the helhest Apptainer (ROS 2 Jazzy, Python 3.12, CUDA via `--nv`). The
container supplies ROS; `odin_env.sh` injects ostrich, newton and helhest_stack via `PYTHONPATH`.
Do **not** activate the ostrich venv inside the container — its python is a host symlink that
cannot see `rclpy`.

```bash
EXEC=~/projects/helhest-singularity/exec.sh
WT=~/projects/ostrich-odinsim
# Paths are this laptop's. Where the checkouts live outside $HOME, exec.sh also needs to be
# told what to bind-mount -- on dasenka: export HELHEST_MOUNT=/local/kuceral4

# 1. the simulator
$EXEC bash -c "source $WT/odin_env.sh && python3 -m examples.helhest_junior.odin_sim.node \
    --ros-args -p world:=pillars -p odom_drift:=1.0"

# 2. the pipeline under test — note use_sim_time
$EXEC bash -c 'source ~/projects/helhest_stack/ros/dev-shell.sh && \
    python3 -m helhest_stack_ros.elevation_node --ros-args \
    --params-file ~/projects/helhest_stack/ros/odin/odin_elevation.params.yaml \
    -p use_sim_time:=true'
```

Then send a goal (RViz "2D Nav Goal" on `/goal_pose`), and the planner drives the virtual robot.

## Interface

Exactly what `ros/odin/odin_driver.launch.py` provides and `odin_elevation.params.yaml` consumes:

| Direction | Topic | Type | Notes |
|---|---|---|---|
| pub | `/odin1/cloud_raw` | `PointCloud2` | frame `odin1_base_link`; sensor TF is identity, so points are emitted directly in it |
| pub | `/odin1/odometry` | `Odometry` | `odom_odin` → `odin1_base_link`. **Drifted** — this is the localization |
| pub | `/odin1/imu` | `Imu` | frame `imu_link` |
| pub | `/joint_states` | `JointState` | measured wheel velocities |
| pub | `/clock` | `Clock` | sim time |
| pub | `/tf_static` | | `odin1_base_link` → `imu_link`, identity |
| sub | `/cmd_joints` | `JointState` | wheel velocity command |

`elevation_node` owns `map → odom_odin → odin1_base_link` itself (`publish_map_tf`,
`publish_odom_tf`), so the sim publishes no other TF.

**Wheel convention.** `/cmd_joints` and `/joint_states` are matched **by name**
(`left_wheel_j`, `rear_wheel_j`, `right_wheel_j`) and are **all-positive-forward**, per
`helhest_stack/src/helhest/control/command.py`. The Junior model's three revolute joints all share
the +Y axis, so the command passes straight through with no sign flips. The `[-, -, +]` convention
in the recorded bags is the LLC's `/joint_setpoints` *echo* and does not apply here.

**Time.** The sim node runs on system time and *stamps* with sim time, publishing `/clock`.
Every other node needs `use_sim_time:=true`; this one must not have it. That is what keeps a
slower-than-wallclock sim correct rather than broken — the stack sees one consistent slow clock.

## Knobs

| Param | Default | Meaning |
|---|---|---|
| `world` | `pillars` | one of helhest_stack's `WORLDS`: gap, slalom, pillars, pocket, ridge, bumpy |
| `odom_drift` | `1.0` | **the localization-quality dial.** 0 = perfect, 1 ≈ plausible SLAM drift, 3+ = punishing |
| `dt` | `0.02` | physics timestep — see "Why dt = 0.02" below |
| `tick_rate` | `50.0` | publish/step rate for imu, odom, joint_states |
| `cloud_rate` | `14.5` | the real Odin's measured sweep rate |
| `real_time_factor` | `1.0` | wall-clock pacing target; the sim slips (and says so) if it cannot keep up |
| `terrain_mu` | `0.8` | terrain friction, combines with the wheels' own |

`odom_drift` scales a random *walk*, not white noise: each publish corrupts the true incremental
motion in the body frame and integrates it, so error grows with distance driven and with turning,
the way real SLAM drift does. See `odom.py`.

## Watching it

Two complementary views. They are not the same picture, and the difference is the point.

**RViz — what the pipeline believes, next to what is true.** The node publishes a parallel
ground-truth TF branch (`ground_truth:=true`, the default):

| Topic / frame | |
|---|---|
| `world_gt` | root frame; carries an identity edge to `map` |
| `world_gt → base_gt` | the robot's TRUE chassis pose (the body markers hang off it) |
| `world_gt → odin_gt` | the TRUE Odin device pose — diff against `odin1_base_link` for **pure drift** |
| `/gt/robot` | `MarkerArray` of the real body geometry, read off the model itself |
| `/gt/terrain` | the real heightmap as a latched cloud |

`elevation_node` still owns `map → odom_odin → odin1_base_link`, so every TF edge keeps exactly one
publisher. With both `base_gt` and `odin1_base_link` displayed, **the gap between the two axes is
the localization drift**, accumulating live — which makes `odom_drift` a dial you can watch instead
of infer. Without this, drift is invisible: the map slides around a robot that always looks right.

```bash
$EXEC bash -c 'source /opt/ros/jazzy/setup.bash && \
    rviz2 -d ~/projects/helhest_stack/ros/helhest_stack_ros/rviz/odin_elevation.rviz'
```

The `map → world_gt` edge is identity, honest to a few centimetres: `elevation_node` bootstraps
`map` from the first odometry sample and `DriftingOdometry` starts *on* truth. Separation that
grows after startup is real error, not a frame offset.

**The GL window — physical reality.** `-p viewer:=true` opens ostrich's own viewer on the same
model: the robot and wheel meshes and the terrain, where they actually are, with mouse orbit.

It draws **no point cloud and no contact points**, deliberately. RViz draws `/odin1/cloud_raw`
better anyway, and pushing ~48k points per frame through ViewerGL's CUDA-GL interop upload raced
the physics CUDA graph in the same context and faulted it ("unspecified launch failure") a few
seconds into driving. Without the cloud the window costs a handful of body transforms per frame:

### The viewer fault — root cause: an NVIDIA driver GPU-scheduler exception

The crash was never an ostrich or application bug. The kernel log names it exactly:

```
NVRM: Xid (PCI:0000:01:00): 13, Graphics Exception: SKEDCHECK22_INVALIDATE_ACTIVE_QMD failed
NVRM: Xid 13, pid=..., name=python3, channel 0x...., Class 0000c7c0
```

**Xid 13** is a graphics-engine exception; `SKEDCHECK22_INVALIDATE_ACTIVE_QMD` is the GPU
*scheduler* failing to invalidate an **active QMD** — the descriptor for a compute grid launch.
Class `0000c7c0` is the Ampere compute class. It fires when **CUDA graph launches and OpenGL
contend for the same GPU**, which is why `compute-sanitizer` finds nothing, why warp's per-launch
verification never flags a kernel (the fault is inside `wp.capture_launch`), and why it surfaces on
the *next* readback looking like a physics divergence.

It is not specific to this node: **stock `examples/helhest/lidar_teleop.py`, unpaused and actually
stepping, reproduces it in ~64 s.** Headless never faults at all.

Two changes remove the contention, and together they hold:

| configuration | fault after |
|---|---|
| Fast DDS, GL pinned to the dGPU | 169 segments (~7 s) |
| Zenoh, GL on dGPU | 1579 (~63 s) |
| Fast DDS, GL on Intel iGPU | 1505 (~60 s) |
| stock `lidar_teleop` | ~64 s |
| **Zenoh + GL on Intel iGPU** | **6003 segments / 4 min 12 s, clean — zero CUDA errors, zero Xid** |

1. **Zenoh instead of Fast DDS** (`ZENOH=0` reverts) — also what `helhest-singularity`'s README
   recommends for sim-only. The real robot cannot use it.
2. **Render on the Intel iGPU.** `__GLX_VENDOR_LIBRARY_NAME=nvidia` in the environment pins GL to
   the dGPU even though this laptop has an Intel Arc iGPU and the NVIDIA is a display-less 3D
   controller. Unsetting it leaves the dGPU doing compute only. Nothing is lost — ViewerGL's
   `ENABLE_CUDA_INTEROP` is False in this build, so GL never needed the CUDA device.
   `RenderingConfig.create_viewer` now does this itself for every ostrich GL run, so nothing is
   needed at the call site; the tmuxinator `igpu` pre-block is kept only so rviz and friends in
   the same windows get the same treatment. Repo-wide write-up:
   [`docs/getting-started/nvidia-gl-xid.md`](../../../docs/getting-started/nvidia-gl-xid.md).

**If it still bites:** the driver was upgraded on 2026-08-19 (`nvidia-open-dkms`
610.43.02 → 610.57.04) and 610.43.02 is still in `/var/cache/pacman/pkg/`, so a downgrade is a
clean reversible test:

```bash
sudo pacman -U /var/cache/pacman/pkg/nvidia-open-dkms-610.43.02-2-x86_64.pkg.tar.zst \
               /var/cache/pacman/pkg/nvidia-utils-610.43.02-2-x86_64.pkg.tar.zst   # then reboot
```

Watch for recurrences with `journalctl -k | grep SKEDCHECK22` — that is the ground truth, far
better than the CUDA 719 the application sees.

Ruled out along the way, each removed and re-tested, none the cause: the point cloud,
`log_contacts`, varying array length, CUDA-GL interop, VRAM, the mempool release threshold,
per-tick device allocation, rclpy entirely, terrain mesh size, the ray-cast (disabled, chunked, and
replaced with a native HFIELD collider), GPU idle starvation, `log_state`, and the loop structure.
**GPU load modulates time-to-fault heavily** — with `elevation_node` and RViz up for hours even the
headless node fell to 0.86× and faulted in ~5 s, against 0.96–0.98× and zero errors on a clean GPU
— so only compare timings at comparable machine state.

## Performance

Measured on an RTX A500 laptop GPU (4 GiB) — i.e. the floor, not the ceiling:

| | step time | real-time factor |
|---|---|---|
| no graph, dt=0.005 | 70 ms | 0.07× |
| no graph, dt=0.03 | 134 ms | 0.22× |
| **graph, dt=0.02** | **15.5 ms** | **1.29×** (the default) |
| graph, dt=0.05 | 15.5 ms | ~3.2× |

The solver is *launch-overhead* bound at Helhest's scale — 4 bodies through 16 Newton × 26 PCR
iterations of tiny kernels — which is why step time is flat in dt and why capturing a whole tick
into a CUDA graph is worth 12×. Collision against the 100k-triangle terrain mesh is only 1.3 ms;
the terrain is not the cost.

### Why dt = 0.02, and why it is not the compliance

Driving over a *perfectly flat* surface, any vertical motion is an artefact. Measured by
`contact_probe.py`:

| | z peak-to-peak | pitch p-p |
|---|---|---|
| analytic plane, dt=0.05 | **0.00 mm** | 0.000° |
| mesh, dt=0.05 | 18.5 mm | 2.14° |
| mesh, dt=0.02 | 1.9 mm | 0.27° |
| mesh, dt=0.005 | 0.15 mm | 0.02° |
| native HFIELD | tracks the mesh at every dt | |

**It is not compliance.** Two independent checks: parked on the mesh at dt=0.05 the robot is
*exactly* still (0.00 mm) — a compliant contact loaded by gravity would ring whether or not it was
moving; and sweeping `compliance.contact` over eight orders of magnitude (1e-12 … 1e-4) changes
nothing but the scatter. Restitution is off (`enable_restitution: False`), and the shapes' ke/kd/kf
are not read by this engine at all.

**It is frozen contact geometry within a step.** The contact Jacobian is built at the *previous*
pose while penetration is measured at the current one, so for one step the wheel rolls on a frozen
facet of chord `v·dt` and the pinned contact lifts it by the sagitta **(v·dt)² / 2R**:

| | predicted | measured |
|---|---|---|
| dt=0.05, v=1.75 | 10.9 mm | 18.5 mm |
| dt=0.02, v=1.75 | 1.75 mm | 1.94 mm |
| dt=0.005, v=1.75 | 0.11 mm | 0.15 mm |
| dt=0.05, v=0.88 | 2.73 mm | 2.86 mm |
| dt=0.05, v=0.44 | 0.68 mm | 0.84 mm |

So it scales as **dt² and v²**, both confirmed over ~3 decades. The dt=0.05/v=1.75 corner
overshoots ~2× because there the wheel also skips 1.46 cells per step, adding cell-crossing churn
on top of the sagitta. An analytic plane is exempt because a cylinder rolling on a plane has
translationally invariant contact geometry — freezing it for a step costs nothing.

Practical consequences: **halving the speed helps as much as halving dt**, so a slower
`plan_wmax` reduces jitter too; and a native heightfield collider would not fix this, because the
cause is temporal, not spatial.

Cell size only matters once the wheel crosses more than one cell per step. At dt=0.02 the wheel
advances 0.58 cells, so refining or coarsening the terrain changes nothing; at dt=0.05 it advances
1.46 and coarser cells roughly halve the jitter.

#### Why `examples/helhest/surface_drive.py` looks smooth

It jitters too — about 5.6× less — and what is left is invisible for a fourth reason:

| | dt | cell | adv/cell | z p-p | pitch p-p |
|---|---|---|---|---|---|
| this sim, old default | 0.05 | 0.06 | 1.46 | 24.2 mm | 4.34° |
| `surface_drive` | 0.03 | 0.236 | 0.22 | 4.3 mm | 0.61° |
| **this sim, now** | **0.02** | **0.06** | **0.58** | **1.9 mm** | **0.27°** |

`surface.obj` scales to 30×30 m on a 128×128 grid, i.e. **0.236 m cells** — the wheel stays well
inside one triangle per step — and it runs at **dt=0.03**. Those two compound to ~5×. Its surface
also has 1.49 m of genuine relief, so a 4 mm artefact is 0.3% of the height the robot legitimately
travels through.

The fourth reason is the amplifier: `surface_drive` has **no lidar**. You watch the robot body,
where 4 mm is sub-pixel. Here you watch a point cloud, and pitch is levered by range — at 10 m,
0.61° displaces the far end of the cloud by 11 cm, while 4.34° displaces it by 76 cm. The cloud
magnifies attitude error roughly a hundredfold, which is why this showed up in the Odin sim and
never in the GL demo.

At the current dt=0.02 default this sim is quieter than `surface_drive` itself.

### Contact stability

`rigid_gap` (the contact-*generation* margin), **not** `dt`, is what keeps this stable. The 0.2
used by `experiments/5_terrain_traversal` — a 12k-triangle mesh — makes each wheel here generate
contacts against far more of the 100k triangles than `contacts.max_per_world` can hold; the surplus
is dropped, the wheel penetrates, and driving into a pillar tunnels straight through it and then
diverges. Driving into the `pillars` world's 0.9 m block at 1.75 m/s:

| dt | gap | |
|---|---|---|
| 0.05 | 0.05 | exploded, z = −2.4 m |
| **0.05** | **0.01** | **stable — stopped by the pillar** (the default) |
| 0.05 | 0.005 | stable |
| 0.02 | 0.2 | exploded, passed *through* the pillar |
| 0.02 | 0.01 | stable |
| 0.01 / 0.005 | 0.2 | stable |

If it ever does diverge, `read_state()` raises immediately rather than letting a NaN pose reach the
ray-cast kernel — a NaN origin in the mesh BVH faults the CUDA context ("unspecified launch
failure") and kills the process somewhere unrelated to the cause.

In the loop with publishing and ray-casting, the node sustains ~0.96× real time. A cloud is
~26k points ≈ 310 kB, comfortably under the ~6 MB Ouster clouds that trigger the Fast DDS
fragmentation problem documented in `helhest_stack/ros/README.md`.

## Self-tests

```bash
# dynamics: settles on the terrain, all-positive drives +x, differential yaws the right way
python3 -m examples.helhest_junior.odin_sim.sim --world pillars

# where a step goes / achievable real-time factor
python3 -m examples.helhest_junior.odin_sim.bench --dt 0.01 0.02 0.03 --graph
```

## Known gaps

- **`ODIN_MOUNT_XYZ` is inferred, not measured.** z = 0.10 above the chassis origin comes from
  `footprint_robot_height: 0.45` and the 0.35 wheel radius, and it checks out (the robot settles
  with the device at exactly 0.45). x = 0.11 is just the front edge of the chassis box. Verify
  against the real mount TF before trusting absolute offsets — and note the self-filter box in
  `odin_elevation.params.yaml` is x ∈ [−0.05, 0.55], which reads oddly for a forward-facing device
  and may indicate the device frame's axes differ from the chassis'.
- **The accelerometer carries gravity only.** Nothing on this path integrates acceleration
  (`plan_mu_adapt` reads gyro z; the gravity anchor is moot with `icp_enable: false`), and
  differencing this solver's velocity would publish contact-impulse spikes rather than realism.
- **The cloud has no `offset_time` field.** `deskew_enable: false` on the Odin path, so nothing
  reads it. Add it if deskew is ever switched on.
- **The cloud is unorganized** (`height=1`), valid returns only.
