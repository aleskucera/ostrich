# Where the ROS pipeline is suboptimal

> **Update (2026-08-22): the arena is now walled, and it changes the picture.**
> `world.perimeter()` closes each world at its heightmap extent, added in the SIM
> only (`bounding_walls=True`), so the planner must perceive the boundary through
> the Odin sweeps and the privileged baselines stay comparable (verified: gap 160
> vs 160.7 +- 0.6, ridge 237 vs 234.7 +- 1.2 -- unchanged). Nothing escapes any
> more, and the mapping starvation goes with it (map messages 85 -> 1726, i.e.
> back to the full 14.4 Hz).
>
> | world | before walls | after walls |
> |---|---|---|
> | pillars | left the map, wandered | **reached, 0.298 m, 51 s** |
> | ridge | left the map at 15 s | parked on goal: true 0.542, est 0.30, believes arrived |
> | pocket | (never escaped) | parked on goal: true 0.616, est 0.30, believes arrived |
> | gap | left the map at 7 s | stays in, **cannot thread the gap** |
>
> So section 1's off-world escape is fixed at the source, and what it was hiding
> is now visible: `gap` is the one world the pipeline genuinely fails, closing to
> 5.6 m, backing off and stalling 13.2 m out with `min_clear` 0.05. The plan
> instability of section 1 is still real and is the obvious next thread.
>
> Three of four now park within 0.30 m *of their own estimate* -- the scoring
> point of section 2 is what stops them counting as reached, not the robot.

Closed-loop runs of the full Odin pipeline (ostrich sim + simulated Odin sweeps +
`elevation_node` mapping/localisation/MPPI) scored against ground truth by
`ros_eval.sh`. Contrast harness: `planner_eval.py`, same planner and same ostrich
vehicle but handed a **perfect pose and the true heightmap**.

**The worlds are not the problem.** With privileged state the planner solves all
six, reproducibly: **1511.7 ± 2.3 frames, 18/18 reached** over `--repeat 3`
(noise floor 0.15%). Anything the ROS loop fails at is perception, localisation,
control or the harness -- not the map and not the physics.

## 1. The robot drives off the world (harness-invalidating; now detected)

The dominant failure. Ground-truth track, pillars:

```
t= 11.0s  x=8.06  y= 2.50      heading for the goal (15, 0)
t= 21.6s  x=8.46  y= 2.60      stalls, then veers +y
t= 29.0s  x=10.23 y= 8.85      OFF the terrain (world spans y -5..5)
t=148.8s  x=19.40 y=120.42     still driving, ~0.94 m/s, 120 m off-world
```

It does not fall. It keeps driving at a steady ~1 m/s, which means the
**heightfield collider clamps to its edge value beyond the field while the ray
cast does not**: the robot rolls on phantom ground with an empty lidar. The
elevation node then rejects 100% of sweeps --

```
1904 x  "crop/self-filter removed all points — check bounds."   (pillars)
   0 x  the same warning                                        (pocket)
```

-- so the map starves (271 published maps instead of 2171, ~1.8 Hz vs 14.5 Hz),
localisation dead-reckons, and drift reaches 5-9 m. **That drift is a
consequence, not the cause.** Every number after the departure is meaningless.

How often, and how fast:

| world | left the map | at | drift when it left |
|---|---|---|---|
| gap | yes | **6.9 s** | 0.19 m |
| ridge | yes | **15.2 s** | 0.05 m |
| pillars | sometimes | ~25 s | 0.17 m |

Drift is *small* at the moment of departure, so this is not a localisation
failure -- the robot is being steered out of bounds while it still knows exactly
where it is.

### Why it steers out: the planner plans off the world

`planned_path` at the moment of failure on gap (opening is |y| < 0.9 at x = 6.0,
goal (11, 0), world ends at y = -5):

```
t=0.9   plan ends (4.99,  0.09)   correctly threading the gap
t=1.7   plan ends (5.85,  0.12)   still through
t=2.5   plan ends (3.50,  3.09)   flips: around, upward
t=2.9   plan ends (3.75, -3.72)   flips again: around, downward
t=3.3   plan ends (4.90,  0.18)   back through the gap
t=3.7   plan ends (2.86, -4.15)   locks onto "around"
t=6.1   plan ends (3.97, -7.11)   OUTSIDE the world
t=8.1   robot at y = -5.94, gone
```

Two compounding defects:

1. **Plan instability at the decision point.** The planner oscillates between
   homotopy classes -- through the gap / around-up / around-down / through -- on
   consecutive replans instead of committing, then settles on "around".
2. **Unknown space is free.** `plan_obstacle_step_m` defaults to `0.0` and is not
   set in the params file, and `CostToGo.compute`'s own docstring says the
   `measured` mask is *"read ONLY by the obstacle_step_m gate"*. With the gate
   off the mask is never consulted, so never-observed cells are ordinary
   drivable terrain (height from the blind-cell inpaint). That is why "around"
   is on the menu at all, and why the chosen path ends at y = -7.

Fix (2) and "around" becomes infeasible, so (1) can no longer throw the robot off
the map. (1) is worth fixing on its own -- flip-flopping between routes is bad
behaviour even inside a bounded world.

### Refuted along the way (do not re-derive)

* **Phantom walls closing the gap.** The map does invent cells (see section 3),
  but the mapped opening measures **1.62 m** against the **1.16 m** the planner
  needs (robot half-width 0.28 + `plan_robust_margin_m` 0.30). The gap is
  passable in the map, and the planner does initially plan through it.
* **`/cmd_joints` wheel mapping.** The sim matches by joint name, both name
  tuples are identical up to ordering, and the "lacks" warning never fires.
* **Short routing horizon causing the failure.** Real and structural (section 4),
  but `pocket` -- the world built to defeat short-horizon routing -- was
  navigated correctly twice.

## 2. "Failure" is often the scoring threshold, not the robot

The pipeline stops when **its own estimate** is within `plan_reach_radius` 0.3 m.
Truth then lands at 0.3 m plus the localisation error, so a truth-side `< 0.3`
test scores a success as a failure:

| run | truth closest | est_dist | drift | est believed it arrived |
|---|---|---|---|---|
| pillars | 0.318 | 0.30 | 0.17 | yes |
| pocket r1 | 0.635 | 0.30 | 0.23 | yes |
| pocket r2 | 0.591 | 0.30 | 0.21 | yes |

All three navigated their world and parked on the goal. A 32-64 cm miss by a 1 m
robot is a success. Score `closest`, or reach at ~0.5 m, and report the
estimate-space stop separately -- do not use truth `< 0.3`.

## 3. One in five observed wall cells is invisible to the planner

Binning the published `accumulated_map` onto the world's own grid. `wall_recall`
over *all* walls is unfair (the robot only passes near some), so the number that
matters is recall among cells it actually observed:

| world | coverage | wall cells seen | **recall among observed** | phantom wall cells |
|---|---|---|---|---|
| pillars | 0.325 | 0.228 | **0.743** | 385 |
| gap | 0.172 | 0.248 | **0.825** | 206 |
| ridge | 0.133 | 0.098 | **0.826** | 156 |

So 17-26% of the wall cells the lidar *did* see never reach the map as obstacles
(threshold z >= 0.5 m on a 1.0 m wall), and every run invents 150-400 wall cells
that are not there. Both directions are worth chasing: missed walls are a
collision risk, phantom walls block feasible routes.

## 4. Routing horizon is shorter than every goal

`elevation_node` logs `win_m=12.0 route_m=16.0`: the MPPI window is +-6 m and the
cost-to-go routing window +-8 m, both **robot-centred**. Every world's goal is
further away than that (gap 11, ridge 9.4, pocket 9, bumpy 14, pillars 15,
slalom 17 m), and `_goal_cell_kernel` **clamps** an out-of-window goal onto the
window edge:

```python
goal_rc[0] = wp.clamp(int((goal_xy[1] - ymin) / resolution), 0, height - 1)
goal_rc[1] = wp.clamp(int((goal_xy[0] - xmin) / resolution), 0, width - 1)
```

So for most of every run the planner is routing to a pseudo-goal on the window
boundary, re-planning as the window slides. That is a legitimate receding-horizon
design, and it is a real structural difference from the privileged harness, which
solves cost-to-go on the **whole scene grid**. Not shown to cause any failure
here -- `pocket`, the world explicitly designed to defeat short-horizon routing,
was navigated correctly twice. Listed so nobody re-derives it.

## Reproducing

```bash
cd /local/kuceral4/projects/ostrich-odinsim
bash examples/helhest_junior/odin_sim/ros_eval.sh pillars      # one world, ~3 min
REPEAT=2 bash examples/helhest_junior/odin_sim/ros_eval.sh     # all six
```

Per-run logs land in `/tmp/ros_eval_{sim,elev,mon}_<world>_r<n>.log` and the
ground-truth track in `/tmp/ros_eval_track_<world>.npy`.

Three environment traps, all fixed in the scripts but worth knowing: `exec.sh`
only bind-mounts `$HELHEST_MOUNT`, so without `HELHEST_MOUNT=/local/kuceral4` the
container has no warp, no helhest and no `dev-shell.sh`; the monitor must run in
helhest's dev-shell because `/opt/ros`'s python lacks `h5py`; and a readiness gate
cannot scrape the sim log for "Simulating" because tqdm disables itself on a
non-tty (the monitor arbitrates startup instead).
