#!/usr/bin/env bash
# Closed-loop score for the WHOLE Odin pipeline, one world per run.
#
# Same processes the sim-demo tmuxinator starts -- zenohd, the ostrich sim node,
# helhest_stack's elevation_node -- but headless, goal published by script, and
# scored against ground truth by ros_eval_monitor.py. Unlike planner_eval.py the
# planner gets NO privileged state here: it sees the map it built from simulated
# Odin sweeps, localised by drifting odometry.
#
#   ros_eval.sh                       # all six worlds
#   ros_eval.sh pillars pocket        # named worlds
#   RTF=3 ros_eval.sh                 # 3x faster than real time
#   ODOM_DRIFT=3 ros_eval.sh          # punish the localization
#
# Sim time is the unit, so RTF changes only how long you wait -- unless the
# pipeline cannot keep up at that speed, which is a real risk and why RTF is
# reported alongside the result.
set -uo pipefail

REPO=${REPO:-/local/kuceral4/projects/ostrich-odinsim}
STACK=${STACK:-/local/kuceral4/projects/helhest_stack}
EXEC_SH=${EXEC_SH:-/local/kuceral4/projects/helhest-singularity/exec.sh}
# exec.sh only bind-mounts HELHEST_MOUNT into the container. Without it none of
# /local/kuceral4 is visible inside, so warp, helhest and dev-shell.sh all vanish
# and every node dies on import. The tmuxinator sets this too.
export HELHEST_MOUNT=${HELHEST_MOUNT:-/local/kuceral4}
RTF=${RTF:-1.0}
ODOM_DRIFT=${ODOM_DRIFT:-1.0}
BUDGET=${BUDGET:-150}
REPEAT=${REPEAT:-1}
STARTUP=${STARTUP:-120}
WORLDS=${*:-"gap slalom pillars pocket ridge bumpy"}

DDS='export RMW_IMPLEMENTATION=rmw_zenoh_cpp && export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST'
ROS="source /opt/ros/jazzy/setup.bash && $DDS"
SIM_ENV="source \"$REPO/odin_env.sh\" && $DDS"
DEV="source \"$STACK/ros/dev-shell.sh\" && export PYTHONPATH=\"$STACK/ros/helhest_stack_ros:\$PYTHONPATH\" && $DDS"
# plan_batch / joint_states_topic are the documented helhest_stack fixups (see sim-demo.tmuxinator.yml)
ARGS="--ros-args --params-file $STACK/ros/odin/odin_elevation.params.yaml -p use_sim_time:=true \
 -p plan_batch:=4095 -p joint_states_topic:=/unused_by_sim"

# Verified teardown. A previous run left a sim node alive once and the next
# world hung for 300 s at warp init, so do not just fire pkill and hope.
cleanup() {
  pkill -f "odin_sim\.node" 2>/dev/null
  pkill -f "helhest_stack_ros\.elevation_node" 2>/dev/null
  for _ in $(seq 1 20); do
    pgrep -f "odin_sim\.node|helhest_stack_ros\.elevation_node" >/dev/null || break
    sleep 1
  done
  pkill -9 -f "odin_sim\.node" 2>/dev/null
  pkill -9 -f "helhest_stack_ros\.elevation_node" 2>/dev/null
  sleep 2
}

cleanup
pkill -f rmw_zenohd 2>/dev/null; sleep 1
$EXEC_SH bash -c "$ROS && ros2 run rmw_zenoh_cpp rmw_zenohd" >/tmp/ros_eval_zenoh.log 2>&1 &
sleep 6

echo "RTF=$RTF ODOM_DRIFT=$ODOM_DRIFT BUDGET=${BUDGET}s(sim)"
for rep in $(seq 1 "$REPEAT"); do
for w in $WORLDS; do
  tag="${w}_r${rep}"
  echo "--- $w (pass $rep/$REPEAT) ---"
  $EXEC_SH bash -c "$SIM_ENV && python3 -m examples.helhest_junior.odin_sim.node --ros-args \
      -p world:=$w -p odom_drift:=$ODOM_DRIFT -p viewer:=false -p real_time_factor:=$RTF" \
      >/tmp/ros_eval_sim_$tag.log 2>&1 &
  $EXEC_SH bash -c "$DEV && python3 -m helhest_stack_ros.elevation_node $ARGS" \
      >/tmp/ros_eval_elev_$tag.log 2>&1 &

  sleep 12   # nodes up, /clock ticking, first sweeps in the map

  start=$(date +%s)
  # DEV, not plain ROS: helhest.data imports h5py, which /opt/ros's python lacks.
  $EXEC_SH bash -c "$DEV && export PYTHONPATH=\"$REPO/examples/helhest_junior/odin_sim:\$PYTHONPATH\" && \
      python3 $REPO/examples/helhest_junior/odin_sim/ros_eval_monitor.py --world $w --budget $BUDGET --startup $STARTUP \
      --ros-args -p use_sim_time:=true" 2>/tmp/ros_eval_mon_$tag.log | grep '^RESULT' \
    || echo "  NO RESULT -- see /tmp/ros_eval_mon_$tag.log"
  echo "  wall $(( $(date +%s) - start ))s"
  cleanup
done
done
pkill -f rmw_zenohd 2>/dev/null
