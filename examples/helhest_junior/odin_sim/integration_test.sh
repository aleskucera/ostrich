#!/usr/bin/env bash
# Closed loop: our sim node + helhest_stack's real elevation_node, no hardware, no bag.
#
# Verifies the thing the whole exercise is for -- that the Odin pipeline cannot tell this
# simulator from the real driver: it maps, plans to a goal, and drives the virtual robot.
#
#   ~/projects/helhest-singularity/exec.sh bash <wt>/examples/helhest_junior/odin_sim/integration_test.sh
# No `set -u`: ROS's setup.bash reads unbound variables.

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WT="$(cd "$HERE/../../.." && pwd)"
STACK="${STACK:-$HOME/projects/helhest_stack}"
WORLD="${WORLD:-pillars}"
VIEWER="${VIEWER:-false}"
GOAL_X="${GOAL_X:-8.0}"
SIM_LOG=/tmp/odin_sim.log
ELEV_LOG=/tmp/odin_elev.log

# The sim and the pipeline need different PYTHONPATHs, so each gets its own subshell.
( source "$WT/odin_env.sh" && exec python3 -m examples.helhest_junior.odin_sim.node \
    --ros-args -p world:="$WORLD" -p viewer:="$VIEWER" ) >"$SIM_LOG" 2>&1 &
SIM=$!

# Two overrides work around bugs in helhest_stack that this simulator is the first thing to hit.
# Both fixes belong in that repo; they are overridden here so this test exercises the sim.
#
# joint_states_topic is aimed at a dead topic: elevation_node.py:1212 calls
# joint_states_to_model() but never imports it (only condition_command, in_flight_history,
# JOINT_NAMES, to_engine_order are imported from helhest.control.command), so the node dies with
# NameError on the first /joint_states message. Nothing on the Odin path publishes that topic on
# the real robot, which is why it has stayed hidden. Pointing it somewhere nobody publishes keeps
# the callback from ever firing -- and needs no quoting, unlike the empty string that would
# "disable" it, which does not survive being re-parsed inside bash -c '...'. Cost: the MPPI
# rollouts lose their realized-wheel seed and replan from wheels-at-rest each frame.
#
# plan_batch 4095, not the node's 4096 default: odin_elevation.params.yaml sets plan_n_mu: 3,
# MppiGpu requires n_mu to divide the batch, and nothing in helhest_stack sets a batch that
# satisfies it -- so that params file as committed cannot start the node. 4095 is what its own
# comment intends ("candidates drop 4096 -> 1365" = 4095/3).
( source "$STACK/ros/dev-shell.sh" \
  && export PYTHONPATH="$STACK/ros/helhest_stack_ros:$PYTHONPATH" \
  && export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
  && exec python3 -m helhest_stack_ros.elevation_node --ros-args \
       --params-file "$STACK/ros/odin/odin_elevation.params.yaml" \
       -p use_sim_time:=true \
       -p plan_batch:=4095 \
       -p joint_states_topic:=/unused_by_sim ) >"$ELEV_LOG" 2>&1 &
ELEV=$!

trap 'kill $SIM $ELEV 2>/dev/null; wait 2>/dev/null' EXIT
source "$WT/odin_env.sh"   # for ros2 in this shell

echo "== waiting for both nodes (up to 180 s) =="
for _ in $(seq 1 180); do
    have_sim=$(ros2 topic list 2>/dev/null | grep -c /odin1/cloud_raw)
    have_elev=$(ros2 topic list 2>/dev/null | grep -c elevation_local)
    [ "$have_sim" -ge 1 ] && [ "$have_elev" -ge 1 ] && break
    if ! kill -0 $SIM 2>/dev/null; then echo "SIM DIED:"; tail -25 "$SIM_LOG"; exit 1; fi
    if ! kill -0 $ELEV 2>/dev/null; then echo "ELEVATION DIED:"; tail -25 "$ELEV_LOG"; exit 1; fi
    sleep 1
done
echo "sim=$have_sim elevation=$have_elev"

echo
echo "== does the pipeline consume our cloud and produce maps? =="
for t in /elevation_local /elevation_global /accumulated_map; do
    printf '%-20s ' "$t"
    timeout 20 ros2 topic hz "$t" 2>/dev/null | grep -m1 "average rate" || echo "NO DATA"
done

echo
echo "== send a goal and see if it plans + actuates =="
ros2 topic pub -1 /goal_pose geometry_msgs/msg/PoseStamped \
    "{header: {frame_id: map}, pose: {position: {x: $GOAL_X, y: 0.0}, orientation: {w: 1.0}}}" \
    >/dev/null 2>&1

for t in /planned_path /cmd_joints; do
    printf '%-20s ' "$t"
    timeout 20 ros2 topic hz "$t" 2>/dev/null | grep -m1 "average rate" || echo "NO DATA"
done

echo
echo "== did the robot actually move toward the goal? =="
X0=$(timeout 5 ros2 topic echo /odin1/odometry --once --field pose.pose.position.x 2>/dev/null | head -1)
sleep 20
X1=$(timeout 5 ros2 topic echo /odin1/odometry --once --field pose.pose.position.x 2>/dev/null | head -1)
echo "odom x: $X0 -> $X1  (goal x = $GOAL_X)"

echo
echo "== sim log ==";  tail -4 "$SIM_LOG"
echo "== elevation log ==";  tail -15 "$ELEV_LOG"
