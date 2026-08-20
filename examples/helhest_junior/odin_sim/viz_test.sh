#!/usr/bin/env bash
# Checks the two visualization paths: ground-truth topics for RViz, and the GL reality window.
# No `set -u`: ROS's setup.bash reads unbound variables.
#
#   ~/projects/helhest-singularity/exec.sh bash <wt>/examples/helhest_junior/odin_sim/viz_test.sh

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WT="$(cd "$HERE/../../.." && pwd)"
LOG=/tmp/odin_viz.log
VIEWER="${VIEWER:-false}"

source "$WT/odin_env.sh"

python3 -m examples.helhest_junior.odin_sim.node --ros-args \
    -p world:=pillars -p viewer:="$VIEWER" >"$LOG" 2>&1 &
NODE=$!
trap 'kill $NODE 2>/dev/null; wait $NODE 2>/dev/null' EXIT

for _ in $(seq 1 120); do
    ros2 topic list 2>/dev/null | grep -q /gt/robot && break
    if ! kill -0 $NODE 2>/dev/null; then echo "NODE DIED:"; tail -30 "$LOG"; exit 1; fi
    sleep 1
done

echo "== ground-truth topics =="
ros2 topic list | grep -E "^/gt/" || echo "NONE"

echo
printf '%-16s ' "/gt/robot"
timeout 8 ros2 topic hz /gt/robot 2>/dev/null | grep -m1 "average rate" || echo "NO DATA"
printf '%-16s ' "/gt/terrain"
timeout 8 ros2 topic echo /gt/terrain --once --field width 2>/dev/null | head -1 || echo "NO DATA"

echo
echo "== TF tree: truth and estimate must both resolve from world_gt =="
timeout 12 ros2 run tf2_ros tf2_echo world_gt base_gt 2>/dev/null | grep -m1 -A3 "Translation" \
    || echo "world_gt -> base_gt NOT FOUND"
echo "-- frames present:"
timeout 10 ros2 topic echo /tf --once --field transforms[0].child_frame_id 2>/dev/null | head -1
timeout 6 ros2 topic echo /tf_static --once 2>/dev/null | grep -E "child_frame_id" | head -4

echo
echo "== marker count (chassis boxes + wheels, read off the model) =="
timeout 10 ros2 topic echo /gt/robot --once 2>/dev/null | grep -c "ns: robot_gt"

echo
echo "== node log =="
tail -5 "$LOG"
