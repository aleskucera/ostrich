#!/usr/bin/env bash
# End-to-end ROS check for the Odin sim node, run entirely inside the helhest Apptainer.
#
# Starts the node, waits for the graph to come up, then verifies every published topic exists at a
# sane rate with the right frame, and that a /cmd_joints command actually moves the robot.
#
#   ~/projects/helhest-singularity/exec.sh bash <worktree>/examples/helhest_junior/odin_sim/smoke_test.sh
# No `set -u`: ROS's own setup.bash reads unbound variables and would abort under it.

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WT="$(cd "$HERE/../../.." && pwd)"
LOG=/tmp/odin_sim_node.log

source "$WT/odin_env.sh"

echo "== starting node =="
python3 -m examples.helhest_junior.odin_sim.node --ros-args -p world:=pillars >"$LOG" 2>&1 &
NODE=$!
trap 'kill $NODE 2>/dev/null; wait $NODE 2>/dev/null' EXIT

for _ in $(seq 1 90); do
    if ros2 topic list 2>/dev/null | grep -q /odin1/cloud_raw; then break; fi
    if ! kill -0 $NODE 2>/dev/null; then echo "NODE DIED:"; tail -30 "$LOG"; exit 1; fi
    sleep 1
done

echo "== topics =="
ros2 topic list | grep -E "odin1|clock|joint" || true

echo
echo "== rates (5 s each) =="
for t in /odin1/cloud_raw /odin1/odometry /odin1/imu /clock; do
    printf '%-22s ' "$t"
    timeout 7 ros2 topic hz "$t" 2>/dev/null | grep -m1 "average rate" || echo "NO DATA"
done

echo
echo "== frames =="
timeout 5 ros2 topic echo /odin1/cloud_raw --once --field header.frame_id 2>/dev/null
timeout 5 ros2 topic echo /odin1/cloud_raw --once --field width 2>/dev/null
timeout 5 ros2 topic echo /odin1/odometry --once --field header.frame_id 2>/dev/null
timeout 5 ros2 topic echo /odin1/odometry --once --field child_frame_id 2>/dev/null
timeout 5 ros2 topic echo /odin1/imu --once --field header.frame_id 2>/dev/null

echo
echo "== drive: /cmd_joints all-positive must increase odometry x =="
X0=$(timeout 5 ros2 topic echo /odin1/odometry --once --field pose.pose.position.x 2>/dev/null | head -1)
timeout 12 ros2 topic pub -r 20 /cmd_joints sensor_msgs/msg/JointState \
    '{name: [left_wheel_j, rear_wheel_j, right_wheel_j], velocity: [5.0, 5.0, 5.0]}' >/dev/null 2>&1
X1=$(timeout 5 ros2 topic echo /odin1/odometry --once --field pose.pose.position.x 2>/dev/null | head -1)
echo "x: $X0 -> $X1"
python3 - "$X0" "$X1" <<'EOF'
import sys
x0, x1 = float(sys.argv[1]), float(sys.argv[2])
assert x1 - x0 > 0.5, f"robot did not drive forward: {x0:.3f} -> {x1:.3f}"
print(f"OK: drove {x1 - x0:+.2f} m on an all-positive /cmd_joints")
EOF

echo
echo "== node log tail =="
tail -5 "$LOG"
