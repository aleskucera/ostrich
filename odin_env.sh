# Source inside the helhest Apptainer to run the Odin sim node.
#   ~/projects/helhest-singularity/exec.sh bash -c 'source <wt>/odin_env.sh && python3 -m ...'
#
# Mirrors helhest_stack/ros/dev-shell.sh: ROS from the container, everything else
# injected via PYTHONPATH. The venv is NOT activated -- inside the container its
# python is a host symlink that cannot see the container's rclpy.
_WT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
_VENV_SITE=/home/kuceral4/projects/ostrich/.venv/lib/python3.12/site-packages
# The worlds come from helhest_stack (import-light: numpy only, no Warp).
_STACK_SRC=/home/kuceral4/projects/helhest_stack/src

source /opt/ros/jazzy/setup.bash
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST

# This worktree's ostrich/examples/newton come FIRST so the shared venv's editable
# install of the other checkout can never shadow them.
export PYTHONPATH="$_WT/src:$_WT:$_WT/third_party/newton:$_STACK_SRC:$_VENV_SITE${PYTHONPATH:+:$PYTHONPATH}"
