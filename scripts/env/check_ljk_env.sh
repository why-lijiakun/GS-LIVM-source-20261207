#!/usr/bin/env bash
set -Eeo pipefail
source /home/ljk/ljk/scripts/env/activate_ljk.sh
printf 'LJK_ENV_KIND=%s
' "$LJK_ENV_KIND"
printf 'ROS_DISTRO=%s
' "$ROS_DISTRO"
printf 'CONDA_PREFIX=%s
' "$CONDA_PREFIX"
printf 'roscore=%s
' "$(command -v roscore)"
printf 'roslaunch=%s
' "$(command -v roslaunch)"
printf 'rosbag=%s
' "$(command -v rosbag)"
printf 'python3=%s
' "$(command -v python3)"
python3 -c 'import sys, torch; print("ML_PYTHON", sys.version.split()[0], "TORCH", torch.__version__)'
/home/ljk/ljk/scripts/env/run_ros_system_python.sh -c 'import sys, rosbag, rospy; print("ROS_PYTHON", sys.version.split()[0], rosbag.__file__)'
rospack find gslivm
rospack find fast_livo
test -x /home/ljk/ljk/devel/lib/gslivm/livo_node
test -x /home/ljk/ljk/devel/lib/fast_livo/fastlivo_mapping
echo LJK_ENV_CHECK_OK
