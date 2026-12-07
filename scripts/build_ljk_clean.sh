#!/usr/bin/env bash
set -eo pipefail
rm -rf /home/ljk/ljk/build /home/ljk/ljk/devel
export LJK_SKIP_DEVEL=1
source /home/ljk/ljk/scripts/env/activate_ljk.sh
unset LJK_SKIP_DEVEL
export ROS_PACKAGE_PATH=/opt/ros/noetic/share
export CMAKE_PREFIX_PATH=/home/ljk/micromamba/envs/GS-LIVM:/opt/ros/noetic
unset CATKIN_ENV_HOOK_WORKSPACE || true
cd /home/ljk/ljk
catkin_make -DCMAKE_BUILD_TYPE=Release -j2
source /home/ljk/ljk/scripts/env/activate_ljk.sh
test -x /home/ljk/ljk/devel/lib/gslivm/livo_node
test -x /home/ljk/ljk/devel/lib/fast_livo/fastlivo_mapping
/home/ljk/ljk/scripts/env/check_ljk_env.sh
if grep -RniE '/home/ljk/(RMGS|TSDF)|/mnt/[ef]/RMGS-SLAM-REPRO' /home/ljk/ljk/build/CMakeCache.txt /home/ljk/ljk/build/GS-LIVM/CMakeFiles/*/link.txt 2>/dev/null; then
  echo 'ERROR: foreign RMGS build dependency detected' >&2
  exit 91
fi
echo LJK_CLEAN_BUILD_OK
