#!/usr/bin/env bash
# Source this file. Main LJK runtime/build environment.
_LJK_ENV_ROOT=/home/ljk/ljk
source /opt/ros/noetic/setup.bash || return 20
source /home/ljk/micromamba/etc/profile.d/conda.sh || return 21
conda activate GS-LIVM || return 22
if [[ "${LJK_SKIP_DEVEL:-0}" != "1" ]]; then
  [[ -f /home/ljk/ljk/devel/setup.bash ]] || { echo "Missing /home/ljk/ljk/devel/setup.bash" >&2; return 23; }
  source /home/ljk/ljk/devel/setup.bash || return 24
fi
# Keep the conda overlay runtime after the requested source order.
# Do NOT force /opt/ros/noetic/bin here: system ROS Python would inherit conda PYTHONPATH.
export ROS_DISTRO=noetic
export ROS_PYTHON_VERSION=3
export LJK_ENV_KIND=NOETIC_CONDA_GSLIVM_LJK
unset _LJK_ENV_ROOT
