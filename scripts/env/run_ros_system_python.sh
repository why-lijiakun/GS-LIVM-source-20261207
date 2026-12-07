#!/usr/bin/env bash
set -Eeo pipefail
exec env -i \
  HOME=/home/ljk USER=ljk \
  PATH=/usr/bin:/bin:/usr/sbin:/sbin \
  PYTHONPATH=/opt/ros/noetic/lib/python3/dist-packages:/usr/lib/python3/dist-packages \
  ROS_DISTRO=noetic ROS_PYTHON_VERSION=3 \
  /usr/bin/python3 "$@"
