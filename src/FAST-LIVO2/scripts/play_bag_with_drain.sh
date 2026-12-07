#!/usr/bin/env bash

set -u

if [[ $# -lt 2 ]]; then
  echo "usage: $0 DRAIN_SECONDS ROSBAG_PLAY_ARGS..." >&2
  exit 2
fi

drain_seconds="$1"
shift

clean_pythonpath=""
old_ifs="$IFS"
IFS=:
for component in ${PYTHONPATH:-}; do
  case "$component" in
    */micromamba/*) ;;
    *)
      if [[ -z "$clean_pythonpath" ]]; then
        clean_pythonpath="$component"
      else
        clean_pythonpath="${clean_pythonpath}:$component"
      fi
      ;;
  esac
done
IFS="$old_ifs"

env PYTHONPATH="$clean_pythonpath" /opt/ros/noetic/bin/rosbag play "$@"
status=$?

if [[ $status -eq 0 ]]; then
  echo "rosbag playback complete; draining FAST-LIVO2 callbacks for ${drain_seconds}s"
  sleep "$drain_seconds"
fi

exit "$status"
