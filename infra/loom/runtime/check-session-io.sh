#!/usr/bin/env bash
# The deploy renders the systemd and Docker limits into this check.
set -euo pipefail

if (( $# > 1 )); then
  echo "usage: check-session-io [session-container]" >&2
  exit 2
fi

read -r major minor < <(stat -Lc '%t %T' '${LOOM_BOOT_DISK_DEVICE}')
device=$(printf '%d:%d' "0x$major" "0x$minor")
slice=$(systemctl show --property=ControlGroup --value '${LOOM_SESSION_SLICE}')
cgroup_root=/sys/fs/cgroup

check_limits() {
  local group=$1 reads=$2 writes=$3
  local actual
  actual=$(awk -v device="$device" '$1 == device { print; exit }' "$cgroup_root$group/io.max")
  if [[ " $actual " != *" riops=$reads "* || " $actual " != *" wiops=$writes "* ]]; then
    echo "$group: expected $device riops=$reads wiops=$writes, found ${actual:-no limit}" >&2
    return 1
  fi
  echo "$group: $actual"
}

if [[ -z "$slice" ]]; then
  echo "session slice has no active cgroup" >&2
  exit 1
fi
check_limits "$slice" '${LOOM_SLICE_READ_IOPS}' '${LOOM_SLICE_WRITE_IOPS}'
if (( $# == 0 )); then
  exit 0
fi

pid=$(docker inspect --type container --format '{{.State.Pid}}' "$1")
if [[ "$pid" == 0 ]]; then
  echo "$1: container is stopped" >&2
  exit 1
fi
group=$(awk -F: '$1 == "0" { print $3 }' "/proc/$pid/cgroup")
child=${group#"$slice"/}
scope=${child%%/*}
if [[ "$group" != "$slice/"* || "$scope" != docker-*.scope ]]; then
  echo "$1: cgroup $group is outside $slice" >&2
  exit 1
fi
check_limits "$slice/$scope" '${LOOM_SESSION_READ_IOPS}' '${LOOM_SESSION_WRITE_IOPS}'
