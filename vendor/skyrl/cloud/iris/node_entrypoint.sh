#!/usr/bin/env bash

set -euo pipefail

config="$1"
shift

cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
app_dir="$(cd ../.. && pwd)"
source cloud/iris/load_runtime_environment.sh
load_runtime_environment "$(skyrl_task_runtime_file)"

python "$app_dir/experiments/post_training/nccl_transport_probe.py" \
  --mode gate --gate-coverage all-gpus "$@"

controller=(python cloud/iris/task_runtime.py --config "$config" --environment-prepared)

# Privileged pods can expose the host cgroup v2 root. Ray reads memory.current
# and memory.max at the mount root, so give the controller and its children a
# private view rooted at this task. Keep the subtree writable for nested sandboxes.
if [[ -w /sys/fs/cgroup && -f /sys/fs/cgroup/cgroup.controllers && ! -e /sys/fs/cgroup/memory.current ]]; then
  task_group=$(sed -n 's|^0::/|/sys/fs/cgroup/|p' /proc/self/cgroup)
  if [[ -n "$task_group" && -f "$task_group/memory.current" ]]; then
    exec unshare --mount --cgroup --propagation private bash -ec '
      mount -n -t cgroup2 -o nosuid,nodev,noexec none /sys/fs/cgroup
      exec "$@"
    ' -- "${controller[@]}"
  fi
fi
exec "${controller[@]}"
