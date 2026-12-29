#!/bin/bash
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
#
# Container entry point for one owner's Loom. It starts as root in a Kata VM, drops every
# privilege, and becomes the Loom server.
set -euo pipefail

# The image PATH starts with directories in the home volume, which agents can write. Root must not
# search them.
app_path=$PATH
PATH=/usr/sbin:/usr/bin

# bubblewrap mounts a new /proc for each sandboxed command. The kernel refuses that mount while
# the container runtime masks parts of /proc. The masks protect a shared kernel, and this kernel
# belongs to one pod.
awk '$2 ~ "^/proc/" {print $2}' /proc/mounts | sort -r | while read -r mask; do
  umount "$mask"
done

# A new volume is owned by root.
chown app:app /home/app

# Loom trusts loopback callers as the machine owner, so it must listen on loopback only.
exec setpriv --reuid app --regid app --clear-groups \
  --bounding-set=-all --inh-caps=-all --no-new-privs -- \
  env PATH="$app_path" bash -euc 'loom config set server.auto_adopt true
exec tini -- loom-entrypoint loom server run --addr 127.0.0.1:7878'
