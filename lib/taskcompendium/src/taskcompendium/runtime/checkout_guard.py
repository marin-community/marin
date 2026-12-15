# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fail-closed post-setup check that rejects solver Git checkouts leaking post-base history or remotes."""

import re
import shlex
from collections.abc import Iterable, Mapping

from shellbox.machine import Command, MachineSpec

from taskcompendium.models import EnvironmentRequirements

# Image-baked SWE repositories commonly live at /testbed even when spec.workdir is unset.
SWE_CHECKOUT_DIR = "/testbed"
CHECKOUT_GUARD_NAME = "taskcompendium-checkout-guard"
_GIT_OR_TESTBED_RE = re.compile(r"\bgit\b|/testbed(?=$|[\s'\"&;|)/])")

_CHECK_DIR_FUNCTION = """\
check_repo() {
  dir=$1
  [ -e "$dir/.git" ] || return 0
  git_cmd() {
    git -c 'safe.directory=*' -C "$dir" "$@"
  }
  base=$(git_cmd rev-parse --verify 'HEAD^{commit}') || {
    echo "git checkout leak check failed: cannot resolve HEAD in $dir" >&2
    return 1
  }
  remotes=$(git_cmd remote)
  if [ -n "$remotes" ]; then
    echo "git checkout leak check failed: configured remotes in $dir: $remotes" >&2
    return 1
  fi
  remote_cfg=$(git_cmd config --local --get-regexp '^remote\\.' 2>/dev/null || true)
  if [ -n "$remote_cfg" ]; then
    echo "git checkout leak check failed: remote config entries in $dir" >&2
    return 1
  fi
  bad_refs=$(git_cmd show-ref 2>/dev/null | awk '$2 ~ /^refs\\/(remotes|stash)(\\/|$)/ {print $2}')
  if [ -n "$bad_refs" ]; then
    echo "git checkout leak check failed: forbidden refs in $dir: $bad_refs" >&2
    return 1
  fi
  extra_refs=$(git_cmd rev-list --all --reflog --not "$base")
  if [ -n "$extra_refs" ]; then
    echo "git checkout leak check failed: commits beyond base reachable via refs or reflog in $dir" >&2
    return 1
  fi
  tmp=$(mktemp -d) || return 1
  trap 'rm -rf "$tmp"' EXIT
  git_cmd rev-list "$base" | LC_ALL=C sort -u > "$tmp/ancestors"
  git_cmd cat-file --batch-all-objects --batch-check='%(objecttype) %(objectname)' > "$tmp/objects"
  awk '$1 == "commit" {print $2}' "$tmp/objects" | LC_ALL=C sort -u > "$tmp/all_commits"
  extra_commits=$(LC_ALL=C comm -23 "$tmp/all_commits" "$tmp/ancestors")
  if [ -n "$extra_commits" ]; then
    echo "git checkout leak check failed: unreachable or packed commits beyond base in $dir" >&2
    return 1
  fi
  awk '$1 == "tag" {print $2}' "$tmp/objects" > "$tmp/all_tags"
  while IFS= read -r tag_oid; do
    [ -n "$tag_oid" ] || continue
    target=$(git_cmd rev-parse --verify "${tag_oid}^{commit}" 2>/dev/null || true)
    if [ -n "$target" ] && ! grep -qx "$target" "$tmp/ancestors"; then
      echo "git checkout leak check failed: tag object $tag_oid points outside base ancestry in $dir" >&2
      return 1
    fi
  done < "$tmp/all_tags"
  rm -rf "$tmp"
  trap - EXIT
}
"""


def checkout_leak_check_script(directories: Iterable[str]) -> str:
    """Build a POSIX sh script that fails closed if any checked-out Git repo leaks history or remotes."""
    unique_dirs = tuple(dict.fromkeys(d for d in directories if d))
    calls = "\n".join(f"check_repo {shlex.quote(directory)}" for directory in unique_dirs)
    return f"set -eu\n{_CHECK_DIR_FUNCTION}\n{calls}\n"


def requires_checkout_leak_guard(requirements: EnvironmentRequirements, spec: MachineSpec) -> bool:
    """Return True when a task's solver machine may contain a Git repository checkout."""
    if spec.workdir == SWE_CHECKOUT_DIR or requirements.working_directory == SWE_CHECKOUT_DIR:
        return True
    return any(_GIT_OR_TESTBED_RE.search(command) is not None for command in requirements.setup_commands)


def checkout_leak_check_command(
    spec: MachineSpec,
    *,
    timeout: float | None,
    user: str | None = None,
    env: Mapping[str, str] | None = None,
) -> Command:
    """Build the post-setup Command that verifies `/testbed` and the machine workdir have no leaked Git state."""
    directories = (SWE_CHECKOUT_DIR, *(d for d in (spec.workdir,) if d))
    script = checkout_leak_check_script(directories)
    return Command(
        ("/bin/sh", "-c", script, CHECKOUT_GUARD_NAME),
        cwd=spec.workdir or None,
        env=dict(env) if env else {},
        timeout=timeout,
        user=user,
    )
