"""Resolve the pinned task image and provision the selected runtime."""

from __future__ import annotations

import shlex
from enum import StrEnum


MARINSKYRL_TASK_ROOT = "/app/vendor/skyrl"
CHECKPOINT_EXPORT_ENTRYPOINT = "skyrl_train.entrypoints.checkpoint_export"
# Ray requires the exact Python patch version on every node. Use one multi-arch
# task image digest so a gang cannot mix cached versions of the mutable tag.
IRIS_TASK_IMAGE = (
    "ghcr.io/marin-community/iris-task@sha256:13519c59442bd70ed5ec2902869f15094992d6849d7e34e353f1338dec7ff5f8"
)


class RuntimeProfile(StrEnum):
    """Locked dependency set installed for training or checkpoint conversion."""

    MEGATRON = "megatron"
    MEGATRON_EXPORT = "megatron-export"
    HUB_PUBLISH = "hub-publish"

class RuntimeMode(StrEnum):
    TRAINING = "training"
    CHECKPOINT_EXPORT = "checkpoint-export"


def runtime_profile_for_strategy(
    strategy: str | None,
    *,
    mode: RuntimeMode = RuntimeMode.TRAINING,
) -> RuntimeProfile:
    """Return the locked dependency profile for a trainer strategy."""
    checkpoint_export = mode is RuntimeMode.CHECKPOINT_EXPORT
    if strategy in (None, "megatron"):
        return RuntimeProfile.MEGATRON_EXPORT if checkpoint_export else RuntimeProfile.MEGATRON
    raise ValueError(f"Unsupported training strategy: {strategy}")


def task_setup_command(profile: RuntimeProfile) -> str:
    """Return the Iris setup invocation for the selected frozen profile."""
    return shlex.join(("bash", f"{MARINSKYRL_TASK_ROOT}/cloud/iris/setup_task_runtime.sh", profile.value))


def local_disk_setup_script() -> str:
    """Return shell setup installing the XFS quota tools the verified pool requires.

    The pool creates and validates the disk root itself at factory construction
    (absolute path, ownership, mode, prjquota mount and quota enforcement), so
    the script only installs missing host tools.
    """
    return """set -euo pipefail
if ! command -v xfs_quota >/dev/null; then
  apt-get update
  apt-get install -y --no-install-recommends xfsprogs
fi
"""
