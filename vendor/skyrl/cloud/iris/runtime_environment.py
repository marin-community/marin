"""Resolve and install the immutable MarinSkyRL task environment."""

from __future__ import annotations

import shlex
from enum import StrEnum


MARINSKYRL_TASK_ROOT = "/app/vendor/skyrl"
CHECKPOINT_EXPORT_ENTRYPOINT = "skyrl_train.entrypoints.checkpoint_export"
# Ray requires the exact Python patch version on every node. Use one multi-arch
# task image digest so a gang cannot mix cached versions of the mutable tag.
IRIS_TASK_IMAGE = (
    "ghcr.io/marin-community/iris-task@sha256:867a7158fbfa8d95ffe137bfb3b768f8557c51e7224d6f50db7c0df271b58b14"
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


LOCAL_SANDBOX_TOOLS = ("bwrap", "skopeo", "umoci")


def local_sandbox_preflight_script() -> str:
    """Return the setup script that gates Ray startup on the LOCAL toolchain.

    The check itself runs when Iris executes this script as a job setup step,
    before the driver command.
    """
    return f"""set -eu
for tool in {' '.join(LOCAL_SANDBOX_TOOLS)}; do
  command -v "$tool" >/dev/null || {{
    echo "LOCAL sandbox toolchain is incomplete: missing $tool in the task image" >&2
    exit 1
  }}
done
"""
