"""Resolve and install the immutable MarinSkyRL task environment."""

from __future__ import annotations

import shlex
from enum import StrEnum


MARINSKYRL_TASK_ROOT = "/app/vendor/skyrl"
MARINSKYRL_ACTIVATION_FILE = f"{MARINSKYRL_TASK_ROOT}/.iris-runtime-env"
MARINSKYRL_BOOTSTRAP_SCRIPT = "cloud/iris/bootstrap_runtime.sh"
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
    if strategy == "megatron":
        return RuntimeProfile.MEGATRON_EXPORT if checkpoint_export else RuntimeProfile.MEGATRON
    if strategy is None:
        return RuntimeProfile.MEGATRON_EXPORT if checkpoint_export else RuntimeProfile.MEGATRON
    raise ValueError(f"Unsupported training strategy: {strategy}")


def task_setup_script(profile: RuntimeProfile) -> str:
    """Install SkyRL's frozen profile and editable dependencies from the Marin workspace."""
    checkout = MARINSKYRL_TASK_ROOT
    activation_file = MARINSKYRL_ACTIVATION_FILE
    bootstrap_script = f"{checkout}/{MARINSKYRL_BOOTSTRAP_SCRIPT}"
    return f"""set -euo pipefail
checkout={shlex.quote(checkout)}
cd "$checkout"
bash {shlex.quote(bootstrap_script)} \
  "$checkout" \
  "$IRIS_VENV" \
  {shlex.quote(activation_file)} \
  {shlex.quote(profile.value)} \
  production
source {shlex.quote(activation_file)}
"""


def local_sandbox_preflight_script() -> str:
    """Require the pinned image's LOCAL toolchain before starting Ray workers."""
    return """set -eu
for tool in bwrap skopeo umoci; do
  command -v "$tool" >/dev/null || {
    echo "LOCAL sandbox toolchain is incomplete: missing $tool in the task image" >&2
    exit 1
  }
done
"""


def local_disk_setup_script(disk_root: str) -> str:
    """Provision ext4 tools and a private root in the task's run container."""
    return f"""set -euo pipefail
[ "$(id -u)" -eq 0 ] || {{ echo 'LOCAL disk quotas require a privileged root worker' >&2; exit 1; }}
if ! command -v mkfs.ext4 >/dev/null; then
  apt-get update
  apt-get install -y --no-install-recommends e2fsprogs
fi
mkdir -p -m 0700 -- {shlex.quote(disk_root)}
"""
