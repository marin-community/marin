"""Resolve and install the immutable MarinSkyRL task environment."""

from __future__ import annotations

import shlex
from enum import StrEnum

from rigging.redaction import is_credential_env_var
from rigging.secrets import get_secret, list_secret_names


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
    LEVANTER = "levanter"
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
    if strategy == "levanter" and not checkpoint_export:
        return RuntimeProfile.LEVANTER
    if strategy in (None, "megatron"):
        return RuntimeProfile.MEGATRON_EXPORT if checkpoint_export else RuntimeProfile.MEGATRON
    raise ValueError(f"Unsupported training strategy: {strategy}")


def task_setup_command(profile: RuntimeProfile) -> str:
    """Return the Iris setup invocation for the selected frozen profile."""
    return shlex.join(("bash", f"{MARINSKYRL_TASK_ROOT}/cloud/iris/setup_task_runtime.sh", profile.value))


def forward_environment(names: tuple[str, ...], secrets: dict[str, str]) -> dict[str, str]:
    variables = {}
    mounted = list_secret_names()
    for name in names:
        value = get_secret(name)
        if value is None:
            raise ValueError(f"Missing forwarded environment variables: {name}")
        target = secrets if name in mounted or name in secrets or is_credential_env_var(name, value) else variables
        target[name] = value
    return variables
