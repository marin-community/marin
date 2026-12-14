# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Task credential validation and per-attempt secret files."""

import hashlib
import os
from collections.abc import Mapping, Sequence
from itertools import chain
from pathlib import Path

from rigging.redaction import contains_classic_github_pat, is_credential_env_var
from rigging.secrets import (
    AWS_CREDENTIAL_PROCESS_FILENAME,
    COREWEAVE_SECRET_NAMES,
    render_aws_credential_process_ini,
    secret_file_contents,
)

from iris.rpc import job_pb2

WORKER_SECRETS_ROOT = Path(f"/dev/shm/iris-secrets-{os.getuid()}")
VM_WORKER_SECRETS_ROOT = Path("/dev/shm/iris-secrets-0")
AWS_STORAGE_CREDENTIALS_FILENAME = ".aws-storage-credentials"
IRIS_ENABLE_INSECURE_SECRET_ENV = "IRIS_ENABLE_INSECURE_SECRET"
_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes"})


def insecure_secret_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True when ``IRIS_ENABLE_INSECURE_SECRET`` is set to a truthy value."""
    source = os.environ if env is None else env
    raw = source.get(IRIS_ENABLE_INSECURE_SECRET_ENV, "")
    return raw.strip().lower() in _TRUTHY_ENV_VALUES


def format_insecure_secret_error(
    *,
    secret_names: Sequence[str] = (),
    cluster_flag: str = "--cluster=<cluster>",
) -> str:
    """Return a concise migration message when legacy plaintext secrets are blocked."""
    names_clause = f" ({', '.join(sorted(secret_names))})" if secret_names else ""
    return (
        f"Plaintext job secrets{names_clause} are disabled by default because they persist "
        "secret values in Iris job state.\n"
        "Store secrets in OpenBao and reference them at task startup instead:\n"
        f"  iris {cluster_flag} secret login\n"
        f"  iris {cluster_flag} secret put <name> KEY\n"
        f"  iris {cluster_flag} job run --secret-behavior isolate --secret-ref secret/tasks/users/me/<name> -- <cmd>\n"
        "Pass --secret-behavior isolate (or SecretBehavior.ISOLATE) to stop forwarding local RIGGING_SECRETS_DIR / "
        "HF_TOKEN / WANDB_API_KEY values.\n"
        "To opt in temporarily (for example on local/non-Kubernetes clusters or sandboxes), "
        f"set {IRIS_ENABLE_INSECURE_SECRET_ENV}=1 in the submitting environment."
    )


class InsecureSecretError(ValueError):
    """Raised when plaintext secrets are submitted without ``IRIS_ENABLE_INSECURE_SECRET``."""

    def __init__(self, secret_names: Sequence[str] = (), *, cluster_flag: str = "--cluster=<cluster>") -> None:
        self.secret_names = tuple(sorted(secret_names))
        super().__init__(format_insecure_secret_error(secret_names=self.secret_names, cluster_flag=cluster_flag))


def validate_task_credentials(env_vars: Mapping[str, str], secrets: Mapping[str, str]) -> None:
    """Reject disallowed credentials before a task environment is stored or distributed."""
    if any(contains_classic_github_pat(name, value) for name, value in chain(env_vars.items(), secrets.items())):
        raise ValueError("Classic GitHub PATs are prohibited. Use a fine-grained token or a GitHub App.")
    for name, value in env_vars.items():
        if is_credential_env_var(name, value):
            raise ValueError(
                f"Credential in env var {name!r}. Use --secret-ref (OpenBao) or EnvironmentSpec.secret_refs "
                f"(or legacy --secret NAME SOURCE with {IRIS_ENABLE_INSECURE_SECRET_ENV}=1)."
            )


def task_secret_values(environment: job_pb2.EnvironmentConfig) -> dict[str, str]:
    """Include explicit legacy storage env entries in native credential files.

    Submitter defaults arrive in the secrets map. Explicit CW env overrides
    retain their existing precedence for storage clients and output uploaders.
    """
    return {
        **environment.secrets,
        **{name: environment.env_vars[name] for name in COREWEAVE_SECRET_NAMES if name in environment.env_vars},
    }


def task_secret_files(values: Mapping[str, str], *, storage_directory: Path | None = None) -> dict[str, str]:
    """Prepare Secret files for a task container and optional isolated storage sidecar."""
    files = secret_file_contents(values)
    if storage_directory is not None and AWS_CREDENTIAL_PROCESS_FILENAME in files:
        files[AWS_STORAGE_CREDENTIALS_FILENAME] = render_aws_credential_process_ini(
            storage_directory / AWS_CREDENTIAL_PROCESS_FILENAME
        )
    return files


def worker_secret_root(cache_dir: Path) -> Path:
    """Separate workers sharing a host while retaining paths across restart."""
    worker_scope = hashlib.sha256(str(cache_dir.resolve()).encode()).hexdigest()[:16]
    return WORKER_SECRETS_ROOT / worker_scope


def write_task_secrets(values: Mapping[str, str], directory: Path, *, uid: int, gid: int) -> None:
    """Create owner-readable files on host tmpfs.

    The caller owns directory cleanup, including partial writes on failure.
    The directory must be outside bundles, caches and captured task outputs.
    """
    files = secret_file_contents(values)
    directory.mkdir(mode=0o700)
    for name, value in files.items():
        path = directory / name
        with open(path, "x", encoding="utf-8", opener=lambda path, flags: os.open(path, flags, 0o400)) as handle:
            handle.write(value)
        os.chown(path, uid, gid)
    os.chown(directory, uid, gid)
