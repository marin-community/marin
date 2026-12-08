# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Per-attempt secret bundle assembly and host tmpfs lifecycle for Iris tasks."""

import hashlib
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from rigging.secrets import (
    AWS_CREDENTIALS_FILENAME,
    AWS_SHARED_CREDENTIALS_FILE_ENV,
    COREWEAVE_SECRET_NAMES,
    SECRETS_DIR,
    SECRETS_DIR_ENV,
    has_coreweave_secret_pair,
    secret_file_contents,
    secret_file_environment,
)

from iris.cluster.credential_process import (
    CREDENTIAL_PROCESS_SCRIPT_FILENAME,
    TASK_TOKEN_FILENAME,
    credential_process_script_source,
    render_aws_credentials_ini,
)
from iris.cluster.runtime.sandbox import task_isolation
from iris.rpc import job_pb2

WORKER_SECRETS_ROOT = Path(f"/dev/shm/iris-secrets-{os.getuid()}")
VM_WORKER_SECRETS_ROOT = Path("/dev/shm/iris-secrets-0")
AWS_STORAGE_CREDENTIALS_FILENAME = ".aws-storage-credentials"


@dataclass(frozen=True, slots=True)
class TaskSecretBundle:
    """Resolved secret files, env defaults, and storage-sidecar projections for one task attempt."""

    files: dict[str, str]
    env_defaults: dict[str, str]
    storage_projection_items: tuple[tuple[str, str], ...] = ()

    def apply_env(self, env: dict[str, str]) -> None:
        """Apply secret mount path and default credential file locations to a task environment."""
        if not self.files:
            return
        env[SECRETS_DIR_ENV] = str(SECRETS_DIR)
        for name, value in self.env_defaults.items():
            env.setdefault(name, value)


def _uses_managed_storage_credentials(
    run_req: job_pb2.RunTaskRequest,
    *,
    controller_address: str | None,
    job_secrets: Mapping[str, str],
) -> bool:
    isolation = task_isolation(run_req.container_profile, run_req.egress_policy)
    return (
        bool(run_req.managed_storage_credentials)
        and isolation.include_task_token
        and bool(run_req.task_token)
        and bool(controller_address)
        and not has_coreweave_secret_pair(job_secrets)
    )


def _managed_storage_secret_files(
    *,
    controller_address: str,
    task_token: str,
    attempt_uid: str,
    storage_directory: Path | None = None,
) -> dict[str, str]:
    files = {
        CREDENTIAL_PROCESS_SCRIPT_FILENAME: credential_process_script_source(),
        TASK_TOKEN_FILENAME: task_token,
        AWS_CREDENTIALS_FILENAME: render_aws_credentials_ini(
            python_executable="python3",
            script_path=SECRETS_DIR / CREDENTIAL_PROCESS_SCRIPT_FILENAME,
            controller_address=controller_address,
            token_path=SECRETS_DIR / TASK_TOKEN_FILENAME,
            attempt_uid=attempt_uid,
        ),
    }
    if storage_directory is not None:
        files[AWS_STORAGE_CREDENTIALS_FILENAME] = render_aws_credentials_ini(
            python_executable=".venv/bin/python",
            script_path=storage_directory / CREDENTIAL_PROCESS_SCRIPT_FILENAME,
            controller_address=controller_address,
            token_path=storage_directory / TASK_TOKEN_FILENAME,
            attempt_uid=attempt_uid,
        )
    return files


def task_secret_values(environment: job_pb2.EnvironmentConfig) -> dict[str, str]:
    """Include explicit legacy storage env entries in native credential files.

    Submitter defaults arrive in the secrets map. Explicit CW env overrides
    retain their existing precedence for storage clients and output uploaders.
    """
    return {
        **environment.secrets,
        **{name: environment.env_vars[name] for name in COREWEAVE_SECRET_NAMES if name in environment.env_vars},
    }


def build_task_secret_bundle(
    run_req: job_pb2.RunTaskRequest,
    *,
    controller_address: str | None,
    attempt_uid: str | None = None,
    storage_directory: Path | None = None,
) -> TaskSecretBundle:
    """Build secret files, default env vars, and storage-sidecar projections for an attempt.

    Keeps K8s pod and VM worker launchers agnostic to whether CoreWeave S3
    credentials arrive as static keys or via the pull-based ``credential_process``.
    """
    job_secrets = task_secret_values(run_req.environment)
    files = secret_file_contents(job_secrets)
    env_defaults = secret_file_environment(job_secrets) if job_secrets else {}
    storage_projection_items: tuple[tuple[str, str], ...] = ()

    if _uses_managed_storage_credentials(
        run_req,
        controller_address=controller_address,
        job_secrets=job_secrets,
    ):
        assert controller_address is not None
        effective_uid = run_req.attempt_uid if attempt_uid is None else attempt_uid
        files.update(
            _managed_storage_secret_files(
                controller_address=controller_address,
                task_token=run_req.task_token,
                attempt_uid=effective_uid,
                storage_directory=storage_directory,
            )
        )
        env_defaults[AWS_SHARED_CREDENTIALS_FILE_ENV] = str(SECRETS_DIR / AWS_CREDENTIALS_FILENAME)
        if storage_directory is not None:
            storage_projection_items = (
                (AWS_STORAGE_CREDENTIALS_FILENAME, AWS_CREDENTIALS_FILENAME),
                (CREDENTIAL_PROCESS_SCRIPT_FILENAME, CREDENTIAL_PROCESS_SCRIPT_FILENAME),
                (TASK_TOKEN_FILENAME, TASK_TOKEN_FILENAME),
            )
    elif has_coreweave_secret_pair(job_secrets):
        storage_projection_items = ((AWS_CREDENTIALS_FILENAME, AWS_CREDENTIALS_FILENAME),)

    return TaskSecretBundle(
        files=files,
        env_defaults=env_defaults,
        storage_projection_items=storage_projection_items,
    )


def worker_secret_root(cache_dir: Path) -> Path:
    """Separate workers sharing a host while retaining paths across restart."""
    worker_scope = hashlib.sha256(str(cache_dir.resolve()).encode()).hexdigest()[:16]
    return WORKER_SECRETS_ROOT / worker_scope


def write_task_secret_files(
    files: Mapping[str, str],
    directory: Path,
    *,
    uid: int,
    gid: int,
) -> None:
    """Create owner-readable secret files on host tmpfs.

    The caller owns directory cleanup, including partial writes on failure.
    The directory must be outside bundles, caches and captured task outputs.
    """
    directory.mkdir(mode=0o700)
    for name, value in files.items():
        path = directory / name
        with open(path, "x", encoding="utf-8", opener=lambda path, flags: os.open(path, flags, 0o400)) as handle:
            handle.write(value)
        os.chown(path, uid, gid)
    os.chown(directory, uid, gid)
