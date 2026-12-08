# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Per-attempt secret file lifecycle for VM tasks."""

import hashlib
import os
from collections.abc import Mapping
from pathlib import Path

from rigging.secrets import (
    AWS_CREDENTIALS_FILENAME,
    COREWEAVE_SECRET_NAMES,
    SECRETS_DIR,
    has_coreweave_secret_pair,
    secret_file_contents,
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


def uses_managed_storage_credentials(
    run_req: job_pb2.RunTaskRequest,
    *,
    controller_address: str | None,
    job_secrets: Mapping[str, str],
) -> bool:
    """Return True when this attempt should pull per-job S3 credentials via credential_process."""
    isolation = task_isolation(run_req.container_profile, run_req.egress_policy)
    return (
        bool(run_req.managed_storage_credentials)
        and isolation.include_task_token
        and bool(run_req.task_token)
        and bool(controller_address)
        and not has_coreweave_secret_pair(job_secrets)
    )


def managed_storage_secret_files(
    *,
    controller_address: str,
    task_token: str,
    attempt_uid: str,
    storage_directory: Path | None = None,
) -> dict[str, str]:
    """Assemble the credential_process helper, task-token file, and AWS profile(s) for an attempt."""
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


def worker_secret_root(cache_dir: Path) -> Path:
    """Separate workers sharing a host while retaining paths across restart."""
    worker_scope = hashlib.sha256(str(cache_dir.resolve()).encode()).hexdigest()[:16]
    return WORKER_SECRETS_ROOT / worker_scope


def write_task_secrets(
    values: Mapping[str, str],
    directory: Path,
    *,
    uid: int,
    gid: int,
    extra_files: Mapping[str, str] | None = None,
) -> None:
    """Create owner-readable files on host tmpfs.

    The caller owns directory cleanup, including partial writes on failure.
    The directory must be outside bundles, caches and captured task outputs.
    """
    files = secret_file_contents(values)
    if extra_files:
        files.update(extra_files)
    directory.mkdir(mode=0o700)
    for name, value in files.items():
        path = directory / name
        with open(path, "x", encoding="utf-8", opener=lambda path, flags: os.open(path, flags, 0o400)) as handle:
            handle.write(value)
        os.chown(path, uid, gid)
    os.chown(directory, uid, gid)
