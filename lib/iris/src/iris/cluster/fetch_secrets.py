# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Init-container entrypoint that mints a task OpenBao JWT on demand and materializes secrets.

Kept outside ``iris.cluster.runtime`` so pod startup does not execute
``iris/cluster/runtime/__init__.py`` or pull in heavyweight runtime dependencies.
"""

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

from rigging.auth import BearerTokenInjector, StaticTokenProvider
from rigging.openbao import DEFAULT_REQUEST_TIMEOUT, IRIS_TASK_OPENBAO_ROLE
from rigging.openbao_secrets import (
    OpenBaoSecretError,
    fetch_and_materialize_with_jwt,
    read_secret_dir,
)
from rigging.secrets import SECRETS_DIR

from iris.cluster.secrets import task_credential_helper
from iris.rpc import controller_pb2
from iris.rpc.controller_connect import ControllerServiceClientSync
from iris.rpc.errors import call_with_retry

IRIS_CONTROLLER_ADDRESS_ENV = "IRIS_CONTROLLER_ADDRESS"
IRIS_TASK_TOKEN_ENV = "IRIS_TASK_TOKEN"


def _parse_octal_mode(value: str) -> int:
    try:
        mode = int(value, 8)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid octal file mode {value!r}") from exc
    if not (0 <= mode <= 0o777):
        raise argparse.ArgumentTypeError(f"file mode {value!r} out of range 0..0777")
    return mode


def fetch_and_materialize_task_secrets(
    *,
    controller_address: str,
    task_token: str,
    output_dir: Path = SECRETS_DIR,
    merge_dir: Path | None = None,
    file_mode: int = 0o400,
    timeout: float = DEFAULT_REQUEST_TIMEOUT,
) -> dict[str, str]:
    """Mint an OpenBao JWT from the controller and materialize task secrets into ``output_dir``."""
    if not controller_address:
        raise OpenBaoSecretError(f"{IRIS_CONTROLLER_ADDRESS_ENV} is required to mint an OpenBao task JWT")
    if not task_token:
        raise OpenBaoSecretError(f"{IRIS_TASK_TOKEN_ENV} is required to mint an OpenBao task JWT")

    client = ControllerServiceClientSync(
        address=controller_address,
        timeout_ms=max(1000, int(timeout * 1000)),
        interceptors=(BearerTokenInjector(StaticTokenProvider(task_token), "authorization"),),
    )
    try:
        response = call_with_retry(
            "MintOpenBaoToken",
            lambda: client.mint_open_bao_token(controller_pb2.Controller.MintOpenBaoTokenRequest()),
        )
    finally:
        client.close()

    if not response.openbao_jwt or not response.openbao_addr or not response.auth_path or not response.secret_refs:
        raise OpenBaoSecretError("Controller MintOpenBaoToken response was incomplete")

    base_secrets = read_secret_dir(merge_dir) if merge_dir is not None else None
    return fetch_and_materialize_with_jwt(
        response.openbao_addr,
        auth_path=response.auth_path,
        role=IRIS_TASK_OPENBAO_ROLE,
        jwt_token=response.openbao_jwt,
        secret_refs=list(response.secret_refs),
        output_dir=output_dir,
        base_secrets=base_secrets,
        file_mode=file_mode,
        timeout=timeout,
        credential_helper=task_credential_helper(),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="iris-fetch-secrets",
        description="Mint an OpenBao workload-identity JWT from the Iris controller and materialize task secrets.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SECRETS_DIR,
        help="Directory to write materialized secret files into (default: %(default)s).",
    )
    parser.add_argument(
        "--merge-dir",
        type=Path,
        default=None,
        help="Optional directory of pre-mounted secret files to merge before fetched secrets.",
    )
    parser.add_argument(
        "--file-mode",
        type=_parse_octal_mode,
        required=True,
        help="Octal file permissions for materialized secret files (for example 0440).",
    )
    args = parser.parse_args(argv)

    controller_address = os.environ.get(IRIS_CONTROLLER_ADDRESS_ENV, "").strip()
    task_token = os.environ.get(IRIS_TASK_TOKEN_ENV, "").strip()
    fetch_and_materialize_task_secrets(
        controller_address=controller_address,
        task_token=task_token,
        output_dir=args.output_dir,
        merge_dir=args.merge_dir,
        file_mode=args.file_mode,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
