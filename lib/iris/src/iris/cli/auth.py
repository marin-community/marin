# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Authentication and temporary credential CLI helpers (`iris auth`)."""

import dataclasses
import json
import os

import click
from rigging.auth import StaticTokenProvider
from rigging.credentials import ClientCredentials
from rigging.cw_oidc import TemporaryS3Credentials

from iris.cli.connect import require_controller_url, rpc_client
from iris.cluster.runtime.env import IRIS_TASK_TOKEN_ENV
from iris.rpc import controller_pb2

IRIS_CONTROLLER_ADDRESS_ENV = "IRIS_CONTROLLER_ADDRESS"


def _resolve_controller_url_and_credentials(ctx: click.Context) -> tuple[str, ClientCredentials | None]:
    """Resolve controller URL and credentials, supporting in-task pod env vars."""
    obj = ctx.obj or {}
    if obj.get("controller_url") or obj.get("config"):
        url = require_controller_url(ctx)
    else:
        env_url = os.environ.get(IRIS_CONTROLLER_ADDRESS_ENV, "").strip()
        url = env_url if env_url else require_controller_url(ctx)

    credentials: ClientCredentials | None = obj.get("credentials")
    task_token = os.environ.get(IRIS_TASK_TOKEN_ENV, "").strip()
    if task_token:
        if credentials is None:
            credentials = ClientCredentials(token_provider=StaticTokenProvider(task_token))
        elif credentials.token_provider is None:
            credentials = dataclasses.replace(credentials, token_provider=StaticTokenProvider(task_token))
    return url, credentials


@click.group()
def auth() -> None:
    """Authentication and credential helpers."""


@auth.command("cw-s3-creds")
@click.option(
    "--duration",
    "duration_seconds",
    default=0,
    type=int,
    help="Requested credential lifetime in seconds (0 uses the controller broker default).",
)
@click.pass_context
def cw_s3_creds(ctx: click.Context, duration_seconds: int) -> None:
    """Print AWS credential_process JSON for CoreWeave S3 via the Iris controller."""
    url, credentials = _resolve_controller_url_and_credentials(ctx)
    with rpc_client(url, credentials) as client:
        response = client.mint_storage_credentials(
            controller_pb2.Controller.MintStorageCredentialsRequest(duration_seconds=duration_seconds)
        )
    creds = TemporaryS3Credentials(
        access_key_id=response.access_key_id,
        secret_access_key=response.secret_access_key,
        expiration=response.expiration,
        session_token=response.session_token or None,
    )
    click.echo(json.dumps(creds.to_credential_process_dict()))
