# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""AWS ``credential_process`` helper that keeps an Iris task's CoreWeave S3 key current.

A controller with a storage credentials broker mints a CoreWeave S3 key when it
launches a job. The task receives that key with its ``Expiration`` in
``.aws-credential-process.json``. AWS SDKs run this helper at first use and
again shortly before the key they hold expires. The helper prints the delivered
key while it has more than ``REFRESH_MARGIN`` left. After that, it asks the Iris
controller for a current key with the task's own token.

Iris copies this file into the task's secret directory, and the AWS profile
runs it with the task's ``python3``. That interpreter can lack Iris and rigging,
so this file imports only the standard library and repeats the few Iris names it
needs.
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta

# More than botocore's 15-minute advisory refresh window, so the SDK's refresh gets a new key.
REFRESH_MARGIN = timedelta(minutes=20)
CONTROLLER_ADDRESS_ENV = "IRIS_CONTROLLER_ADDRESS"
TASK_TOKEN_ENV = "IRIS_TASK_TOKEN"
MINT_STORAGE_CREDENTIALS_PATH = "/iris.cluster.ControllerService/MintStorageCredentials"
_REQUEST_TIMEOUT = 30
# About one minute in total, which is longer than a controller restart.
_RETRY_DELAYS = (1, 2, 4, 8, 15, 30)
# The controller sends a failed OpenBao or CoreWeave mint as INTERNAL (HTTP 500), which is often temporary.
_RETRYABLE_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})


def key_expires_within(payload: dict[str, object], margin: timedelta, now: datetime) -> bool:
    """Return True when the payload's key expires within ``margin`` of ``now``.

    A payload without ``Expiration`` holds a static key that never expires.
    """
    expiration = payload.get("Expiration")
    if not expiration:
        return False
    return datetime.fromisoformat(str(expiration)) - now < margin


class ControllerRequestError(RuntimeError):
    """The controller did not supply a key. ``retryable`` marks a temporary failure."""

    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


def _send(request: urllib.request.Request) -> dict[str, object]:
    try:
        with urllib.request.urlopen(request, timeout=_REQUEST_TIMEOUT) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")[:500]
        raise ControllerRequestError(
            f"controller refused the S3 key request: HTTP {error.code} {detail}",
            retryable=error.code in _RETRYABLE_HTTP_STATUSES,
        ) from None
    except OSError as error:
        raise ControllerRequestError(f"cannot reach the controller: {error}", retryable=True) from None


def _post_json(url: str, body: dict[str, object], token: str) -> dict[str, object]:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
    )
    for delay in _RETRY_DELAYS:
        try:
            return _send(request)
        except ControllerRequestError as error:
            if not error.retryable:
                raise
        time.sleep(delay)
    return _send(request)


def mint_from_controller(controller_address: str, task_token: str) -> dict[str, object]:
    """Ask the Iris controller for a CoreWeave S3 key and return it as a ``credential_process`` payload."""
    response = _post_json(controller_address.rstrip("/") + MINT_STORAGE_CREDENTIALS_PATH, {}, task_token)
    payload: dict[str, object] = {
        "Version": 1,
        "AccessKeyId": response["accessKeyId"],
        "SecretAccessKey": response["secretAccessKey"],
    }
    # Connect JSON leaves out empty fields, and SDKs cannot parse an empty Expiration.
    for field, name in (("Expiration", "expiration"), ("SessionToken", "sessionToken")):
        if response.get(name):
            payload[field] = response[name]
    return payload


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(f"usage: {argv[0]} PAYLOAD_JSON", file=sys.stderr)
        return 2
    with open(argv[1], encoding="utf-8") as handle:
        payload = json.load(handle)
    if key_expires_within(payload, REFRESH_MARGIN, datetime.now(UTC)):
        address = os.environ.get(CONTROLLER_ADDRESS_ENV)
        token = os.environ.get(TASK_TOKEN_ENV)
        if not address or not token:
            print(
                f"the CoreWeave S3 key expires at {payload['Expiration']} and this process cannot get a new key: "
                f"{CONTROLLER_ADDRESS_ENV} and {TASK_TOKEN_ENV} must be set",
                file=sys.stderr,
            )
            return 1
        payload = mint_from_controller(address, token)
    json.dump(payload, sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
