# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""AWS ``credential_process`` helper that keeps an Iris task's CoreWeave S3 key current.

A controller with a storage credentials broker mints a CoreWeave S3 key when it
launches a job. The task receives that key with its ``Expiration`` in
``.aws-credential-process.json``. AWS SDKs run this helper at first use and
again shortly before the key they hold expires. The helper prints the delivered
key while it has more than ``REFRESH_MARGIN`` left. After that, it asks the Iris
controller for a current key with the task's own token.

When the controller has a temporary failure and the delivered key has not
expired, the helper prints the delivered key at once. The SDK runs the helper
again on later S3 calls, so a marker file in the temporary directory limits the
controller requests to one each ``_FAILURE_BACKOFF`` seconds. After the
delivered key expires, the helper retries temporary failures for
``_RETRY_BUDGET`` seconds.

Iris copies this file into the task's secret directory, and the AWS profile
runs it with the task's ``python3``. That interpreter can lack Iris and rigging,
so this file imports only the standard library and repeats the few Iris names it
needs. It also runs on Python versions before 3.11.
"""

import json
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

# More than botocore's 15-minute advisory refresh window, so the SDK's refresh gets a new key.
REFRESH_MARGIN = timedelta(minutes=20)
CONTROLLER_ADDRESS_ENV = "IRIS_CONTROLLER_ADDRESS"
TASK_TOKEN_ENV = "IRIS_TASK_TOKEN"
MINT_STORAGE_CREDENTIALS_PATH = "/iris.cluster.ControllerService/MintStorageCredentials"
_REQUEST_TIMEOUT = 30
# With no valid key left, a controller restart or a short broker outage makes the SDK wait
# instead of failing the S3 request.
_RETRY_BUDGET = 600
_MAX_RETRY_DELAY = 30
_FAILURE_BACKOFF = 30
_FAILURE_MARKER_NAME = "iris-s3-key-refresh.failed"
# The controller sends a failed OpenBao or CoreWeave mint as INTERNAL (HTTP 500), which is often temporary.
_RETRYABLE_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})


def key_expires_within(payload: dict[str, object], margin: timedelta, now: datetime) -> bool:
    """Return True when the payload's key expires within ``margin`` of ``now``.

    A payload without ``Expiration`` holds a static key that never expires.
    """
    expiration = payload.get("Expiration")
    if not expiration:
        return False
    return _parse_expiration(str(expiration)) - now < margin


def _parse_expiration(text: str) -> datetime:
    # datetime.fromisoformat accepts the "Z" suffix only from Python 3.11.
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    return datetime.fromisoformat(text)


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


def _post_json(url: str, body: dict[str, object], token: str, retry_budget: float) -> dict[str, object]:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
    )
    deadline = time.monotonic() + retry_budget
    delay = 1
    while True:
        try:
            return _send(request)
        except ControllerRequestError as error:
            remaining = deadline - time.monotonic()
            if not error.retryable or remaining <= 0:
                raise
        time.sleep(min(delay, remaining))
        delay = min(delay * 2, _MAX_RETRY_DELAY)


def mint_from_controller(controller_address: str, task_token: str, *, retry_budget: float) -> dict[str, object]:
    """Ask the Iris controller for a CoreWeave S3 key and return it as a ``credential_process`` payload.

    Temporary failures are retried for ``retry_budget`` seconds. A budget of 0 sends one request.
    """
    url = controller_address.rstrip("/") + MINT_STORAGE_CREDENTIALS_PATH
    response = _post_json(url, {}, task_token, retry_budget)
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


def _failure_marker() -> str:
    return os.path.join(tempfile.gettempdir(), _FAILURE_MARKER_NAME)


def _failed_recently() -> bool:
    try:
        return time.time() - os.stat(_failure_marker()).st_mtime < _FAILURE_BACKOFF
    except FileNotFoundError:
        return False


def _record_failure() -> None:
    try:
        with open(_failure_marker(), "w"):
            pass
    except OSError as error:
        # Without the marker, the next run asks the controller again. S3 access does not change.
        print(f"cannot record the failed S3 key request: {error}", file=sys.stderr)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(f"usage: {argv[0]} PAYLOAD_JSON", file=sys.stderr)
        return 2
    with open(argv[1], encoding="utf-8") as handle:
        delivered = json.load(handle)
    # datetime.UTC exists only from Python 3.11.
    now = datetime.now(timezone.utc)  # noqa: UP017
    payload = delivered
    if key_expires_within(delivered, REFRESH_MARGIN, now):
        delivered_valid = not key_expires_within(delivered, timedelta(0), now)
        fallback = f"using the delivered key until it expires at {delivered['Expiration']}"
        address = os.environ.get(CONTROLLER_ADDRESS_ENV)
        token = os.environ.get(TASK_TOKEN_ENV)
        if not address or not token:
            problem = f"cannot get a new CoreWeave S3 key: {CONTROLLER_ADDRESS_ENV} and {TASK_TOKEN_ENV} must be set"
            if not delivered_valid:
                print(f"{problem}; the delivered key expired at {delivered['Expiration']}", file=sys.stderr)
                return 1
            print(f"{problem}; {fallback}", file=sys.stderr)
        elif not (delivered_valid and _failed_recently()):
            try:
                payload = mint_from_controller(address, token, retry_budget=0 if delivered_valid else _RETRY_BUDGET)
            except ControllerRequestError as error:
                if not (delivered_valid and error.retryable):
                    raise
                _record_failure()
                print(f"{error}; {fallback}", file=sys.stderr)
    json.dump(payload, sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
