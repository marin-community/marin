# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""AWS credential_process for Iris tasks. The task image can lack Iris and Rigging."""

import json
import os
import sys
import time
import urllib.error
import urllib.request

_RPC_PATH = "/iris.cluster.ControllerService/MintStorageCredentials"
_RETRYABLE = frozenset({429, 500, 502, 503, 504})
_REQUEST_TIMEOUT = 30
_RETRY_BUDGET = 600
_MAX_RETRY_DELAY = 30


def mint_from_controller(address: str, token: str) -> dict:
    """Request the current job key over Connect JSON with bounded retries."""
    request = urllib.request.Request(
        address.rstrip("/") + _RPC_PATH,
        data=b"{}",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
    )
    deadline = time.monotonic() + _RETRY_BUDGET
    delay = 1
    timeout = _REQUEST_TIMEOUT
    while True:
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except OSError as error:
            if isinstance(error, urllib.error.HTTPError):
                error.close()
                if error.code not in _RETRYABLE:
                    raise
            remaining = deadline - time.monotonic() - delay
            if remaining <= 0:
                raise
            timeout = min(_REQUEST_TIMEOUT, remaining)
        time.sleep(delay)
        delay = min(2 * delay, _MAX_RETRY_DELAY)


def main() -> None:
    response = mint_from_controller(os.environ["IRIS_CONTROLLER_ADDRESS"], os.environ["IRIS_TASK_TOKEN"])
    payload = {
        "Version": 1,
        "AccessKeyId": response["accessKeyId"],
        "SecretAccessKey": response["secretAccessKey"],
        "Expiration": response["expiration"],
    }
    if response.get("sessionToken"):
        payload["SessionToken"] = response["sessionToken"]
    json.dump(payload, sys.stdout)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
