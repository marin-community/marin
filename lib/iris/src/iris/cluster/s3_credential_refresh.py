# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Renew the task's S3 key on tmpfs. The task image can lack Iris and Rigging."""

import json
import os
import random
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime
from http.client import HTTPException
from pathlib import Path

_RPC_PATH = "/iris.cluster.ControllerService/MintStorageCredentials"
_RETRYABLE = frozenset({429, 500, 502, 503, 504})
_REQUEST_TIMEOUT = 30
_STARTUP_TIMEOUT = 600
_MAX_RETRY_DELAY = 30
_REFRESH_MARGIN = 30 * 60
_REFRESH_JITTER = 5 * 60


def _mint() -> dict:
    address = os.environ["IRIS_CONTROLLER_ADDRESS"]
    token = os.environ["IRIS_TASK_TOKEN"]
    request = urllib.request.Request(
        address.rstrip("/") + _RPC_PATH,
        data=b"{}",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
    )
    with urllib.request.urlopen(request, timeout=_REQUEST_TIMEOUT) as response:
        data = json.load(response)
    payload = {
        "Version": 1,
        "AccessKeyId": data["accessKeyId"],
        "SecretAccessKey": data["secretAccessKey"],
        "Expiration": data["expiration"],
    }
    if data.get("sessionToken"):
        payload["SessionToken"] = data["sessionToken"]
    return payload


def _seconds_until_expiration(payload: dict) -> float:
    # Python versions before 3.11 require an explicit UTC offset.
    expiration = datetime.fromisoformat(payload["Expiration"].replace("Z", "+00:00"))
    if expiration.tzinfo is None or not payload["AccessKeyId"] or not payload["SecretAccessKey"]:
        raise ValueError("Incomplete S3 credentials")
    return expiration.timestamp() - time.time()


def _publish(path: Path, payload: dict) -> None:
    # The pod's fsGroup gives the uploader read access after the task exits.
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as tmp:
        json.dump(payload, tmp)
        tmp.write("\n")
        os.fchmod(tmp.fileno(), 0o440)
    os.replace(tmp.name, path)


def refresh(launch: Path, current: Path) -> None:
    """Publish the launch key and renew it for the lifetime of this container."""
    payload = json.loads(launch.read_text())
    try:
        remaining = _seconds_until_expiration(payload)
    except (KeyError, ValueError):
        print("Invalid launch key. Request a new key from the controller.", file=sys.stderr)
        remaining = 0
    if remaining > 0:
        _publish(current, payload)
    # Even tasks that start with an expired key must stagger their requests.
    first_delay = remaining - _REFRESH_MARGIN - random.uniform(0, _REFRESH_JITTER)
    time.sleep(first_delay if first_delay > 0 else random.random())

    startup_deadline = time.monotonic() + _STARTUP_TIMEOUT
    delay = 1
    while True:
        try:
            payload = _mint()
            remaining = _seconds_until_expiration(payload)
            if remaining <= 0:
                raise ValueError("Expired S3 credentials")
        except (HTTPException, OSError, ValueError, KeyError) as error:
            if isinstance(error, urllib.error.HTTPError):
                error.close()
                if error.code not in _RETRYABLE:
                    raise
            if not current.exists() and time.monotonic() >= startup_deadline:
                raise RuntimeError("Could not get an initial S3 key") from error
            pause = random.uniform(delay / 2, delay)
            print(f"S3 key renewal failed ({type(error).__name__}). Retry in {pause:.1f} seconds.", file=sys.stderr)
            time.sleep(pause)
            delay = min(2 * delay, _MAX_RETRY_DELAY)
            continue

        _publish(current, payload)
        delay = 1
        # Spread requests from a gang and keep short-lived keys out of a tight loop.
        margin = min(remaining / 2, _REFRESH_MARGIN + random.uniform(0, _REFRESH_JITTER))
        time.sleep(remaining - margin)


if __name__ == "__main__":
    refresh(Path(sys.argv[1]), Path(sys.argv[2]))
