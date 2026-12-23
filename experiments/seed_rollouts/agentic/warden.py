# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Keep the Daytona accounts clean and measured: purge sandboxes idle over an hour, report quota.

The program's rule is a one-hour idle purge over every sandbox in the accounts the lanes may use, and
the sandbox fleet only stays inside its quotas if that runs whether or not capacity looks short. This
loops: one full purge and one headroom reading every interval, each written to the lane's status object
so a check-in can read what the account looked like without opening a job.

The purge itself is Shellbox's own account-wide command, which re-reads each sandbox's activity before
deleting it and skips any it cannot classify.

    uv run --no-sync python experiments/seed_rollouts/agentic/warden.py \
      --out s3://.../rollouts-20261222-agentic/warden.json
"""

import argparse
import json
import subprocess
import time
from datetime import UTC, datetime

from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

IDLE_THRESHOLD_MINUTES = 60
PURGE = (
    "uv run --project lib/shellbox --frozen --extra daytona shellbox-daytona-stale",
    "--all",
    "--delete",
    "--threshold",
    str(IDLE_THRESHOLD_MINUTES),
)
USAGE = (
    "uv run --project lib/shellbox --frozen --extra daytona shellbox-daytona-usage",
    "--all",
    "--cpu",
    "4",
    "--memory-gib",
    "8",
    "--disk-gib",
    "10",
    "--json",
)


def run(command: tuple[str, ...]) -> dict:
    """Run one Shellbox account command and keep its exit status and last lines."""
    result = subprocess.run(list(command), capture_output=True, text=True, check=False, timeout=1800)
    return {
        "command": command[3],
        "exit": result.returncode,
        "stdout": result.stdout[-4000:],
        "stderr": result.stderr[-2000:],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="Where to write the warden's status object.")
    parser.add_argument("--interval", type=int, default=1200, help="Seconds between rounds.")
    parser.add_argument("--rounds", type=int, default=None, help="Stop after this many rounds.")
    arguments = parser.parse_args()
    configure_coreweave_s3()
    rounds = 0
    while True:
        entry = {
            "observed_at": datetime.now(UTC).isoformat(),
            "purge": run(PURGE),
            "usage": run(USAGE),
        }
        StoragePath(arguments.out).write_text(json.dumps(entry, indent=1, sort_keys=True))
        print(
            json.dumps({"at": entry["observed_at"], "purge": entry["purge"]["exit"], "usage": entry["usage"]["exit"]}),
            flush=True,
        )
        rounds += 1
        if arguments.rounds is not None and rounds >= arguments.rounds:
            return
        time.sleep(arguments.interval)


if __name__ == "__main__":
    main()
