# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Keep the Daytona accounts clean and measured: purge sandboxes idle over an hour, report quota.

The program's rule is a one-hour idle purge over every sandbox in the accounts the lanes may use, and
the sandbox fleet only stays inside its quotas if that runs whether or not capacity looks short. This
loops: one purge per account and one headroom reading every interval, each written to the lane's status
object so a check-in can read what the accounts looked like without opening a job.

The purge is Shellbox's own account command, which re-reads each sandbox's activity by exact ID before
deleting it, skips any it cannot classify, and appends every decision to its ledger.

    uv run --no-sync python experiments/seed_rollouts/agentic/warden.py \
      --out s3://.../rollouts-20261222-agentic/warden.json
"""

import argparse
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

IDLE_THRESHOLD_MINUTES = 60
# The accounts this lane may use, each purged through its own named credential.
ACCOUNT_KEYS = ("DAYTONA_DATA_API_KEY", "DAYTONA_RL_API_KEY")
# The purge's own append-only record of every decision it made.
PURGE_LEDGER = "/tmp/daytona-stale-deletions.jsonl"
USAGE = ("shellbox-daytona-usage", "--all", "--cpu", "4", "--memory-gib", "8", "--disk-gib", "10", "--json")


def purge_command(key_env: str) -> tuple[str, ...]:
    """The account-wide idle purge of one account, recorded in the shared deletion ledger."""
    return (
        "shellbox-daytona-stale",
        "--api-key-env",
        key_env,
        "--delete",
        "--threshold",
        str(IDLE_THRESHOLD_MINUTES),
        "--ledger",
        PURGE_LEDGER,
    )


def run(command: tuple[str, ...]) -> dict:
    """Run one Shellbox account command and keep its exit status and last lines."""
    result = subprocess.run(list(command), capture_output=True, text=True, check=False, timeout=1800)
    return {
        "command": command[0],
        "exit": result.returncode,
        "stdout": result.stdout[-4000:],
        "stderr": result.stderr[-2000:],
    }


def purge_records() -> int:
    """How many sandbox decisions the purge has recorded so far."""
    path = Path(PURGE_LEDGER)
    return len(path.read_text().splitlines()) if path.exists() else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="Where to write the warden's status object.")
    parser.add_argument("--interval", type=int, default=1200, help="Seconds between rounds.")
    parser.add_argument("--rounds", type=int, default=None, help="Stop after this many rounds.")
    arguments = parser.parse_args()
    configure_coreweave_s3()
    rounds = 0
    while True:
        purges = [run(purge_command(key_env)) for key_env in ACCOUNT_KEYS]
        entry = {
            "observed_at": datetime.now(UTC).isoformat(),
            "purge": purges,
            "purged_records": purge_records(),
            "usage": run(USAGE),
        }
        StoragePath(arguments.out).write_text(json.dumps(entry, indent=1, sort_keys=True))
        print(
            json.dumps(
                {
                    "at": entry["observed_at"],
                    "purge": [account["exit"] for account in purges],
                    "records": entry["purged_records"],
                    "usage": entry["usage"]["exit"],
                }
            ),
            flush=True,
        )
        rounds += 1
        if arguments.rounds is not None and rounds >= arguments.rounds:
            return
        time.sleep(arguments.interval)


if __name__ == "__main__":
    main()
