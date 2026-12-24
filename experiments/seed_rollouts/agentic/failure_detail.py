# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print the full failure record of one class from the shards' attempt archives.

The progress report keeps only a truncated message per failure class. When a class needs more than a
line, this prints whole failure blobs, optionally filtered to one exception type, so the provider's own
diagnostics are visible.

    uv run --no-sync python experiments/seed_rollouts/agentic/failure_detail.py \
      --root s3://.../rollouts-20261222-agentic --type MachineOperationFailed --limit 2
"""

import argparse
import json

from evalrecords.rollout_attempts import ATTEMPTS_TABLE
from finestore.reader import ReadView
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="The lane's data root.")
    parser.add_argument("--type", required=True, help="Only failures whose exception type is this.")
    parser.add_argument("--limit", type=int, default=1, help="How many records to print.")
    parser.add_argument("--contains", default=None, help="Only failures whose text contains this.")
    arguments = parser.parse_args()
    configure_coreweave_s3()
    shown = 0
    for identity in StoragePath(f"{arguments.root}/archives").ls():
        reader = ReadView(str(identity))
        for row in reader.iter_rows(ATTEMPTS_TABLE):
            if row["phase"] == "started" or not row["result_blob"]:
                continue
            blob = reader.read_blob(row["result_blob"])
            failure = (json.loads(blob).get("failure") or {}) if blob else {}
            if failure.get("exception_type") != arguments.type:
                continue
            if arguments.contains is not None and arguments.contains not in json.dumps(failure):
                continue
            print(json.dumps({"task": row["task_id"], "failure": failure}, indent=1)[:6000])
            shown += 1
            if shown >= arguments.limit:
                return
    print(json.dumps({"shown": shown}))


if __name__ == "__main__":
    main()
