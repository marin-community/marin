# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Ask named roots to stop at their next claim boundary instead of discarding the shard they hold."""

import json
import sys

from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

OUT_ROOT = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222-agentic-v2"


def marker(root: str) -> StoragePath:
    """The control marker a root checks before it claims another shard."""
    return StoragePath(f"{OUT_ROOT.rstrip('/')}/control/stop-{root.strip('/').replace('/', '-')}")


def main(*roots: str) -> None:
    configure_coreweave_s3()
    written = []
    for root in roots:
        path = marker(f"/benfeuer/seed-roster-queue-v1-{root}")
        path.write_text(json.dumps({"requested": "claim-boundary"}) + "\n")
        written.append(root)
    print(json.dumps({"stopping": written}), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
