# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Re-hash every registry pointer's referenced document; the landing gate refuses mismatches.

Concurrent pointer publishes and rebase-conflict resolutions have twice left a committed
pointer whose pinned bytes did not match its revision (ruling 2026-11-28). The gate re-hashes
each pointer's referenced documents through the same validation the publisher uses, so a
mismatched pointer cannot land and silently poison the readers.
"""

import argparse
import sys
from pathlib import Path

from experiments.post_training.task_curation.reference_data import read_referenced_documents


def verify(pointers: list[Path]) -> int:
    """Validate each pointer's referenced documents; return 1 on any mismatch."""
    failures = []
    for pointer in pointers:
        try:
            documents = read_referenced_documents(pointer)
        except Exception as error:
            failures.append(f"{pointer}: {error}")
            continue
        print(f"{pointer}: {len(documents)} referenced document(s) match their pinned digests")
    if failures:
        print(
            "Registry pointer gate failed:\n" + "\n".join(failures),
            file=sys.stderr,
        )
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pointers", nargs="+", type=Path, help="The registry pointer files to re-hash.")
    args = parser.parse_args(argv)
    return verify(args.pointers)


if __name__ == "__main__":
    raise SystemExit(main())
