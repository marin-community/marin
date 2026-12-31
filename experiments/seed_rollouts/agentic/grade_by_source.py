# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Name the sources whose rows record no grade, so an ungradeable source is a name and a count."""

import json
from collections import Counter, defaultdict

import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

ROLLOUTS = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222-agentic-v2/rollouts"
MAX_FILES = 900


def main() -> None:
    configure_coreweave_s3()
    by_source: dict[str, Counter] = defaultdict(Counter)
    files = [entry for entry in StoragePath(ROLLOUTS).ls() if entry.name.endswith(".parquet")][:MAX_FILES]
    read = 0
    for entry in files:
        try:
            with entry.open("rb") as handle:
                table = pq.read_table(handle, columns=["source", "outcome", "grader_version"])
        except Exception:
            continue
        read += 1
        for source, outcome, grader in zip(
            table.column("source").to_pylist(),
            table.column("outcome").to_pylist(),
            table.column("grader_version").to_pylist(),
            strict=True,
        ):
            by_source[str(source)][(str(outcome), "graded" if grader else "ungraded")] += 1
    report = {}
    for source, counts in by_source.items():
        total = sum(counts.values())
        ungraded = sum(value for (outcome, mark), value in counts.items() if mark == "ungraded")
        infra = sum(value for (outcome, _), value in counts.items() if outcome in ("infra_error", "unavailable"))
        report[source] = {"rows": total, "ungraded": ungraded, "infra": infra}
    print(json.dumps({"files": read, "sources": report}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
