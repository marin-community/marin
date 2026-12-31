# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Join the pool-side and cohort-side audits into one disposition per ``#155`` Lean task key.

The pool rows and the pinned cohorts are two views of the same keys. A key whose
canonical reference compiles is repairable by rebuilding the pool row from the
canonical ``TaskSpec``; a key whose canonical reference does not compile is a source
defect the pinned release can only drop. This writes that split, with the diagnostic
behind each verdict, as the handoff manifest.
"""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from enum import StrEnum

from rigging.filesystem.storage_path import StoragePath

VALID = "valid"


class Disposition(StrEnum):
    """What a key needs before the ``#155`` pool can grade it."""

    READY = "ready"
    """The pool row carries a grader and its frozen statement compiles: it can be graded as it stands."""
    REBUILD = "rebuild"
    """The pool's frozen statement does not compile, but the canonical reference does: rebuild the pool row."""
    SOURCE_DEFECT = "source_defect"
    """The canonical reference does not compile under the pinned toolchain: the release can only drop the key."""
    NO_GRADER = "no_grader"
    """The pool row records no grader, so the row has to be rebuilt from the canonical ``TaskSpec``."""
    UNMATCHED = "unmatched"
    """The key is in the pool but in no pinned cohort, so there is no reference to grade it against."""


@dataclass(frozen=True)
class KeyDisposition:
    key: str
    source: str
    disposition: Disposition
    pool_outcome: str | None
    pool_identifier: str | None
    pool_detail: str | None
    cohort_outcome: str | None
    cohort_identifier: str | None
    cohort_detail: str | None
    statement_head: str

    def document(self) -> dict:
        return {
            "key": self.key,
            "source": self.source,
            "disposition": self.disposition,
            "pool": {
                "outcome": self.pool_outcome,
                "identifier": self.pool_identifier,
                "detail": self.pool_detail,
            },
            "cohort": {
                "outcome": self.cohort_outcome,
                "identifier": self.cohort_identifier,
                "detail": self.cohort_detail,
            },
            "statement_head": self.statement_head,
        }


CANONICAL_KEY = "#"
"""A pool task id can carry a ``#<hash>`` suffix beyond the canonical task id, which the cohort does not."""


def canonical_key(key: str) -> str:
    """The cohort task id a pool key names: the pool's own suffix is not part of the task's identity."""
    return key.partition(CANONICAL_KEY)[0]


def cohort_outcomes(document: dict) -> dict[str, dict]:
    """Every canonical cohort task's verdict, by task id."""
    return {task["id"]: task for cohort in document["cohorts"] for task in cohort["tasks"]}


def disposition(pool_row: dict, cohort: dict | None) -> Disposition:
    """How a key is disposed of, from its pool row's grader and statement and its canonical reference."""
    if cohort is None:
        return Disposition.UNMATCHED
    if cohort["outcome"] != VALID:
        return Disposition.SOURCE_DEFECT
    if pool_row["grader_kind"] == "none":
        return Disposition.NO_GRADER
    return Disposition.READY if pool_row["outcome"] == VALID else Disposition.REBUILD


def join(pool_document: dict, cohort_document: dict) -> list[KeyDisposition]:
    """One disposition per pool row, in the pool's row order."""
    canonical = cohort_outcomes(cohort_document)
    joined = []
    for row in pool_document["rows"]:
        key = row["task_id"]
        cohort = canonical.get(canonical_key(key))
        joined.append(
            KeyDisposition(
                key=key,
                source=row["source"],
                disposition=disposition(row, cohort),
                pool_outcome=row["outcome"],
                pool_identifier=row["identifier"],
                pool_detail=row["detail"],
                cohort_outcome=cohort["outcome"] if cohort else None,
                cohort_identifier=cohort["identifier"] if cohort else None,
                cohort_detail=cohort["detail"] if cohort else None,
                statement_head=row["statement_head"],
            )
        )
    return joined


def manifest(joined: list[KeyDisposition], pool_document: dict, cohort_document: dict) -> dict:
    """The handoff document: the counts, one key list per disposition, and every row's evidence."""
    counts = Counter(entry.disposition for entry in joined)
    keys = {
        disposition.value: [entry.key for entry in joined if entry.disposition == disposition]
        for disposition in Disposition
    }
    by_source: dict[str, Counter] = {}
    for entry in joined:
        by_source.setdefault(entry.source, Counter())[entry.disposition] += 1
    return {
        "audited": {
            "pool": pool_document["audited"],
            "cohorts": [
                {"cohort": cohort["cohort"], "rows": cohort["rows"], "summary": cohort["summary"]}
                for cohort in cohort_document["cohorts"]
            ],
        },
        "counts": dict(counts),
        "by_source": {source: dict(counts) for source, counts in by_source.items()},
        "keys": keys,
        "distinct_keys": {
            disposition.value: len(set(disposition_keys)) for disposition, disposition_keys in keys.items()
        },
        "rows": [entry.document() for entry in joined],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--pool-audit", required=True)
    parser.add_argument("--cohort-audit", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    pool_document = json.loads(StoragePath(args.pool_audit).read_text())
    cohort_document = json.loads(StoragePath(args.cohort_audit).read_text())
    joined = join(pool_document, cohort_document)
    document = manifest(joined, pool_document, cohort_document)
    StoragePath(args.out).write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "counts": document["counts"],
                "distinct_keys": document["distinct_keys"],
                "by_source": document["by_source"],
                "source_defect_keys": document["keys"]["source_defect"],
            },
            sort_keys=True,
        )
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
