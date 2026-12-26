# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Classify the infra_error attempts recorded in the most recent shard archives."""

import json
import re
from collections import Counter

from evalrecords.rollout_attempts import ATTEMPTS_TABLE, AttemptPhase
from finestore.reader import ReadView
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

ARCHIVES = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222-agentic-v2/archives"
# A finished shard deletes its archive after packing, so the archives that remain belong to shards still in
# flight - the current wave of attempts.
MAX_ARCHIVES = 300
CAUSES = (
    ("throttled_create", re.compile(r"throttl|Too Many Requests|\b429\b", re.I)),
    ("quota", re.compile(r"quota|vCPU|capacity", re.I)),
    ("create_timeout", re.compile(r"timed out|Timeout", re.I)),
    ("sandbox_gone", re.compile(r"cannot reach sandbox|offline|not found|gone|410|404", re.I)),
    ("image_pull", re.compile(r"pull|manifest unknown|ImagePull", re.I)),
    ("connection", re.compile(r"ConnectError|Connection refused|reset by peer|RemoteProtocol|SSL|certificate", re.I)),
    ("grammar_400", re.compile(r"Unknown format|Grammar error", re.I)),
)


def cause(error: str) -> str:
    for name, pattern in CAUSES:
        if pattern.search(error):
            return name
    return "other"


def main() -> None:
    configure_coreweave_s3()
    directories = [entry for entry in StoragePath(ARCHIVES).ls() if entry.isdir()][:MAX_ARCHIVES]
    causes: Counter = Counter()
    samples: dict[str, str] = {}
    texts: Counter = Counter()
    total = 0
    for directory in directories:
        try:
            reader = ReadView(str(directory))
            rows = list(reader.iter_rows(ATTEMPTS_TABLE))
        except Exception:
            continue
        for row in rows:
            if row["phase"] != AttemptPhase.FINISHED or row.get("outcome") != "infra_error":
                continue
            total += 1
            error = str(row.get("error") or "")
            bucket = cause(error)
            causes[bucket] += 1
            samples.setdefault(bucket, error[:160])
            texts[error[:80]] += 1
    print(
        json.dumps(
            {
                "archives": len(directories),
                "infra_error_attempts": total,
                "causes": causes.most_common(),
                "samples": samples,
                "top_errors": texts.most_common(8),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
