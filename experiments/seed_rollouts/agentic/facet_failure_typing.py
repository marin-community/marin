# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Count a dataset's attempts and read its typed failure fields, plus list a source's plan id."""

import json
from collections import Counter

from evalrecords.rollout_attempts import ATTEMPTS_TABLE, AttemptPhase
from finestore.reader import ReadView
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

ARCHIVES = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222-agentic-v2/archives"
QUEUE = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222-autobalance"
DATASET = "aac1e691cc43ab31c4eb"
MAX_ARCHIVES = 300


def plan_sources(needle: str) -> tuple[Counter, list[str]]:
    counts: Counter = Counter()
    samples: list[str] = []
    for entry in StoragePath(f"{QUEUE}/queue").ls():
        if not entry.isdir():
            continue
        path = StoragePath(f"{QUEUE}/queue/{entry.name}/plan.jsonl")
        if not path.exists():
            continue
        with path.open("r") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                source = str(row["source"])
                if needle in source.lower():
                    counts[source] += 1
                    if len(samples) < 2:
                        samples.append(str(row["shard_id"]))
    return counts, samples


def main() -> None:
    configure_coreweave_s3()
    sources, samples = plan_sources("spreadsheet")
    print(json.dumps({"spreadsheet_sources": sources.most_common(5), "sample_shards": samples}), flush=True)
    finished = 0
    outcomes: Counter = Counter()
    typed: Counter = Counter()
    for entry in [item for item in StoragePath(ARCHIVES).ls() if item.isdir()][:MAX_ARCHIVES]:
        try:
            reader = ReadView(str(entry))
            rows = list(reader.iter_rows(ATTEMPTS_TABLE))
        except Exception:
            continue
        for row in rows:
            if row["phase"] != AttemptPhase.FINISHED or not str(row.get("dataset") or "").startswith(DATASET):
                continue
            finished += 1
            outcomes[str(row.get("outcome"))] += 1
            if row.get("outcome") != "infra_error" or not row.get("result_blob"):
                continue
            try:
                blob = json.loads(reader.read_blob(row["result_blob"]) or b"{}")
            except Exception:
                typed["unreadable_blob"] += 1
                continue
            failure = blob.get("failure") or {}
            typed[
                (
                    failure.get("operation"),
                    failure.get("category"),
                    failure.get("exception_type"),
                    row.get("stop_reason"),
                )
            ] += 1
    print(
        json.dumps(
            {
                "facet_finished_attempts": finished,
                "outcomes": outcomes.most_common(),
                "typed_failures": [{"key": list(key), "count": count} for key, count in typed.most_common(6)],
            },
            default=str,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
