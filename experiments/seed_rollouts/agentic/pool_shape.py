# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure the seed-task pool's agentic side: harnesses, runners, held rows and declared machine shapes.

The dispatch plan needs three facts the manifest does not carry: which task keys the pool holds back
(their setup files stay external), what machine each row declares, and which rows ask for more than
Daytona's per-sandbox maximum. This reads the filtered pool on the cluster that holds it and prints
one JSON report.
"""

import json
import re
from collections import Counter

from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import parquet_rows

POOL = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/seed_tasks.filtered.v2.parquet"
HELD = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/env_inline_unresolved.parquet"
COLUMNS = ("POOL_TASK_KEY", "SOURCE", "TASK_ID", "HARNESS", "ENVIRONMENT", "ENVIRONMENT_FILES", "BACKEND", "GRADER")
# Daytona's per-sandbox maximum, which the provider rejects a larger request for.
MAX_CPU = 4
MAX_MEMORY_MB = 8192
MAX_DISK_MB = 10 * 1024
# A FROM line's base image: the keyword, optional platform flags, then one image reference.
IMAGE_LINE = re.compile(r"(?i)^\s*FROM\s+(?:--\S+\s+)*([A-Za-z0-9][A-Za-z0-9._/:@-]*)\s*$")


def machine_shape(environment: str | None) -> dict:
    """The machine a pool row declares: a JSON document's own values, else nothing."""
    text = (environment or "").strip()
    if not text:
        return {}
    if not text.startswith("{"):
        return {"kind": "dockerfile_text"}
    document = json.loads(text)
    return {
        "kind": document.get("type"),
        "cpus": document.get("cpus"),
        "memory_mb": document.get("memory_mb"),
        "storage_mb": document.get("storage_mb"),
    }


def image_registries(environment: str | None) -> tuple[str, ...]:
    """The registry host of every image reference an environment names (its own, or its Dockerfile's FROM)."""
    text = (environment or "").strip()
    if not text:
        return ()
    references: list[str] = []
    if text.startswith("{"):
        document = json.loads(text)
        if document.get("image"):
            references.append(document["image"])
        if document.get("dockerfile"):
            references.extend(_from_references(document["dockerfile"]))
    else:
        references.extend(_from_references(text))
    return tuple(sorted({_registry(reference) for reference in references}))


def _from_references(dockerfile: str) -> list[str]:
    """Every base image a Dockerfile names in a FROM line, ignoring build-stage aliases."""
    found = []
    for line in dockerfile.splitlines():
        match = IMAGE_LINE.match(line)
        if not match:
            continue
        reference = match.group(1)
        # A build-stage alias names an earlier stage, not a registry; a Python import line is not a FROM.
        if reference.lower() == "scratch" or reference.startswith("$"):
            continue
        if "/" not in reference and ":" not in reference:
            continue
        found.append(reference)
    return found


def _registry(reference: str) -> str:
    """The registry host of an image reference, defaulting to Docker Hub."""
    head = reference.split("/", 1)[0]
    return head if "." in head or ":" in head else "docker.io"


def main() -> None:
    configure_coreweave_s3()
    held = {row["pool_task_key"] for row in parquet_rows(StoragePath(HELD), columns=("pool_task_key",))}
    agentic = 0
    shapes: Counter = Counter()
    over: Counter = Counter()
    by_harness: Counter = Counter()
    by_source_over: Counter = Counter()
    registries: Counter = Counter()
    by_source_registry: Counter = Counter()
    declared_disk_over = 0
    no_environment = 0
    for row in parquet_rows(StoragePath(POOL), columns=COLUMNS):
        if not (row["ENVIRONMENT"] or "").strip():
            no_environment += 1
            continue
        agentic += 1
        shape = machine_shape(row["ENVIRONMENT"])
        shapes[(shape.get("kind"), shape.get("cpus"), shape.get("memory_mb"), shape.get("storage_mb"))] += 1
        by_harness[row["HARNESS"]] += 1
        hosts = image_registries(row["ENVIRONMENT"])
        registries[hosts] += 1
        by_source_registry[(row["SOURCE"], hosts, row["HARNESS"])] += 1
        if row["POOL_TASK_KEY"] in held:
            over["held"] += 1
            continue
        exceeds = []
        if (shape.get("cpus") or 0) > MAX_CPU:
            exceeds.append("cpus")
        if (shape.get("memory_mb") or 0) > MAX_MEMORY_MB:
            exceeds.append("memory")
        if (shape.get("storage_mb") or 0) > MAX_DISK_MB:
            exceeds.append("disk")
            declared_disk_over += 1
        if exceeds:
            over["+".join(exceeds)] += 1
            by_source_over[(row["SOURCE"], "+".join(exceeds))] += 1
    report = {
        "agentic_rows": agentic,
        "rows_without_environment": no_environment,
        "held_rows": len(held),
        "by_harness": dict(by_harness),
        "shape_counts": {str(key): value for key, value in shapes.most_common(20)},
        "over_provider_maximum": dict(over),
        "sources_over_maximum": {f"{source} {kind}": count for (source, kind), count in by_source_over.most_common(25)},
        "declared_disk_over_cap": declared_disk_over,
        "image_registries": {str(key): value for key, value in registries.most_common()},
        "sources_by_registry": {
            f"{source} {hosts} {harness}": count
            for (source, hosts, harness), count in by_source_registry.most_common(40)
        },
    }
    print(json.dumps(report, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
