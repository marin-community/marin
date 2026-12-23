# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure which pool rows stage setup files under a path their Dockerfile does not copy from.

The pool's inlining pass kept each source's Hugging Face directory layout, so many rows carry setup files
keyed ``environment/task_file/...`` while their Dockerfile copies ``COPY task_file/ ...``. Shellbox stages
exactly the keys it is given, so the provider's build fails with
``Path does not exist: /tmp/task-build-*/task_file/`` before any agent runs. This counts those rows per
source, which is what decides how much of the agentic pool is blocked and who fixes it.

    uv run --no-sync python experiments/seed_rollouts/agentic/probe_setup_paths.py
"""

import json
import re
from collections import Counter

from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import parquet_rows

POOL = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/seed_tasks.filtered.v2.parquet"
COLUMNS = ("POOL_TASK_KEY", "SOURCE", "HARNESS", "ENVIRONMENT", "ENVIRONMENT_FILES", "WORKDIR")
COPY = re.compile(r"(?i)^\s*(?:COPY|ADD)\s+(?:--\S+\s+)*(\S+)")


def dockerfile_of(environment: str | None) -> str:
    """The Dockerfile text an environment carries, or empty when it names a built image."""
    text = (environment or "").strip()
    if not text:
        return ""
    if text.startswith("{"):
        document = json.loads(text)
        return document.get("dockerfile") or ""
    return text


def copy_sources(dockerfile: str) -> list[str]:
    """The build-context paths a Dockerfile copies from."""
    return [match.group(1) for line in dockerfile.splitlines() if (match := COPY.match(line))]


def main() -> None:
    configure_coreweave_s3()
    per_source: Counter = Counter()
    affected: Counter = Counter()
    missing_example: dict[str, str] = {}
    by_prefix: Counter = Counter()
    by_reference: Counter = Counter()
    for row in parquet_rows(StoragePath(POOL), columns=COLUMNS):
        if not (row["ENVIRONMENT"] or "").strip() or not (row["ENVIRONMENT_FILES"] or "").strip():
            continue
        try:
            files = json.loads(row["ENVIRONMENT_FILES"])
        except json.JSONDecodeError:
            # A row may still keep its context as an external reference rather than an inline map.
            by_reference[row["SOURCE"]] += 1
            continue
        if not isinstance(files, dict) or not files:
            continue
        per_source[row["SOURCE"]] += 1
        relative = [path for path in files if not path.startswith("/")]
        if not relative:
            continue
        leading = Counter(path.split("/", 1)[0] for path in relative)
        by_prefix[(row["SOURCE"], leading.most_common(1)[0][0])] += 1
        sources = copy_sources(dockerfile_of(row["ENVIRONMENT"]))
        roots = [path.split("/", 1)[0] for path in relative]
        if sources and not any(source.rstrip("/") in roots or source in files for source in sources):
            affected[row["SOURCE"]] += 1
            missing_example.setdefault(
                row["SOURCE"],
                f"files start {sorted(set(roots))[:3]} but the Dockerfile copies {sources[:3]}",
            )
    print(
        json.dumps(
            {
                "rows_with_files": sum(per_source.values()),
                "rows_whose_files_miss_the_dockerfile": sum(affected.values()),
                "by_source": dict(affected.most_common()),
                "examples": missing_example,
                "rows_with_an_external_reference": sum(by_reference.values()),
                "external_reference_by_source": dict(by_reference.most_common(10)),
                "leading_directories": {f"{s} {p}": c for (s, p), c in by_prefix.most_common(20)},
            },
            indent=1,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
