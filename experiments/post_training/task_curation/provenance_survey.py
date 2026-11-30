# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

# Copyright The Authors
# SPDX-License-Identifier: Apache-2.0

"""Count what a pinned release's rows declare as their source dataset.

The duplicate-of-source family rule keys on row-level provenance: a repackaging
whose every row declares an upstream original (``task.source.dataset`` naming an
Nvidia original we serve or have queued) closes Excluded duplicate-of-source with
that typed provenance, and the original — not the repackaging — is the population
that continues. This survey streams each pinned release's ``tasks.parquet`` row
group by row group, counts the distinct declared datasets (and dataset+revision
pairs), and writes one small JSON report. Read-only: the only output is the report.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rigging.filesystem.storage_path import StoragePath

RELEASE_PATH = "tasks.parquet"
"""The taskspec release layout's single population file."""


def _declared_source_datasets(document, found: Counter[str]) -> None:
    """Collect every value a task document declares under a ``source_dataset`` key.

    The TaskSpec's own ``source`` names the repackaging it was converted from; the
    family rule keys on the deeper provenance a task's metadata may declare about
    the original it packaged. Any nesting level counts.
    """
    if isinstance(document, dict):
        for key, value in document.items():
            if key == "source_dataset" and isinstance(value, str):
                found[value] += 1
            else:
                _declared_source_datasets(value, found)
    elif isinstance(document, list):
        for item in document:
            _declared_source_datasets(item, found)


def survey_release(repo: str, revision: str, *, path: str = RELEASE_PATH) -> dict:
    """Count the declared ``source.dataset`` values across one pinned release's rows.

    Rows stream row group by row group, so peak memory stays at one group's task
    payloads. The report carries row-level counts only — no task content.
    """
    parquet = hf_hub_download(repo_id=repo, repo_type="dataset", revision=revision, filename=path)
    datasets: Counter[str] = Counter()
    dataset_revisions: Counter[tuple[str, str]] = Counter()
    source_datasets: Counter[str] = Counter()
    rows = 0
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=64, columns=("task_spec",)):
        for raw in batch.column("task_spec").to_pylist():
            document = json.loads(raw)
            source = document["source"]
            datasets[source["dataset"]] += 1
            dataset_revisions[(source["dataset"], source["revision"])] += 1
            _declared_source_datasets(document, source_datasets)
            rows += 1
    if not rows:
        raise ValueError(f"{repo}@{revision[:12]} declares no rows")
    return {
        "repo": repo,
        "revision": revision,
        "rows": rows,
        "datasets": dict(datasets.most_common()),
        "dataset_revisions": {f"{dataset}@{rev}": count for (dataset, rev), count in dataset_revisions.most_common()},
        "declared_source_datasets": dict(source_datasets.most_common()),
    }


def survey(survey_list: list[dict]) -> list[dict]:
    """Survey every {name, repo, revision} entry; a release that fails names itself."""
    reports = []
    for entry in survey_list:
        report = survey_release(entry["repo"], entry["revision"])
        reports.append({"name": entry["name"], **report})
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--survey", required=True, help="JSON list of {name, repo, revision} entries")
    parser.add_argument("--output", required=True, help="Report destination (local path or s3:// URI)")
    args = parser.parse_args()
    survey_list = json.loads(Path(args.survey).read_text())
    reports = survey(survey_list)
    document = json.dumps(reports, indent=2, sort_keys=True) + "\n"
    StoragePath(args.output).write_text(document)
    for report in reports:
        print(f"{report['name']}: {report['rows']} rows -> {report['datasets']}")


if __name__ == "__main__":
    main()
