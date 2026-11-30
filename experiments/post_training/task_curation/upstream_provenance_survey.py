# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

# Copyright The Authors
# SPDX-License-Identifier: Apache-2.0

"""Survey the upstream TaskTrove archive's package metadata for declared provenance.

The duplicate-of-source family rule keys on the ``source_dataset`` a task's upstream
package metadata declares about the original it packaged (the repair-taskspec-b
report's basis), not on the converted TaskSpecs' own ``source`` field. One archive
cohort is ``<cohort>/tasks.parquet`` of ``path`` + ``task_binary`` rows; the binary is
the Harbor task package tar and ``task.toml`` is its metadata file. This survey unpacks
every package at the pinned upstream revision, counts the declared ``source_dataset``
values in ``task.toml`` and in any package file, and writes one small JSON report.
Read-only: the only output is the report.
"""

import argparse
import io
import json
import re
import tarfile
import tomllib
from collections import Counter
from pathlib import PurePosixPath

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation.provenance_survey import _declared_source_datasets

COHORT_FILE = "{cohort}/tasks.parquet"
TASK_TOML = "task.toml"
SCAN_LIMIT_BYTES = 4 * 1024 * 1024
"""Package files above this size are skipped in the any-file scan; metadata files are
small, and the scan must stay bounded whatever a task bundles."""


def _package_files(blob: bytes) -> dict[str, bytes]:
    """The tar package's regular files keyed by archive-relative path."""
    files: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:*") as archive:
        for member in archive:
            if member.isfile() and member.size <= SCAN_LIMIT_BYTES:
                handle = archive.extractfile(member)
                if handle is not None:
                    files[member.name.removeprefix("./")] = handle.read()
    return files


def survey_cohort(repo: str, revision: str, cohort: str) -> dict:
    """Count declared ``source_dataset`` provenance across one upstream cohort's packages."""
    parquet = hf_hub_download(
        repo_id=repo, repo_type="dataset", revision=revision, filename=COHORT_FILE.format(cohort=cohort)
    )
    toml_values: Counter[str] = Counter()
    file_values: Counter[str] = Counter()
    rows = 0
    with_task_toml = 0
    with_key_in_files = 0
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=8, columns=("path", "task_binary")):
        for path, blob in zip(batch.column("path").to_pylist(), batch.column("task_binary").to_pylist(), strict=True):
            if not isinstance(blob, bytes):
                raise ValueError(f"{cohort} row {path!r} carries no archived package bytes")
            rows += 1
            files = _package_files(blob)
            metadata = files.get(TASK_TOML)
            if metadata is not None:
                with_task_toml += 1
                _declared_source_datasets(tomllib.loads(metadata.decode("utf-8", errors="replace")), toml_values)
            declared = {
                value
                for name, data in files.items()
                if PurePosixPath(name).name != TASK_TOML and b"source_dataset" in data
                for value in _literal_values(data)
            }
            if declared:
                with_key_in_files += 1
                file_values.update(declared)
    if not rows:
        raise ValueError(f"{repo}@{revision[:12]} cohort {cohort} declares no rows")
    return {
        "cohort": cohort,
        "rows": rows,
        "rows_with_task_toml": with_task_toml,
        "task_toml_source_datasets": dict(toml_values.most_common()),
        "rows_with_source_dataset_in_other_files": with_key_in_files,
        "other_file_source_datasets": dict(file_values.most_common()),
    }


SOURCE_DATASET_ASSIGNMENT = re.compile(r"""source_dataset["']?\s*[:=]\s*["']([^"']+)["']""")
"""The declared form of the provenance key: TOML's ``source_dataset = "x"`` and JSON's
``"source_dataset":"x"`` both match."""


def _literal_values(data: bytes) -> list[str]:
    """The values assigned to ``source_dataset`` anywhere in a package file's text."""
    return SOURCE_DATASET_ASSIGNMENT.findall(data.decode("utf-8", errors="replace"))


def survey(repo: str, revision: str, cohorts: list[str]) -> list[dict]:
    """Survey every cohort; a cohort that fails names itself."""
    return [survey_cohort(repo, revision, cohort) for cohort in cohorts]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="open-thoughts/TaskTrove")
    parser.add_argument("--revision", required=True, help="The pinned upstream archive revision")
    parser.add_argument("--cohorts", required=True, help="JSON list of cohort folder names")
    parser.add_argument("--output", required=True, help="Report destination (local path or s3:// URI)")
    args = parser.parse_args()
    reports = survey(args.repo, args.revision, json.loads(args.cohorts))
    document = json.dumps(reports, indent=2, sort_keys=True) + "\n"
    StoragePath(args.output).write_text(document)
    for report in reports:
        print(
            f"{report['cohort']}: {report['rows']} rows;"
            f" task.toml source_dataset={report['task_toml_source_datasets']};"
            f" other-file rows={report['rows_with_source_dataset_in_other_files']}"
        )


if __name__ == "__main__":
    main()
