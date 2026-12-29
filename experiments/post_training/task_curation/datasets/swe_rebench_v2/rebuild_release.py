# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Rebuild the sealed SWE-rebench-V2.1 release with the maintained grader and offline-passing rows.

The published 2026-12-11 release binds the controller each package was built with, and that
controller overwrites the source's own test log (issue #13933). This rewrites every row through
``grader_repair`` - the controller files and both contract hashes - and drops the rows an offline
oracle wave scored below one, so a retained row is one whose official fix passed with the network
cut off. Publication refuses an incomplete wave: a row no wave reached is kept in the local build
but cannot be published.

Run it in region, next to the release and the wave results::

    uv run python -m experiments.post_training.task_curation.datasets.swe_rebench_v2.rebuild_release \
        --source-repo open-athena/swe-rebench-v2-1-repaired-release-20261226-v1 \
        --source-revision 03df5ad508bb3b4a6c0a9e937b315466b46dc4cc \
        --wave repaired-offline.jsonl --output /tmp/rebuilt \
        --repo open-athena/swe-rebench-v2-1-repaired-release-20261228-v1
"""

import argparse
import base64
import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from shellbox.image import TaskResource
from taskcompendium.runtime.resources import write_resources

from experiments.post_training.task_curation.datasets.swe_rebench_v2.grader_repair import (
    CONTROLLER,
    SHARED_CONTROLLER,
    SOURCE_INPUT,
    GraderRepair,
    repair_embedded_grader,
    reseal_row,
    unseal_row,
)
from experiments.post_training.task_curation.datasets.swe_rebench_v2.offline_oracle_wave import (
    TASKS_FILENAME,
    Verdict,
    read_results,
)

REWRITTEN = (CONTROLLER, SHARED_CONTROLLER, SOURCE_INPUT)
RESOURCE_GROUPS = ("all", "worker", "verifier", "oracle")
MANIFEST_FILENAME = "manifest.json"


@dataclass(frozen=True)
class ReleaseManifest:
    """What a rebuilt release retains and why."""

    source_sha256: str
    rows: int
    dropped: int
    dropped_verdicts: dict[str, int]
    graded: int
    ungraded: int
    grader: str = "maintained shared-source controller"

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1) + "\n"


def repaired_row(row: dict) -> dict:
    """The row's package with the maintained controller embedded and its contract hashes re-bound."""
    task = unseal_row(row)
    entries = [entry for group in RESOURCE_GROUPS for entry in task["resources"].get(group, ())]
    with TemporaryDirectory(prefix="swe-rebench-rebuild-") as directory:
        package = Path(directory)
        write_resources([TaskResource.model_validate(entry) for entry in entries], package)
        if repair_embedded_grader(package) is not GraderRepair.REPAIRED:
            raise ValueError(f"Package carries no published controller to replace: {row['path']}")
        changed = {name: (package / name).read_bytes() for name in REWRITTEN if (package / name).is_file()}
    for entry in entries:
        if entry["path"] in changed:
            entry["source"]["content_base64"] = base64.b64encode(changed[entry["path"]]).decode()
    return reseal_row(row, task)


def wave_verdicts(path: Path) -> dict[str, Verdict]:
    """Each task's latest verdict in a wave result file."""
    return {row.task_id: row.verdict for row in read_results(path)}


def rebuild(
    source: Path, destination: Path, verdicts: dict[str, Verdict], *, drop_unverified: bool = False
) -> ReleaseManifest:
    """Write the rebuilt release and its manifest, dropping the rows a wave did not pass.

    A row the wave never reached stays in the build unless ``drop_unverified`` is set: a release
    that silently loses rows to an interrupted wave is worse than one that reports them.
    """
    parquet = pq.ParquetFile(source)
    schema = parquet.schema_arrow
    kept = dropped = graded = kept_graded = 0
    dropped_verdicts: Counter[str] = Counter()
    with pq.ParquetWriter(destination / TASKS_FILENAME, schema) as writer:
        for batch in parquet.iter_batches(batch_size=64):
            rows = []
            for row in batch.to_pylist():
                task_id = unseal_row(row)["id"]
                verdict = verdicts.get(task_id)
                if verdict is not None:
                    graded += 1
                if verdict is not None and verdict is not Verdict.PASS:
                    dropped += 1
                    dropped_verdicts[verdict.value] += 1
                    continue
                if verdict is None and drop_unverified:
                    dropped += 1
                    dropped_verdicts["unverified"] += 1
                    continue
                rows.append(repaired_row(row))
                kept += 1
                if verdict is not None:
                    kept_graded += 1
            if rows:
                writer.write_table(pa.Table.from_pylist(rows, schema=schema))
    manifest = ReleaseManifest(
        source_sha256=hashlib.file_digest(source.open("rb"), "sha256").hexdigest(),
        rows=kept,
        dropped=dropped,
        dropped_verdicts=dict(sorted(dropped_verdicts.items())),
        graded=graded,
        ungraded=kept - kept_graded,
    )
    (destination / MANIFEST_FILENAME).write_text(manifest.to_json())
    return manifest


def publish(destination: Path, repo: str, message: str) -> str:
    """Publish the rebuilt release and return the revision it landed on."""
    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    for name in (TASKS_FILENAME, MANIFEST_FILENAME):
        api.upload_file(
            path_or_fileobj=str(destination / name),
            path_in_repo=name,
            repo_id=repo,
            repo_type="dataset",
            commit_message=message,
        )
    return str(api.repo_info(repo, repo_type="dataset").sha)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-repo")
    parser.add_argument("--source-revision")
    parser.add_argument("--source", type=Path, help="A local tasks.parquet instead of a pinned repository")
    parser.add_argument("--wave", type=Path, action="append", required=True, help="Offline wave result files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo", help="Publish the rebuilt tasks.parquet to this dataset")
    parser.add_argument("--commit", default="Rebuild the sealed SWE-rebench-V2.1 cohort")
    parser.add_argument("--drop-unverified", action="store_true", help="Also drop rows no wave reached")
    args = parser.parse_args()
    if args.source is None and not (args.source_repo and args.source_revision):
        parser.error("provide --source or both --source-repo and --source-revision")
    source = args.source or Path(
        hf_hub_download(args.source_repo, TASKS_FILENAME, repo_type="dataset", revision=args.source_revision)
    )
    verdicts: dict[str, Verdict] = {}
    for path in args.wave:
        verdicts.update(wave_verdicts(path))
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = rebuild(source, args.output, verdicts, drop_unverified=args.drop_unverified)
    print(manifest.to_json(), flush=True)
    if args.repo:
        if manifest.ungraded:
            raise ValueError(f"{manifest.ungraded} retained rows were never graded; refusing to publish")
        print(json.dumps({"repo": publish(args.output, args.repo, args.commit)}), flush=True)


if __name__ == "__main__":
    main()
