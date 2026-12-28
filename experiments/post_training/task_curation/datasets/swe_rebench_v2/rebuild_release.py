# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Rebuild the sealed SWE-rebench-V2.1 release with the maintained grader and offline-passing rows.

The published 2026-12-11 release binds the controller each package was built with, and that
controller overwrites the source's own test log (issue #13933). This rewrites every row through
``grader_repair`` - the controller files and both contract hashes - and drops the rows an offline
oracle wave could not score, so the rebuilt release is one where every retained task passes its
official fix with the network cut off.

Run it in region, next to the release and the wave results::

    uv run python -m experiments.post_training.task_curation.datasets.swe_rebench_v2.rebuild_release \
        --source-repo open-athena/swe-rebench-v2-1-repaired-release-20261211-v1 \
        --source-revision 2e60e03b38381e916f7a57c05b25e4ce5d98de9c \
        --wave repaired-offline.jsonl --output /tmp/rebuilt \
        --repo open-athena/swe-rebench-v2-1-repaired-release-20261228-v1
"""

import argparse
import base64
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from shellbox.image import TaskResource
from taskcompendium.models import TaskSpec
from taskcompendium.runtime.resources import write_resources

from experiments.post_training.task_curation.datasets.swe_rebench_v2.grader_repair import (
    CONTROLLER,
    SHARED_CONTROLLER,
    SOURCE_INPUT,
    repair_embedded_grader,
)
from experiments.post_training.task_curation.datasets.swe_rebench_v2.offline_oracle_wave import (
    TASKS_FILENAME,
    Verdict,
    read_results,
)

REWRITTEN = (CONTROLLER, SHARED_CONTROLLER, SOURCE_INPUT)


def repaired_row(row: dict) -> dict:
    """The row's package with the maintained controller embedded and its contract hashes re-bound."""
    encoded = row["task_spec"]
    if hashlib.sha256(encoded.encode()).hexdigest() != row["task_sha256"]:
        raise ValueError(f"Task checksum mismatch at {row['path']}")
    task = json.loads(encoded)
    resources = task["resources"]
    entries = [entry for group in ("all", "worker", "verifier", "oracle") for entry in resources.get(group, ())]
    with TemporaryDirectory(prefix="swe-rebench-rebuild-") as directory:
        package = Path(directory)
        write_resources([TaskResource.model_validate(entry) for entry in entries], package)
        if not repair_embedded_grader(package):
            raise ValueError(f"Package carries no repairable controller: {row['path']}")
        changed = {name: (package / name).read_bytes() for name in REWRITTEN if (package / name).is_file()}
    for entry in entries:
        if entry["path"] in changed:
            entry["source"]["content_base64"] = base64.b64encode(changed[entry["path"]]).decode()
    encoded = json.dumps(task, ensure_ascii=False)
    TaskSpec.model_validate_json(encoded)
    return {**row, "task_spec": encoded, "task_sha256": hashlib.sha256(encoded.encode()).hexdigest()}


def wave_verdicts(path: Path) -> dict[str, Verdict]:
    """Each task's latest verdict in a wave result file."""
    return {row.task_id: row.verdict for row in read_results(path)}


def rebuild(source: Path, destination: Path, verdicts: dict[str, Verdict]) -> dict:
    """Write the rebuilt release and its manifest, retaining only tasks whose official fix passed."""
    parquet = pq.ParquetFile(source)
    schema = parquet.schema_arrow
    kept = dropped = graded = 0
    dropped_verdicts: Counter[str] = Counter()
    with pq.ParquetWriter(destination / TASKS_FILENAME, schema) as writer:
        for batch in parquet.iter_batches(batch_size=64):
            rows = []
            for row in batch.to_pylist():
                task_id = json.loads(row["task_spec"])["id"]
                verdict = verdicts.get(task_id)
                if verdict is not None:
                    graded += 1
                if verdict is not None and verdict is not Verdict.PASS:
                    dropped += 1
                    dropped_verdicts[verdict.value] += 1
                    continue
                rows.append(repaired_row(row))
                kept += 1
            if rows:
                writer.write_table(pa.Table.from_pylist(rows, schema=schema))
    manifest = {
        "source_sha256": hashlib.file_digest(source.open("rb"), "sha256").hexdigest(),
        "rows": kept,
        "dropped": dropped,
        "dropped_verdicts": dict(sorted(dropped_verdicts.items())),
        "graded": graded,
        "ungraded": kept - graded,
        "grader": "maintained shared-source controller",
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-repo")
    parser.add_argument("--source-revision")
    parser.add_argument("--source", type=Path, help="A local tasks.parquet instead of a pinned repository")
    parser.add_argument("--wave", type=Path, action="append", required=True, help="Offline wave result files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo", help="Publish the rebuilt tasks.parquet to this dataset")
    parser.add_argument("--commit", default="Rebuild the sealed SWE-rebench-V2.1 cohort")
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
    manifest = rebuild(source, args.output, verdicts)
    print(json.dumps(manifest, indent=1), flush=True)
    if args.repo:
        api = HfApi()
        api.create_repo(args.repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(args.output / TASKS_FILENAME),
            path_in_repo=TASKS_FILENAME,
            repo_id=args.repo,
            repo_type="dataset",
            commit_message=args.commit,
        )
        api.upload_file(
            path_or_fileobj=str(args.output / "manifest.json"),
            path_in_repo="manifest.json",
            repo_id=args.repo,
            repo_type="dataset",
            commit_message=args.commit,
        )
        print(json.dumps({"repo": api.repo_info(args.repo, repo_type="dataset").sha}), flush=True)


if __name__ == "__main__":
    main()
