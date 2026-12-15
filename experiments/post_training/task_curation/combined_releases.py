# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Publish the repaired data releases the combined #105 + #115 mix trains on.

Three sources need a release built from repair code rather than the published
cohort alone:

- CalibForge V3 reports its grader as a fresh ``GraderMachine``; the repair in
  ``calibforge_repair`` moves grading into the agent's machine and pre-installs
  the verifier dependencies.
- POLARIS-53K keeps the audited multi-part and missing-figure rows; the release
  drops the locators in the frozen audit parquet.
- Goedel-Prover-V3-train has no published task cohort; the converter turns its
  segment-0 trajectories into Lean kernel-replay tasks.

Each command writes ``tasks.parquet``, publishes it to a private Hugging Face
dataset, reads it back through the same login, and prints the pinned release.
"""

import hashlib
import json
import logging
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import click
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.calibforge_publish import publish
from experiments.post_training.task_curation.calibforge_repair import repair_calibforge_parquet
from experiments.post_training.task_curation.datasets.environments import LEAN_KERNEL_GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.lean.goedel_prover_v3 import (
    ITERATIONS as GOEDEL_ITERATIONS,
)
from experiments.post_training.task_curation.datasets.lean.goedel_prover_v3 import (
    REPO as GOEDEL_REPO,
)
from experiments.post_training.task_curation.datasets.lean.goedel_prover_v3 import (
    REVISION as GOEDEL_REVISION,
)
from experiments.post_training.task_curation.datasets.lean.goedel_prover_v3 import convert_goedel_prover_v3
from experiments.post_training.task_curation.datasets.lean.goedel_qc_repair import (
    GOEDEL_QC_RELEASE_REPO,
    GOEDEL_QC_RELEASE_REVISION,
    GOEDEL_QC_RELEASE_ROWS,
    GOEDEL_QC_RELEASE_SHA256,
    ActionKind,
    repair_release_rows,
)
from experiments.post_training.task_curation.datasets.polaris.drop_filter import load_audited_drops
from experiments.post_training.task_curation.images.build import built_environment
from experiments.post_training.task_curation.pipeline import environment_requirements

logger = logging.getLogger(__name__)

CALIBFORGE_REPO = "open-athena/calibforge-v3-rebuilt-taskcompendium-20261204"
CALIBFORGE_REVISION = "41eb4e300b959ab388d6788619dcb896aa6dd79d"
CALIBFORGE_ROWS = 1347

POLARIS_REPO = "open-athena/polaris-project-polaris-dataset-53k-contracts-v7-20261204-v1"
POLARIS_REVISION = "50a68c9be84f3c208ce9000d4ac7fda99eeb60fc"
POLARIS_ROWS = 51767

TASK_SPEC_COLUMN = "task_spec"
TASK_SPEC_SHA256_COLUMN = "task_sha256"


@dataclass(frozen=True)
class PublishedRelease:
    """The pinned release a selection recipe names."""

    uri: str
    revision: str
    repo: str
    rows: int
    sha256: str


def _download_tasks(repo: str, revision: str) -> Path:
    return Path(hf_hub_download(repo_id=repo, repo_type="dataset", filename="tasks.parquet", revision=revision))


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _publish(tasks: Path, card: str, repo: str) -> PublishedRelease:
    with tempfile.TemporaryDirectory(prefix="combined-release-") as directory:
        card_path = Path(directory) / "README.md"
        card_path.write_text(card)
        revision = publish(tasks, card_path, repo)
    rows = pq.ParquetFile(tasks).metadata.num_rows
    release = PublishedRelease(
        uri=f"hf://datasets/{repo}@{revision}/tasks.parquet",
        revision=revision,
        repo=repo,
        rows=rows,
        sha256=_file_sha256(tasks),
    )
    logger.info("published %s", release)
    return release


def calibforge_release(destination: Path) -> PublishedRelease:
    """Repair the published CalibForge V3 cohort and publish the lowered release."""
    source = _download_tasks(CALIBFORGE_REPO, CALIBFORGE_REVISION)
    summary = repair_calibforge_parquet(source, destination)
    if summary.total_rows != CALIBFORGE_ROWS:
        raise ValueError(f"CalibForge repair changed the cohort size: {summary.total_rows}")
    if len(summary.dep_repaired_ids) != 8:
        raise ValueError(
            f"CalibForge repair matched {len(summary.dep_repaired_ids)} verifier-dependency tasks, expected 8"
        )
    card = f"""---
license: other
---

# CalibForge V3 with AgentMachine grading

The 1,347 CalibForge V3 tasks from
[`{CALIBFORGE_REPO}`](https://huggingface.co/datasets/{CALIBFORGE_REPO}) with the
grader moved into the agent's machine and the eight verifier-dependency tasks
pre-installed, as in `experiments/post_training/task_curation/calibforge_repair.py`.

The task JSON is otherwise unchanged from the published V3 cohort pinned at
`{CALIBFORGE_REVISION}`.
"""
    return _publish(destination, card, "open-athena/calibforge-v3-agent-machine-repair-20261207-v1")


def polaris_release(destination: Path) -> PublishedRelease:
    """Filter the audited POLARIS drop locators out of the published cohort."""
    drops = load_audited_drops()
    source = _download_tasks(POLARIS_REPO, POLARIS_REVISION)
    table = pq.read_table(source)
    if table.num_rows != POLARIS_ROWS:
        raise ValueError(f"POLARIS cohort changed: {table.num_rows} rows, expected {POLARIS_ROWS}")
    kept = []
    dropped = 0
    for row in table.to_pylist():
        spec = json.loads(row[TASK_SPEC_COLUMN])
        locator = spec["source"]["row"]
        if locator in drops:
            dropped += 1
            continue
        kept.append(row)
    if dropped != len(drops):
        raise ValueError(f"Matched {dropped} audited POLARIS drops, expected {len(drops)}")
    pq.write_table(pa.Table.from_pylist(kept, schema=table.schema), destination)
    card = f"""# POLARIS-53K without the audited defective rows

The {len(kept)} tasks of
[`{POLARIS_REPO}`](https://huggingface.co/datasets/{POLARIS_REPO}) at
`{POLARIS_REVISION}` after dropping the {dropped} locators audited as
multi-part prompts with a single-valued reference (`MULTI_PARTIAL_KEY`) or as
prompts that need a missing figure (`MISSING_FIGURE`). Task JSON is unchanged.
"""
    return _publish(destination, card, "open-athena/polaris-project-polaris-dataset-53k-contracts-v7-drops-20261207-v1")


def _goedel_rows(iteration: str):
    local = Path(
        hf_hub_download(
            repo_id=GOEDEL_REPO,
            repo_type="dataset",
            filename=f"{iteration}/train.parquet",
            revision=GOEDEL_REVISION,
        )
    )
    return pq.ParquetFile(local)


def _proof_identity(task: TaskSpec) -> tuple[str, str]:
    """The frozen prefix and theorem statement that identify one proof task within its split."""
    contract = next(
        json.loads(resource_bytes(resource).decode())
        for resource in task.resources.verifier
        if resource.path == "config.json"
    )
    return " ".join(contract["prefix"].split()), " ".join(contract["statement"].split())


def goedel_release(destination: Path) -> PublishedRelease:
    """Convert the segment-0 Goedel-Prover-V3 trajectories into unique Lean kernel-replay tasks."""
    environment = environment_requirements(LEAN_KERNEL_GRADER_PACKAGES, built_environment(LEAN_KERNEL_GRADER_PACKAGES))
    context = ConversionContext({}, environment)
    records: list[dict[str, object]] = []
    rejections: Counter[str] = Counter()
    segments = 0
    repeats = 0
    for iteration in GOEDEL_ITERATIONS:
        seen: set[tuple[str, str]] = set()
        parquet = _goedel_rows(iteration)
        offset = 0
        for batch in parquet.iter_batches(batch_size=64):
            for index, data in enumerate(batch.to_pylist(), start=offset):
                if data.get("segment") != 0:
                    segments += 1
                    continue
                row = RawRow(
                    id=f"goedel-{iteration}-{index}",
                    source=Source(
                        dataset=GOEDEL_REPO,
                        revision=GOEDEL_REVISION,
                        row=f"{iteration}/train.parquet:{index}",
                        importer_revision="1",
                    ),
                    data=data,
                )
                task = convert_goedel_prover_v3(row, context)
                if isinstance(task, ImportRejection):
                    rejections[f"{task.kind}:{task.reason}"] += 1
                    continue
                identity = _proof_identity(task)
                if identity in seen:
                    repeats += 1
                    continue
                seen.add(identity)
                task_json = task.model_dump_json()
                records.append(
                    {
                        "id": task.id,
                        "path": task.id,
                        TASK_SPEC_COLUMN: task_json,
                        TASK_SPEC_SHA256_COLUMN: hashlib.sha256(task_json.encode()).hexdigest(),
                        "runtime": "{}",
                    }
                )
            offset += batch.num_rows
    if not records:
        raise ValueError("Goedel conversion produced no tasks")
    pq.write_table(pa.Table.from_pylist(records), destination)
    logger.info(
        "goedel: %d unique tasks, %d repeated proofs, %d non-initial segments, rejections %s",
        len(records),
        repeats,
        segments,
        dict(rejections),
    )
    card = f"""# Goedel-Prover-V3-train Lean 4 proof tasks

Segment-0 trajectories of
[`{GOEDEL_REPO}`](https://huggingface.co/datasets/{GOEDEL_REPO}) at
`{GOEDEL_REVISION}`, converted by
`experiments/post_training/task_curation/datasets/lean/goedel_prover_v3.py`.

Each task freezes the protected declaration extracted from the first pre-edit
`Main.lean` read and grades a replacement proof by Lean kernel replay. A split
keeps the first trajectory for each `(prefix, statement)`; `{repeats}` later
trajectories repeat an earlier theorem and are dropped. Validation splits are
not included. Rejections: `{json.dumps(dict(sorted(rejections.items())))}`.
"""
    return _publish(destination, card, "open-athena/goedel-prover-v3-train-iter12-dedup-20261207-v1")


GOEDEL_DEDUP_RELEASE_REPO = "open-athena/goedel-prover-v3-train-iter12-dedup-20261207-v1"
GOEDEL_DEDUP_RELEASE_REVISION = "141193515e14c82faed88f3d30583ded85869209"
GOEDEL_QC_CONTRACTS_URI = (
    "s3://marin-us-east-02a/marin/users/benfeuer/qc-goedel-launch27-20261215-v1/qualify-v1/repaired-contracts.json"
)
GOEDEL_QC_RECEIPT_URI = (
    "s3://marin-us-east-02a/marin/users/benfeuer/qc-goedel-launch27-20261215-v1/release-v1/rebuilt-actions.json"
)


def goedel_qc_release(destination: Path) -> PublishedRelease:
    """Rebuild the QC-repaired Goedel cohort and verify it against its published pin.

    The repair census and its pinned-image compiles ran outside this repo; the
    census-validated repaired contracts live at ``GOEDEL_QC_CONTRACTS_URI`` and
    the per-ID action receipt is the published release's manifest. Rebuilding
    must reproduce the published bytes exactly, so a contract or registry drift
    fails here instead of silently republishing a different release.
    """
    source = _download_tasks(GOEDEL_DEDUP_RELEASE_REPO, GOEDEL_DEDUP_RELEASE_REVISION)
    table = pq.read_table(source)
    rebuilt, actions = repair_release_rows(
        table.to_pylist(), json.loads(StoragePath(GOEDEL_QC_CONTRACTS_URI).read_text())
    )
    if len(rebuilt) != GOEDEL_QC_RELEASE_ROWS:
        raise ValueError(f"The rebuilt cohort has {len(rebuilt)} rows, expected {GOEDEL_QC_RELEASE_ROWS}")
    pq.write_table(pa.Table.from_pylist(rebuilt, schema=table.schema), destination)
    digest = _file_sha256(destination)
    if digest != GOEDEL_QC_RELEASE_SHA256:
        raise ValueError(
            f"The rebuilt cohort does not reproduce the published release: {digest} != {GOEDEL_QC_RELEASE_SHA256}"
        )
    receipt = {
        "source": f"{GOEDEL_DEDUP_RELEASE_REPO}@{GOEDEL_DEDUP_RELEASE_REVISION}",
        "actions": {
            task_id: action.receipt()
            for task_id, action in sorted(actions.items())
            if action.kind is not ActionKind.UNCHANGED
        },
    }
    (StoragePath(GOEDEL_QC_RECEIPT_URI)).write_text(json.dumps(receipt, indent=1) + "\n")
    return PublishedRelease(
        uri=f"hf://datasets/{GOEDEL_QC_RELEASE_REPO}@{GOEDEL_QC_RELEASE_REVISION}/tasks.parquet",
        revision=GOEDEL_QC_RELEASE_REVISION,
        repo=GOEDEL_QC_RELEASE_REPO,
        rows=GOEDEL_QC_RELEASE_ROWS,
        sha256=digest,
    )


@click.group()
def main() -> None:
    logging.basicConfig(level=logging.INFO)
    configure_coreweave_s3()


@main.command("calibforge")
@click.option("--tasks", type=click.Path(path_type=Path), required=True)
def calibforge_command(tasks: Path) -> None:
    click.echo(json.dumps(calibforge_release(tasks).__dict__, indent=2))


@main.command("polaris")
@click.option("--tasks", type=click.Path(path_type=Path), required=True)
def polaris_command(tasks: Path) -> None:
    click.echo(json.dumps(polaris_release(tasks).__dict__, indent=2))


@main.command("goedel")
@click.option("--tasks", type=click.Path(path_type=Path), required=True)
def goedel_command(tasks: Path) -> None:
    click.echo(json.dumps(goedel_release(tasks).__dict__, indent=2))


if __name__ == "__main__":
    main()
