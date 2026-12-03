# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Derive the served release's carried outputs for the Cascade-2 MOPD census-reentry improve.

The coordinator's ruling (#12714, 2026-12-02): the improve-diff conservation partition and the
SourceTextPopulation are deterministic derivations, not hand-composed documents. This script
calls the ingest flow's own functions — ``served_rows``, ``release_rows``, ``partition`` and
``write_text_population`` — over the sha-pinned served and candidate release bytes, seals each
result, and uploads it under the Atlas improve prefix with the producer revision, the function
names and the input digests. Every sealed document is labelled "derived at improve time from
pinned served bytes".
"""

import argparse
import hashlib
import json
import os

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from marin.execution.artifact import ArtifactRecord, result_type_name, write_record
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.task_curation.ingest_stages.improve_diff import (
    ROW_LOCATOR_COLUMN,
    TASK_COLUMN,
    partition,
    release_rows,
)
from experiments.post_training.task_curation.ingest_stages.ruled_exclusions import load_ruled_exclusions
from experiments.post_training.task_curation.intake_population import RENDERER_VERSION
from experiments.post_training.task_curation.lexical_artifacts import SourceTextPopulation
from experiments.post_training.task_curation.lexical_contamination import write_text_population

PARENT_REPO = "open-athena/nemotron-nemotron-cascade-2-rl-data-mopd-d9411399-retained-20261116-b-v1"
UPSTREAM_REPO = "nvidia/Nemotron-Cascade-2-RL-data"
UPSTREAM_REVISION = "05bbaf03bac608e804efc86c5f8bf99844f2d197"
PRODUCER_NOTE = "derived at improve time from pinned served bytes"


def hf_bytes(repo: str, path: str, revision: str) -> bytes:
    return open(hf_hub_download(repo, path, repo_type="dataset", revision=revision), "rb").read()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-repo", required=True)
    parser.add_argument("--candidate-revision", required=True)
    parser.add_argument("--served-revision", required=True, help=f"{PARENT_REPO} revision")
    parser.add_argument("--output-prefix", required=True, help="Atlas improve prefix for the sealed derivations")
    parser.add_argument("--scratch", default="/tmp/mopd-derive")
    args = parser.parse_args()

    configure_coreweave_s3()

    os.makedirs(args.scratch, exist_ok=True)

    served_bytes = hf_bytes(PARENT_REPO, "tasks.parquet", args.served_revision)
    served_sha = hashlib.sha256(served_bytes).hexdigest()
    served_path = os.path.join(args.scratch, "served-tasks.parquet")
    with open(served_path, "wb") as stream:
        stream.write(served_bytes)
    candidate_bytes = hf_bytes(args.candidate_repo, "tasks.parquet", args.candidate_revision)
    candidate_sha = hashlib.sha256(candidate_bytes).hexdigest()
    candidate_path = os.path.join(args.scratch, "candidate-tasks.parquet")
    with open(candidate_path, "wb") as stream:
        stream.write(candidate_bytes)
    upstream_bytes = hf_bytes(UPSTREAM_REPO, "MOPD/train.jsonl", UPSTREAM_REVISION)
    upstream_sha = hashlib.sha256(upstream_bytes).hexdigest()

    # The served rows in the improve diff's own shape: positional locator + TaskSpec document,
    # built exactly as the host's served_release_document builds them.
    served_rows_doc = []
    for index, record in enumerate(pq.read_table(served_path).to_pylist()):
        served_rows_doc.append(
            {
                ROW_LOCATOR_COLUMN: f"tasks.parquet:{index}",
                TASK_COLUMN: (
                    json.loads(record["task_spec"]) if isinstance(record["task_spec"], str) else record["task_spec"]
                ),
            }
        )
    served = {}
    locator_identities = {}
    for record in served_rows_doc:
        document = record[TASK_COLUMN]
        identity = document.get("id")
        if not isinstance(identity, str) or not identity:
            raise SystemExit(f"served row at {record[ROW_LOCATOR_COLUMN]} carries no stable id")
        served[identity] = document
        locator_identities[record[ROW_LOCATOR_COLUMN]] = identity
    candidate = release_rows(f"file://{candidate_path}")

    ruled = set()
    for entry in load_ruled_exclusions("Nemotron:Nemotron-Cascade-2-RL-data/MOPD"):
        if entry.task_id not in locator_identities:
            raise SystemExit(
                f"ruled exclusion {entry.task_id} is absent from the served release's locators; "
                "refusing to partition without it"
            )
        ruled.add(locator_identities[entry.task_id])
    manifest = partition(served, candidate, ruled)

    diff_provenance = {
        "label": PRODUCER_NOTE,
        "producer_revision": os.environ.get("ATLAS_DERIVE_SOURCE_REVISION", "unrecorded"),
        "functions": [
            "experiments.post_training.task_curation.ingest_stages.improve_diff.served_rows",
            "experiments.post_training.task_curation.ingest_stages.improve_diff.release_rows",
            "experiments.post_training.task_curation.ingest_stages.improve_diff.partition",
        ],
        "inputs": {
            "served-tasks-parquet": {
                "uri": f"hf://datasets/{PARENT_REPO}@{args.served_revision}/tasks.parquet",
                "sha256": served_sha,
            },
            "candidate-tasks-parquet": {
                "uri": f"hf://datasets/{args.candidate_repo}@{args.candidate_revision}/tasks.parquet",
                "sha256": candidate_sha,
            },
        },
        "counts": {
            "served": manifest.served_count,
            "candidate": manifest.candidate_count,
            "unchanged": manifest.unchanged_count,
            "improved": manifest.improved_count,
            "dropped": manifest.dropped_count,
        },
    }
    # The carried output must be the RowDiffManifest itself: declare and the ruled witness
    # validate it directly.
    diff_uri = f"{args.output_prefix}/improve-diff-v1/improve-diff.json"
    StoragePath(diff_uri).write_text(json.dumps(manifest.model_dump(mode="json"), indent=1))
    diff_sha = hashlib.sha256(StoragePath(diff_uri).read_bytes()).hexdigest()
    derivation_uri = f"{args.output_prefix}/improve-diff-v1/derivation-record.json"
    StoragePath(derivation_uri).write_text(json.dumps(diff_provenance, indent=1))
    derivation_sha = hashlib.sha256(StoragePath(derivation_uri).read_bytes()).hexdigest()

    # The served conversion's text population, through the flow's own population writer.
    documents = ((json.loads(record["task_spec"]), {}) for record in pq.read_table(served_path).to_pylist())
    population_path = f"{args.output_prefix}/population-v1"
    files = write_text_population(documents, population_path)
    population = SourceTextPopulation(
        path=population_path,
        source_id="Nemotron:Nemotron-Cascade-2-RL-data/MOPD",
        dataset_id=UPSTREAM_REPO,
        dataset_revision=UPSTREAM_REVISION,
        source_version=args.served_revision,
        converter_revision=args.served_revision,
        text_renderer_version=RENDERER_VERSION,
        task_count=files.task_count,
        text_sha256=files.text_sha256,
        task_specs_sha256=files.task_specs_sha256,
        main_output_dir=files.main_output_dir,
        specs_output_dir=files.specs_output_dir,
        converter_rejections={},
        admission_rejections={},
        within_source_dedup={
            "raw_count": files.raw_task_count,
            "unique_count": files.task_count,
            "within_source_duplicates": files.within_source_duplicates,
            "drop_manifest_uri": files.drop_manifest_uri,
        },
    )
    write_record(
        ArtifactRecord(
            output_path=population_path,
            result_type=result_type_name(SourceTextPopulation),
            result=population.result_payload(),
        )
    )
    record_uri = f"{population_path}/population-record.json"
    population_record = {
        "label": PRODUCER_NOTE,
        "producer_revision": os.environ.get("ATLAS_DERIVE_SOURCE_REVISION", "unrecorded"),
        "functions": [
            "experiments.post_training.task_curation.lexical_contamination.write_text_population",
        ],
        "inputs": {
            "served-tasks-parquet": {
                "uri": f"hf://datasets/{PARENT_REPO}@{args.served_revision}/tasks.parquet",
                "sha256": served_sha,
            }
        },
        "task_count": population.task_count,
        "task_specs_sha256": population.task_specs_sha256,
    }
    StoragePath(record_uri).write_text(json.dumps(population_record, indent=1))
    record_sha = hashlib.sha256(StoragePath(record_uri).read_bytes()).hexdigest()
    # The carried output must be the SourceTextPopulation itself: census and publish read it
    # directly.
    population_uri = f"{population_path}/population.json"
    StoragePath(population_uri).write_text(json.dumps(population.model_dump(mode="json"), indent=1))
    population_sha = hashlib.sha256(StoragePath(population_uri).read_bytes()).hexdigest()

    upstream_uri = f"{args.output_prefix}/staged-upstream-v1/MOPD-train.jsonl"
    StoragePath(upstream_uri).write_bytes(upstream_bytes)
    staged_note = {
        "label": (
            "no served staged document existed; the served release's stage-upstream bytes are the "
            "pinned public upstream, bound here by sha256"
        ),
        "upstream": {
            "uri": f"hf://datasets/{UPSTREAM_REPO}@{UPSTREAM_REVISION}/MOPD/train.jsonl",
            "sha256": upstream_sha,
        },
    }
    note_uri = f"{args.output_prefix}/staged-upstream-v1/absence-record.json"
    StoragePath(note_uri).write_text(json.dumps(staged_note, indent=1))
    note_sha = hashlib.sha256(StoragePath(note_uri).read_bytes()).hexdigest()

    print(
        json.dumps(
            {
                "diff": {
                    "uri": diff_uri,
                    "sha256": diff_sha,
                    "derivation-record": {"uri": derivation_uri, "sha256": derivation_sha},
                    "counts": {
                        "served": manifest.served_count,
                        "candidate": manifest.candidate_count,
                        "unchanged": manifest.unchanged_count,
                        "improved": manifest.improved_count,
                        "dropped": manifest.dropped_count,
                    },
                },
                "population": {
                    "document": {"uri": population_uri, "sha256": population_sha},
                    "record": {"uri": record_uri, "sha256": record_sha},
                    "task_count": population.task_count,
                    "task_specs_sha256": population.task_specs_sha256,
                    "path": population.path,
                },
                "staged-upstream": {"absence-record": {"uri": note_uri, "sha256": note_sha}},
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
