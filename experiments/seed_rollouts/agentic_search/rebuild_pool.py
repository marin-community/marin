# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Rebuild the unified seed pool with both web-search sources bound to the offline retrieval environment.

The two sources keep every row. Each row gets a canonical TaskSpec carrying the OpenResearcher actor image,
its ``openresearcher-bm25:v1`` tool provider and the ``search``/``get_document`` tools, the prompt with the
abstention path, and a serialized verifyit judge grader whose inputs are the row's own upstream reference or
request text. The support bucket measured by ``corpus_support.py`` is recorded as a row label. The proof
manifest samples the first rows of each source for every teacher; the e2e run executes those shards through
``python -m marin.rollouts.shards``.
"""

import argparse
import hashlib
import json
import logging
from collections import Counter
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from marin.rollouts import shards
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import Boxed, StatedFormat, TaskSpec, VerifyitGrader, verifyit_spec

from experiments.post_training.task_curation.datasets.openresearcher.environment import ACTOR_IMAGE
from experiments.seed_rollouts.agentic.placement import placements
from experiments.seed_rollouts.agentic.teachers import teachers
from experiments.seed_rollouts.agentic_search.corpus_support import Row, SupportRecord, load_support, load_upstream
from experiments.seed_rollouts.agentic_search.sources import (
    ABSTENTION_REWARD,
    DEEP_RESEARCH_SOURCE,
    OPEN_DEEP_RESEARCH_SOURCE,
    SOURCES,
    build_task_spec,
    deep_research_grader,
    deep_research_prompt,
    open_deep_research_grader,
    open_deep_research_prompt,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("agentic-search-pool")

PREFIX = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222"
DEFAULT_POOL = f"{PREFIX}/seed_tasks.filtered.mode.graded.all.parquet"
DEFAULT_OUTPUT = f"{PREFIX}/agentic_search/seed_tasks.filtered.mode.graded.all.search.parquet"
DEFAULT_CHANGED = f"{PREFIX}/agentic_search/source_rows.parquet"
DEFAULT_PROOF = f"{PREFIX}/agentic_search/proof"
DEFAULT_SUPPORT = "s3://marin-us-east-02a/marin/rl-data/atlas/offline-search/agentic-search/2026.12.23.1"
ACTOR_ENVIRONMENT = {
    "type": "image",
    "image": ACTOR_IMAGE,
    "pullable_from_daytona_data": True,
    "notes": "Pinned OpenResearcher offline BM25 retrieval image (corpus 2026.12.23.2, index 2026.12.23.1)",
}


def _slug(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in text.lower()).strip("_")


def update_row(row: dict[str, Any], *, upstream_row: Row, record: SupportRecord) -> dict[str, Any]:
    """Bind one pool row to the offline search environment and its declared answer grader."""
    source = row["SOURCE"]
    if source == DEEP_RESEARCH_SOURCE:
        if upstream_row.reference is None:
            raise ValueError(f"{row['TASK_ID']}: DeepResearch row has no final answer")
        grader = deep_research_grader(upstream_row.question, upstream_row.reference)
        prompt = deep_research_prompt(upstream_row.question)
        answer_format: Boxed | StatedFormat = Boxed()
        extras = {"reference_chars": str(len(upstream_row.reference))}
    elif source == OPEN_DEEP_RESEARCH_SOURCE:
        if upstream_row.reference is not None:
            raise ValueError(f"{row['TASK_ID']}: Open-DeepResearch row unexpectedly carries a reference")
        grader = open_deep_research_grader(upstream_row.question)
        prompt = open_deep_research_prompt(upstream_row.question)
        answer_format = StatedFormat()
        extras = {"language": record.language}
    else:
        raise ValueError(f"Unexpected source in update_row: {source}")
    verifyit_spec(grader)
    labels: dict[str, str] = {
        "retrieval_support": record.bucket,
        "support_kind": record.support_kind,
        "support": str(record.support),
        "question_support": str(record.question_support),
        "abstention_reward": str(ABSTENTION_REWARD),
        "upstream_row": upstream_row.upstream_row,
        **extras,
    }
    revision = row["REVISION"].split("@", 1)[1] if "@" in row["REVISION"] else row["REVISION"]
    task = build_task_spec(
        row_key=row["POOL_TASK_KEY"],
        source=source,
        revision=revision,
        upstream_row=upstream_row.upstream_row,
        prompt=prompt,
        grader=grader,
        answer_format=answer_format,
        labels=labels,
    )
    spec_json = task.model_dump_json()
    TaskSpec.model_validate_json(spec_json)
    return {
        **row,
        "TASK": prompt,
        "GRADER": grader.model_dump_json(),
        "task_spec": spec_json,
        "ENVIRONMENT": json.dumps(ACTOR_ENVIRONMENT, ensure_ascii=False),
        "ENVIRONMENT_FILES": "",
        "WORKDIR": "/app",
        "HARNESS": "shell",
        "MODE": "agentic",
        "MODE_BASIS": "row_environment",
    }


def select_proof_rows(rows: list[dict[str, Any]], source: str, count: int) -> list[dict[str, Any]]:
    """Pick the first ``count`` rows of one source in pool order, keeping selection deterministic."""
    source_rows = sorted((row for row in rows if row["SOURCE"] == source), key=lambda row: row["TASK_ID"])
    if len(source_rows) < count:
        raise RuntimeError(f"Only {len(source_rows)} proof rows available for {source}")
    return source_rows[:count]


def proof_manifest(
    rows: list[dict[str, Any]],
    *,
    pool: str,
    pool_revision: str,
    tasks_per_source: int,
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    selected = {source: select_proof_rows(rows, source, tasks_per_source) for source in SOURCES}
    placement = placements()
    placed_teachers = {name: teacher for name, teacher in teachers().items() if name in placement}
    manifest_rows = []
    queue_position = 0
    for teacher_name, teacher in sorted(placed_teachers.items()):
        slot = placement[teacher_name].slot_for(0)
        for source in SOURCES:
            chosen = selected[source]
            manifest_rows.append(
                shards.ShardRow(
                    shard_id=f"search-proof-{_slug(source)}__{teacher_name}__shell__000",
                    source=source,
                    teacher=teacher_name,
                    teacher_repo=teacher.repo,
                    teacher_revision=teacher.revision,
                    teacher_license=teacher.license,
                    region=slot.region,
                    agentic=True,
                    harness="shell",
                    task_ids=tuple(row["TASK_ID"] for row in chosen),
                    task_keys=tuple(row["POOL_TASK_KEY"] for row in chosen),
                    atlas_source_id=None,
                    license_lineage=None,
                    sandbox_org=slot.org,
                    pool=pool,
                    pool_revision=pool_revision,
                ).model_dump(mode="json")
                | {"pass": 0, "queue_position": queue_position, "runner_stream": 0}
            )
            queue_position += 1
    return manifest_rows, {source: [row["TASK_ID"] for row in chosen] for source, chosen in selected.items()}


def _load_pool(path: str) -> tuple[pa.Table, list[dict[str, Any]]]:
    with StoragePath(path).open("rb") as handle:
        table = pq.read_table(handle)
    rows = table.to_pylist()
    log.info("loaded %d pool rows from %s", len(rows), path)
    return table, rows


def _update_pool_rows(
    rows: list[dict[str, Any]], upstream: dict[str, Row], support: dict[str, SupportRecord]
) -> Counter[str]:
    seen: Counter[str] = Counter()
    for position, row in enumerate(rows):
        source = row.get("SOURCE")
        if source not in SOURCES:
            row.setdefault("task_spec", None)
            continue
        seen[source] += 1
        task_id = row["TASK_ID"]
        upstream_row = upstream.get(task_id)
        record = support.get(task_id)
        if upstream_row is None:
            raise KeyError(f"{task_id}: no pinned upstream row")
        if record is None:
            raise KeyError(f"{task_id}: no support measurement record")
        if record.source != source:
            raise ValueError(f"{task_id}: support source {record.source} disagrees with {source}")
        if str(row["TASK"]).strip() != upstream_row.question.strip():
            raise ValueError(f"{task_id}: pool TASK does not match the upstream question/request")
        rows[position] = update_row(row, upstream_row=upstream_row, record=record)
    if seen.get(DEEP_RESEARCH_SOURCE) != 12_974 or seen.get(OPEN_DEEP_RESEARCH_SOURCE) != 2_216:
        raise RuntimeError(f"Unexpected source row counts in pool: {dict(seen)}")
    log.info("updated source rows: %s", dict(seen))
    return seen


def _validate_source_rows(rows: list[dict[str, Any]]) -> None:
    for row in rows:
        if row.get("SOURCE") not in SOURCES:
            continue
        task = TaskSpec.model_validate_json(row["task_spec"])
        if not isinstance(task.grader, VerifyitGrader):
            raise ValueError(f"{row['TASK_ID']}: grader is not a verifyit grader")
        verifyit_spec(task.grader)
        if set(task.environment_requirements.tool_providers) != {"retrieval"}:
            raise ValueError(f"{row['TASK_ID']}: missing retrieval provider")


def _parquet_bytes(table: pa.Table) -> bytes:
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="zstd")
    return sink.getvalue().to_pybytes()


def _write_pool(path: str, rows: list[dict[str, Any]], schema: pa.Schema, *, overwrite: bool) -> tuple[bytes, str]:
    if "task_spec" not in schema.names:
        schema = schema.append(pa.field("task_spec", pa.string()))
    pool_bytes = _parquet_bytes(pa.Table.from_pylist(rows, schema=schema))
    pool_revision = hashlib.sha256(pool_bytes).hexdigest()[:12]
    output = StoragePath(path)
    if output.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass --overwrite to replace it")
    output.parent.mkdirs()
    output.write_bytes(pool_bytes)
    return pool_bytes, pool_revision


def _publish_proof(
    rows: list[dict[str, Any]],
    *,
    pool: str,
    pool_revision: str,
    tasks_per_source: int,
    proof_root: str,
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    manifest_rows, selected = proof_manifest(
        rows, pool=pool, pool_revision=pool_revision, tasks_per_source=tasks_per_source
    )
    proof = StoragePath(proof_root)
    proof.mkdirs()
    (proof / "manifest.parquet").write_bytes(_parquet_bytes(pa.Table.from_pylist(manifest_rows)))
    return manifest_rows, selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-pool", default=DEFAULT_POOL)
    parser.add_argument("--output-pool", default=DEFAULT_OUTPUT)
    parser.add_argument("--changed-output", default=DEFAULT_CHANGED)
    parser.add_argument("--proof-root", default=DEFAULT_PROOF)
    parser.add_argument("--support-root", default=DEFAULT_SUPPORT)
    parser.add_argument("--tasks-per-source", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    arguments = parser.parse_args()
    configure_coreweave_s3()

    support, support_manifest = load_support(arguments.support_root)
    deep_research, open_deep_research = load_upstream()
    upstream = {row.task_id: row for row in (*deep_research, *open_deep_research)}
    log.info("support rows: %d; upstream rows: %d", len(support), len(upstream))

    table, rows = _load_pool(arguments.input_pool)
    counts = _update_pool_rows(rows, upstream, support)
    _validate_source_rows(rows)
    _, pool_revision = _write_pool(arguments.output_pool, rows, table.schema, overwrite=arguments.overwrite)
    source_rows = [row for row in rows if row.get("SOURCE") in SOURCES]
    changed = StoragePath(arguments.changed_output)
    changed.parent.mkdirs()
    schema = (
        table.schema if "task_spec" in table.schema.names else table.schema.append(pa.field("task_spec", pa.string()))
    )
    changed.write_bytes(_parquet_bytes(pa.Table.from_pylist(source_rows, schema=schema)))

    manifest_rows, selected = _publish_proof(
        source_rows,
        pool=arguments.output_pool,
        pool_revision=pool_revision,
        tasks_per_source=arguments.tasks_per_source,
        proof_root=arguments.proof_root,
    )
    inventory = {
        "input_pool": arguments.input_pool,
        "output_pool": arguments.output_pool,
        "output_pool_revision": pool_revision,
        "changed_output": arguments.changed_output,
        "total_rows": len(rows),
        "source_rows": dict(counts),
        "support_root": arguments.support_root,
        "support_manifest": support_manifest,
        "proof_manifest": f"{arguments.proof_root}/manifest.parquet",
        "proof_sources": selected,
        "proof_shards": len(manifest_rows),
        "support_buckets": {
            source: dict(
                sorted(Counter(support[row["TASK_ID"]].bucket for row in source_rows if row["SOURCE"] == source).items())
            )
            for source in SOURCES
        },
    }
    proof = StoragePath(arguments.proof_root)
    (proof / "inventory.json").write_text(json.dumps(inventory, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    log.info("done: %s", json.dumps(inventory, sort_keys=True))


if __name__ == "__main__":
    main()
