# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fill an exact CPU BF16 cache through disjoint, restartable regional partitions."""

import hashlib
import logging
import sqlite3
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import partial
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from finestore.reader import ReadView
from marin.processing.embeddings.harrier import HarrierConfig, load_harrier
from pydantic import BaseModel, ConfigDict, Field
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256
from taskcompendium.pipeline.curriculum.embedding import (
    EMBEDDING_CACHE_SHARDS,
    _embed_batches,
    embedding_cache_partition,
    embedding_cache_path,
    embedding_key,
)
from taskcompendium.pipeline.curriculum.models import EmbeddingSpec
from zephyr.dataset import ShardInfo

from experiments.post_training.task_curation.ingest_stages.placement import regional_worker
from experiments.post_training.task_curation.release_stages import embedding_execution as execution
from experiments.post_training.task_curation.release_stages import guard
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref, seal_json

logger = logging.getLogger(__name__)
SHARDS = 16
WORKERS = 32


class CpuEmbeddingPlan(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: Literal["atlas-cpu-embedding-plan-v1"] = "atlas-cpu-embedding-plan-v1"
    inputs: ArtifactRef
    inventory: ArtifactRef
    producer_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    producer_tree_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    cache_key_code: dict[str, str]
    cluster: str
    artifact_root: str


class CpuPartition(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    partition: int = Field(ge=0, lt=EMBEDDING_CACHE_SHARDS)
    rows: int = Field(ge=0)
    keys_sha256: str
    records: ArtifactRef


class PreparedCpuEmbeddings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: Literal["atlas-cpu-embedding-prepared-v1"] = "atlas-cpu-embedding-prepared-v1"
    plan: ArtifactRef
    partitions: tuple[CpuPartition, ...]
    unique_texts: int


def prepare_plan(reference: ArtifactRef, repo_root: Path) -> ArtifactRef:
    """Bind the original immutable inventory and unchanged cache identity implementation."""
    inputs = execution.EmbeddingExecutionInputs.model_validate(read_ref(reference))
    execution.verify_inputs(inputs)
    inventory = execution.verified_inventory(inputs)
    codes = {}
    for relative in execution.CACHE_KEY_CODE:
        old = subprocess.check_output(["git", "show", f"{inputs.producer_revision}:{relative}"], cwd=repo_root)
        current = (repo_root / relative).read_bytes()
        if old != current:
            raise ValueError("CPU continuation changed cache key, rendering or partition identity")
        codes[relative] = hashlib.sha256(current).hexdigest()
    revision = guard.repo_head(repo_root)
    plan = CpuEmbeddingPlan(
        inputs=reference,
        inventory=inventory.reference,
        producer_revision=revision,
        producer_tree_sha=subprocess.check_output(
            ["git", "rev-parse", f"{revision}^{{tree}}"], cwd=repo_root, text=True
        ).strip(),
        cache_key_code=codes,
        cluster=inputs.cluster,
        artifact_root=str(StoragePath(inputs.artifact_root) / "cpu-shards"),
    )
    document = plan.model_dump(mode="json")
    return seal_json(str(StoragePath(plan.artifact_root) / "plans" / f"{canonical_sha256(document)}.json"), document)


@dataclass(frozen=True)
class CpuWorkerInputs:
    plan: CpuEmbeddingPlan
    inputs: execution.EmbeddingExecutionInputs


def worker_inputs(reference: ArtifactRef, repo_root: Path) -> CpuWorkerInputs:
    plan = CpuEmbeddingPlan.model_validate(read_ref(reference))
    inputs = execution.EmbeddingExecutionInputs.model_validate(read_ref(plan.inputs))
    if guard.attested_revision() != plan.producer_revision:
        raise ValueError("CPU continuation differs from its sealed executable")
    guard.assert_submission_allowed(repo_root)
    regional_worker(plan.cluster, plan.artifact_root, plan.artifact_root)
    if plan.cluster != inputs.cluster or plan.artifact_root != str(StoragePath(inputs.artifact_root) / "cpu-shards"):
        raise ValueError("CPU continuation changed its frozen region or cache scope")
    if plan.inventory != execution.verified_inventory(inputs).reference:
        raise ValueError("CPU continuation changed its frozen inventory")
    if set(plan.cache_key_code) != set(execution.CACHE_KEY_CODE) or any(
        hashlib.sha256((repo_root / name).read_bytes()).hexdigest() != digest
        for name, digest in plan.cache_key_code.items()
    ):
        raise ValueError("CPU continuation changed cache identity code")
    return CpuWorkerInputs(plan, inputs)


def plan_root(plan: CpuEmbeddingPlan, reference: ArtifactRef) -> StoragePath:
    return StoragePath(plan.artifact_root) / reference.sha256


def prepare_partitions(reference: ArtifactRef, *, repo_root: Path) -> ArtifactRef:
    """Verify all text coverage once and export the complete deterministic partition map."""
    context = worker_inputs(reference, repo_root)
    plan, inputs = context.plan, context.inputs
    root = plan_root(plan, reference)
    pointer = root / "prepared.ref.json"
    if pointer.exists():
        result = ArtifactRef.model_validate_json(pointer.read_bytes())
        verified_prepared(plan, reference, result)
        return result
    partitions = []
    with TemporaryDirectory(prefix="atlas-cpu-keys-") as temporary:
        with sqlite3.connect(Path(temporary) / "texts.sqlite") as database:
            counts = execution._populate_texts(inputs, database)
            if counts.scanned != inputs.expected_task_count:
                raise ValueError("CPU preparation lost frozen task inputs")
            for partition in range(EMBEDDING_CACHE_SHARDS):
                rows = [
                    {"embedding_key": key, "text": text}
                    for key, text in database.execute(
                        "SELECT key,text FROM texts WHERE part=? ORDER BY key", (partition,)
                    )
                ]
                sink = pa.BufferOutputStream()
                pq.write_table(
                    pa.Table.from_pylist(
                        rows, schema=pa.schema([("embedding_key", pa.string()), ("text", pa.string())])
                    ),
                    sink,
                )
                raw = sink.getvalue().to_pybytes()
                digest = hashlib.sha256(raw).hexdigest()
                path = root / "partitions" / f"{partition:04d}-{digest}.parquet"
                if path.exists():
                    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                        raise ValueError("Existing CPU partition bytes differ")
                else:
                    path.write_bytes(raw, auto_mkdir=True)
                partitions.append(
                    CpuPartition(
                        partition=partition,
                        rows=len(rows),
                        keys_sha256=canonical_sha256([r["embedding_key"] for r in rows]),
                        records=ArtifactRef(uri=str(path), sha256=digest),
                    )
                )
                logger.info("CPU_PREPARE_PARTITION completed=%d total=%d", partition + 1, EMBEDDING_CACHE_SHARDS)
    prepared = PreparedCpuEmbeddings(
        plan=reference, partitions=tuple(partitions), unique_texts=sum(p.rows for p in partitions)
    )
    if prepared.unique_texts != execution.verified_inventory(inputs).inventory.unique_texts:
        raise ValueError("CPU partition map changed the complete inventory count")
    document = prepared.model_dump(mode="json")
    result = seal_json(str(root / "prepared.json"), document)
    seal_json(str(pointer), result.model_dump(mode="json"))
    return result


def verified_prepared(
    plan: CpuEmbeddingPlan, reference: ArtifactRef, prepared_ref: ArtifactRef | None = None
) -> PreparedCpuEmbeddings:
    if prepared_ref is None:
        prepared_ref = ArtifactRef.model_validate_json((plan_root(plan, reference) / "prepared.ref.json").read_bytes())
    prepared = PreparedCpuEmbeddings.model_validate(read_ref(prepared_ref))
    if prepared.plan != reference or [p.partition for p in prepared.partitions] != list(range(EMBEDDING_CACHE_SHARDS)):
        raise ValueError("CPU prepared partitions do not exactly cover their sealed plan")
    inputs = execution.EmbeddingExecutionInputs.model_validate(read_ref(plan.inputs))
    if (
        prepared.unique_texts != sum(p.rows for p in prepared.partitions)
        or prepared.unique_texts != execution.verified_inventory(inputs).inventory.unique_texts
    ):
        raise ValueError("CPU prepared partitions do not conserve exact keys")
    return prepared


def partition_rows(partition: CpuPartition, spec: EmbeddingSpec) -> list[dict]:
    raw = StoragePath(partition.records.uri).read_bytes()
    if hashlib.sha256(raw).hexdigest() != partition.records.sha256:
        raise ValueError("CPU partition input digest differs")
    rows = pq.read_table(pa.BufferReader(raw)).to_pylist()
    keys = [r["embedding_key"] for r in rows]
    if len(keys) != partition.rows or len(set(keys)) != len(keys) or canonical_sha256(keys) != partition.keys_sha256:
        raise ValueError("CPU partition keys differ from their sealed inventory")
    if any(
        embedding_cache_partition(r["embedding_key"]) != partition.partition
        or embedding_key(r["text"], spec) != r["embedding_key"]
        for r in rows
    ):
        raise ValueError("CPU partition key does not bind its exact spec, text or ownership")
    return rows


def verify_cached(rows: list[dict], inputs: execution.EmbeddingExecutionInputs, partition: int) -> None:
    root = str(StoragePath(inputs.cache_root) / "vectors")
    view = ReadView(embedding_cache_path(root, partition))
    for start in range(0, len(rows), execution.CACHE_BATCH_SIZE):
        keys = [r["embedding_key"] for r in rows[start : start + execution.CACHE_BATCH_SIZE]]
        values = view.read_blobs(keys)
        if set(values) != set(keys):
            raise ValueError("CPU cache completion omits exact keys")
        for value in values.values():
            vector = np.frombuffer(value, dtype="<f4")
            if vector.shape != (inputs.spec.dimensions,) or not np.isfinite(vector).all() or not np.any(vector):
                raise ValueError("CPU cache completion has an invalid vector")


@dataclass
class MeasuredCpuProvider:
    config: HarrierConfig
    rows: int = 0
    seconds: float = 0

    def embed(self, texts: list[str]) -> np.ndarray:
        started = time.monotonic()
        result = load_harrier(self.config).embed(texts)
        elapsed = time.monotonic() - started
        self.seconds += elapsed
        logger.info("CPU_BATCH_EMBEDDED rows=%d seconds=%.3f", len(texts), elapsed)
        self.rows += len(texts)
        return result


def initialize_cpu_worker() -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    configure_coreweave_s3()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)


def reference_config(inputs: execution.EmbeddingExecutionInputs) -> HarrierConfig:
    """Use the original CPU model, batching and arithmetic configuration unchanged."""
    return HarrierConfig(
        model=inputs.spec.model,
        revision=inputs.spec.revision,
        tokenizer_revision=inputs.spec.tokenizer_revision,
        dimensions=inputs.spec.dimensions,
        max_tokens=inputs.spec.max_tokens,
        compute_dtype=inputs.spec.compute_dtype,
        device="cpu",
        cpu_threads=4,
    )


def fill_partition(
    partition: CpuPartition, *, inputs: execution.EmbeddingExecutionInputs, reference: ArtifactRef, root: str
) -> ArtifactRef:
    """Checkpoint only a fully verified partition; retry partial committed batches in place."""
    if version("torch") != "2.11.0+cpu":
        raise ValueError("CPU embedding requires the frozen CPU Torch wheel")
    rows = partition_rows(partition, inputs.spec)
    receipt = StoragePath(root) / "completed-partitions" / f"{partition.partition:04d}.json"
    if receipt.exists():
        ref = ArtifactRef(uri=str(receipt), sha256=hashlib.sha256(receipt.read_bytes()).hexdigest())
        document = read_ref(ref)
        if document["plan"] != reference.model_dump(mode="json") or document["partition"] != partition.model_dump(
            mode="json"
        ):
            raise ValueError("Completed CPU partition belongs to other inputs")
        verify_cached(rows, inputs, partition.partition)
        return ref
    config = reference_config(inputs)
    provider = MeasuredCpuProvider(config)
    vectors = _embed_batches(
        (rows[i : i + execution.CACHE_BATCH_SIZE] for i in range(0, len(rows), execution.CACHE_BATCH_SIZE)),
        ShardInfo(partition.partition, EMBEDDING_CACHE_SHARDS),
        spec=inputs.spec,
        embedder_factory=lambda: provider,
        cache_root=str(StoragePath(inputs.cache_root) / "vectors"),
        cache_read_roots=tuple(str(StoragePath(p) / "vectors") for p in inputs.cache_read_roots),
    )
    if sum(1 for _ in vectors) != partition.rows:
        raise ValueError("CPU partition computation omitted rows")
    verify_cached(rows, inputs, partition.partition)
    result = seal_json(
        str(receipt),
        {
            "kind": "atlas-cpu-embedding-partition-v1",
            "plan": reference.model_dump(mode="json"),
            "partition": partition.model_dump(mode="json"),
            "computed": provider.rows,
            "reused": partition.rows - provider.rows,
            "provider_seconds": provider.seconds,
            "torch": version("torch"),
            "config": asdict(config),
            "completed_at": datetime.now(UTC).isoformat(),
        },
    )
    logger.info(
        "CPU_PARTITION_COMPLETE partition=%d rows=%d computed=%d reused=%d seconds=%.2f",
        partition.partition,
        partition.rows,
        provider.rows,
        partition.rows - provider.rows,
        provider.seconds,
    )
    return result


def run_shard(reference: ArtifactRef, shard: int, *, repo_root: Path) -> ArtifactRef:
    context = worker_inputs(reference, repo_root)
    plan, inputs = context.plan, context.inputs
    if not 0 <= shard < SHARDS:
        raise ValueError("CPU shard is outside its registered partition map")
    prepared = verified_prepared(plan, reference)
    partitions = [p for p in prepared.partitions if p.partition % SHARDS == shard]
    root = plan_root(plan, reference)
    with ProcessPoolExecutor(
        max_workers=WORKERS, mp_context=get_context("spawn"), initializer=initialize_cpu_worker
    ) as pool:
        receipts = list(
            pool.map(partial(fill_partition, inputs=inputs, reference=reference, root=str(root)), partitions)
        )
    result = seal_json(
        str(root / "shards" / f"s{shard:02d}.json"),
        {
            "kind": "atlas-cpu-embedding-shard-v1",
            "plan": reference.model_dump(mode="json"),
            "shard": shard,
            "partitions": [r.model_dump(mode="json") for r in receipts],
            "rows": sum(p.rows for p in partitions),
        },
    )
    seal_json(str(root / "shards" / f"s{shard:02d}.ref.json"), result.model_dump(mode="json"))
    return result


def verify_partition(partition: CpuPartition, *, inputs: execution.EmbeddingExecutionInputs) -> int:
    rows = partition_rows(partition, inputs.spec)
    verify_cached(rows, inputs, partition.partition)
    return len(rows)


def verified_shards(
    context: CpuWorkerInputs, reference: ArtifactRef, prepared: PreparedCpuEmbeddings
) -> tuple[ArtifactRef, ...]:
    """Require complete, non-overlapping partition lineage from all registered shards."""
    plan, inputs = context.plan, context.inputs
    root = plan_root(plan, reference)
    receipts = {}
    shards = []
    for shard in range(SHARDS):
        ref = ArtifactRef.model_validate_json((root / "shards" / f"s{shard:02d}.ref.json").read_bytes())
        document = read_ref(ref)
        if (
            document["kind"] != "atlas-cpu-embedding-shard-v1"
            or document["plan"] != reference.model_dump(mode="json")
            or document["shard"] != shard
            or document["rows"] != sum(p.rows for p in prepared.partitions if p.partition % SHARDS == shard)
        ):
            raise ValueError("CPU shard receipt belongs to another continuation")
        expected = {p.partition for p in prepared.partitions if p.partition % SHARDS == shard}
        found = set()
        for record in document["partitions"]:
            part_ref = ArtifactRef.model_validate(record)
            proof = read_ref(part_ref)
            partition = CpuPartition.model_validate(proof["partition"])
            if (
                proof["plan"] != reference.model_dump(mode="json")
                or partition.partition not in expected
                or partition.partition in found
            ):
                raise ValueError("CPU shard repeats or invents a partition proof")
            if (
                partition != prepared.partitions[partition.partition]
                or proof["computed"] + proof["reused"] != partition.rows
                or proof["torch"] != "2.11.0+cpu"
                or proof["config"] != asdict(reference_config(inputs))
            ):
                raise ValueError("CPU partition proof differs from its sealed inputs")
            found.add(partition.partition)
            receipts[partition.partition] = part_ref
        if found != expected:
            raise ValueError("CPU shard completion omits partitions")
        shards.append(ref)
    if len(receipts) != EMBEDDING_CACHE_SHARDS:
        raise ValueError("CPU shard lineage omits exact partitions")
    return tuple(shards)


def verified_cache(inputs: execution.EmbeddingExecutionInputs, prepared: PreparedCpuEmbeddings) -> None:
    """Scan every sealed key and stored vector before recording CPU completion."""
    with ProcessPoolExecutor(max_workers=8, mp_context=get_context("spawn"), initializer=initialize_cpu_worker) as pool:
        rows = sum(pool.map(partial(verify_partition, inputs=inputs), prepared.partitions))
    if rows != prepared.unique_texts:
        raise ValueError("CPU completion does not conserve every unique text")


def select_completed_cache(
    context: CpuWorkerInputs, reference: ArtifactRef, prepared: PreparedCpuEmbeddings, shards: tuple[ArtifactRef, ...]
) -> ArtifactRef:
    """Seal verified completion and its CPU runtime selection together."""
    plan, inputs = context.plan, context.inputs
    root = plan_root(plan, reference)
    result = seal_json(
        str(root / "completion.json"),
        {
            "kind": "atlas-cpu-embedding-completion-v1",
            "plan": reference.model_dump(mode="json"),
            "inputs": plan.inputs.model_dump(mode="json"),
            "inventory": plan.inventory.model_dump(mode="json"),
            "unique_texts": prepared.unique_texts,
            "partitions": len(prepared.partitions),
            "embedding_spec_sha256": canonical_sha256(inputs.spec.model_dump(mode="json")),
            "shards": [r.model_dump(mode="json") for r in shards],
        },
    )
    selected = execution.EmbeddingSelection(inputs=plan.inputs, inventory=plan.inventory, cpu_completion=result)
    selection = seal_json(str(root / "selection.json"), selected.model_dump(mode="json"))
    seal_json(str(StoragePath(inputs.artifact_root) / execution.SELECTION_REFERENCE), selection.model_dump(mode="json"))
    return result


def complete(reference: ArtifactRef, *, repo_root: Path) -> ArtifactRef:
    """Require all partition proofs and vectors before selecting the shared CPU cache."""
    context = worker_inputs(reference, repo_root)
    prepared = verified_prepared(context.plan, reference)
    shards = verified_shards(context, reference, prepared)
    verified_cache(context.inputs, prepared)
    return select_completed_cache(context, reference, prepared, shards)
