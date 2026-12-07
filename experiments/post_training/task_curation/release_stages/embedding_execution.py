# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind exact cache reuse and measured accelerator parity to an immutable release."""

import hashlib
import heapq
import json
import logging
import sqlite3
import subprocess
import time
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, Self
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from finestore.reader import ReadView
from marin.execution.artifact import read_record
from marin.processing.embeddings.harrier import CUDA_NUMERICS, CudaNumerics
from pydantic import BaseModel, ConfigDict, Field, model_validator
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256
from taskcompendium.pipeline.curriculum.alignment import CurriculumAnchor
from taskcompendium.pipeline.curriculum.embedding import (
    EMBEDDING_CACHE_SHARDS,
    embedding_cache_partition,
    embedding_cache_path,
    read_embedding_cache,
    text_record,
)
from taskcompendium.pipeline.curriculum.models import EmbeddingSpec
from taskcompendium.pipeline.semantics import DescriptionStatus

from experiments.post_training.task_curation.curriculum_backfill import (
    harrier_embedding_spec,
    prepared_curriculum,
    run_stage,
)
from experiments.post_training.task_curation.embedding import SemanticArtifact
from experiments.post_training.task_curation.harrier_parity import (
    MIN_AREA_AGREEMENT,
    MIN_VECTOR_COSINE,
    PARITY_SAMPLE_SIZE,
    accepted_parity,
    validate_bundle,
)
from experiments.post_training.task_curation.ingest_stages.placement import regional_worker
from experiments.post_training.task_curation.release_stages import guard
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref, seal_json

logger = logging.getLogger(__name__)
INVENTORY_REFERENCE = "inventory.ref.json"
SELECTION_REFERENCE = "selection.ref.json"
CACHE_BATCH_SIZE = 256


@dataclass(frozen=True)
class TextCounts:
    scanned: int
    ready: int
    descriptions: int


@dataclass(frozen=True)
class CacheInventorySnapshot:
    hits_by_root: dict[str, int]
    parity_tasks: list[dict]


@dataclass(frozen=True)
class ExecutionBindingInputs:
    release_id: str
    plan: ArtifactRef
    corpus: ArtifactRef
    output_root: str
    region_prefix: str
    expected_source_count: int
    expected_task_count: int
    selection_root: str | None = None
    require_cpu_completion: bool = False


def shared_cache_root(region_prefix: str, spec: EmbeddingSpec) -> str:
    return str(
        StoragePath(region_prefix) / "embedding-cache" / "shared-v1" / canonical_sha256(spec.model_dump(mode="json"))
    )


class EmbeddingExecutionInputs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-embedding-execution-inputs-v1"] = "atlas-embedding-execution-inputs-v1"
    plan: ArtifactRef
    prior_plan: ArtifactRef
    corpus: ArtifactRef
    descriptions: ArtifactRef
    semantic_inputs: ArtifactRef
    descriptions_root: str
    curriculum_root: str
    curriculum_records: tuple[ArtifactRef, ...]
    release_id: str
    source_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    producer_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    producer_tree_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    cluster: str
    region_prefix: str
    artifact_root: str
    cache_root: str
    cache_read_roots: tuple[str, ...]
    spec: EmbeddingSpec
    expected_source_count: int = Field(gt=0)
    expected_task_count: int = Field(gt=0)
    published_cache: "PublishedCacheSource | None" = None


class MaterializedEmbeddingSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    representation: Literal["taskcompendium.pipeline.curriculum.models.EmbeddingSpec"] = Field(alias="__repr__")
    vars: EmbeddingSpec


class PublishedCacheSource(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    vector_root: str
    records: tuple[ArtifactRef, ...]
    cache_root: str
    spec: EmbeddingSpec


class EmbeddingCacheInventory(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-embedding-cache-inventory-v1"] = "atlas-embedding-cache-inventory-v1"
    inputs: ArtifactRef
    scanned_tasks: int = Field(ge=0)
    ready_tasks: int = Field(ge=0)
    scanned_descriptions: int = Field(ge=0)
    unique_texts: int = Field(ge=0)
    cache_hits: int = Field(ge=0)
    cache_misses: int = Field(ge=0)
    hits_by_root: dict[str, int]
    parity_bundle: ArtifactRef
    elapsed_seconds: float
    completed_at: str


CACHE_KEY_CODE = (
    "lib/taskcompendium/src/taskcompendium/pipeline/curriculum/embedding.py",
    "lib/taskcompendium/src/taskcompendium/pipeline/curriculum/models.py",
    "lib/taskcompendium/src/taskcompendium/identity.py",
    "lib/zephyr/src/zephyr/shard_keys.py",
)


class ParityDriver(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: Literal["atlas-embedding-parity-driver-v1"] = "atlas-embedding-parity-driver-v1"
    inputs: ArtifactRef
    inventory: ArtifactRef
    producer_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    producer_tree_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    cache_key_code: dict[str, str]
    numerics: CudaNumerics


def prepare_parity_driver(reference: ArtifactRef, repo_root: Path) -> ArtifactRef:
    """Reuse the exact measured panel while separately attesting a new numerical driver."""
    inputs = EmbeddingExecutionInputs.model_validate(read_ref(reference))
    verify_inputs(inputs)
    inventory = verified_inventory(inputs)
    original_tree = subprocess.check_output(
        ["git", "rev-parse", f"{inputs.producer_revision}^{{tree}}"], cwd=repo_root, text=True
    ).strip()
    if original_tree != inputs.producer_tree_sha:
        raise ValueError("Original inventory producer tree differs from its sealed attestation")
    code = {}
    for relative in CACHE_KEY_CODE:
        original = subprocess.check_output(["git", "show", f"{inputs.producer_revision}:{relative}"], cwd=repo_root)
        current = (repo_root / relative).read_bytes()
        if original != current:
            raise ValueError("Parity continuation changed cache-key, rendering or routing code")
        code[relative] = hashlib.sha256(current).hexdigest()
    producer = guard.repo_head(repo_root)
    tree = subprocess.check_output(["git", "rev-parse", f"{producer}^{{tree}}"], cwd=repo_root, text=True).strip()
    driver = ParityDriver(
        inputs=reference,
        inventory=inventory.reference,
        producer_revision=producer,
        producer_tree_sha=tree,
        cache_key_code=code,
        numerics=CUDA_NUMERICS,
    )
    document = driver.model_dump(mode="json")
    return seal_json(
        str(StoragePath(inputs.artifact_root) / "parity-drivers" / f"{canonical_sha256(document)}.json"), document
    )


def verify_parity_driver(reference: ArtifactRef, inputs_ref: ArtifactRef, repo_root: Path) -> ParityDriver:
    driver = ParityDriver.model_validate(read_ref(reference))
    inputs = EmbeddingExecutionInputs.model_validate(read_ref(inputs_ref))
    if (
        driver.inputs != inputs_ref
        or driver.inventory != verified_inventory(inputs).reference
        or driver.numerics != CUDA_NUMERICS
    ):
        raise ValueError("Parity driver changed the frozen inventory or panel")
    if set(driver.cache_key_code) != set(CACHE_KEY_CODE) or any(
        hashlib.sha256((repo_root / path).read_bytes()).hexdigest() != digest
        for path, digest in driver.cache_key_code.items()
    ):
        raise ValueError("Parity driver changed cache-key, rendering or routing code")
    return driver


class EmbeddingSelection(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-embedding-selection-v1"] = "atlas-embedding-selection-v1"
    inputs: ArtifactRef
    inventory: ArtifactRef
    parity_receipt: ArtifactRef | None = None
    parity_driver: ArtifactRef | None = None
    cpu_completion: ArtifactRef | None = None
    gpu_runtime: Literal["H100"] | None = None

    @model_validator(mode="after")
    def paired_accelerator(self) -> Self:
        if (self.parity_receipt is None) != (self.gpu_runtime is None) or (self.parity_driver is None) != (
            self.gpu_runtime is None
        ):
            raise ValueError("Accelerator selection requires both strict parity and its runtime")
        return self


@dataclass(frozen=True)
class VerifiedInventory:
    reference: ArtifactRef
    inventory: EmbeddingCacheInventory


def _regional(inputs: EmbeddingExecutionInputs, uri: str) -> StoragePath:
    path = StoragePath(uri)
    region = StoragePath(inputs.region_prefix)
    if (path.scheme, path.bucket) != (region.scheme, region.bucket):
        raise ValueError(f"Embedding input is outside the registered region: {uri}")
    if path.is_local:
        path.relative_to(region)
    return path


def published_cache_source(release: dict, spec: EmbeddingSpec, region_prefix: str) -> PublishedCacheSource | None:
    """Recover a cache location from the published vector producer's recorded config."""
    vector_root = release.get("lineage", {}).get("task_vectors_root")
    if vector_root is None:
        return None
    root = StoragePath(vector_root)
    region = StoragePath(region_prefix)
    if (root.scheme, root.bucket) != (region.scheme, region.bucket):
        raise ValueError("Published vector producer is outside the registered region")
    references = []
    # Pin both supported sidecars; decoding remains in Marin's maintained record reader.
    for name in (".artifact.json", ".executor_info"):
        path = root / name
        if path.exists():
            references.append(ArtifactRef(uri=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    record = read_record(vector_root)
    if not references or record is None or record.config is None:
        raise ValueError("Published vector producer has no sealed cache configuration")
    measured = MaterializedEmbeddingSpec.model_validate(record.config["spec"]).vars
    location = record.config["cache_root"]
    if not isinstance(location, str):
        raise ValueError("Published vector cache location is not a string")
    cache_root = StoragePath(location)
    if (
        measured != spec
        or cache_root.name != "vectors"
        or (cache_root.scheme, cache_root.bucket) != (region.scheme, region.bucket)
    ):
        raise ValueError("Published vector cache has another model or region")
    return PublishedCacheSource(
        vector_root=vector_root, records=tuple(references), cache_root=str(cache_root), spec=measured
    )


@dataclass(frozen=True)
class EmbeddingSemanticRoots:
    descriptions: str
    curriculum: str


def semantic_roots(plan: dict, corpus: dict, corpus_ref: ArtifactRef, prior_release: dict) -> EmbeddingSemanticRoots:
    descriptions = corpus.get("prepared_descriptions")
    if descriptions is None:
        paths = run_stage(
            corpus_ref.uri,
            str(StoragePath(plan["release_root"]) / "embed"),
            plan["embed_cache_root"],
            "coverage",
            "cpu",
            1,
            "1g",
            False,
        )
        descriptions = paths["descriptions"]
    curriculum = corpus.get("prepared_curriculum_embeddings") or prior_release["lineage"]["curriculum_vectors_root"]
    return EmbeddingSemanticRoots(descriptions, curriculum)


def verify_inputs(inputs: EmbeddingExecutionInputs) -> dict:
    """Validate the frozen plans, model and allowed regional cache locations."""
    plan, prior = read_ref(inputs.plan), read_ref(inputs.prior_plan)
    if (plan["release_id"], plan["source_revision"]) != (inputs.release_id, inputs.source_revision):
        raise ValueError("Embedding execution belongs to another frozen release")
    if prior["release_id"] != plan["prior"]["release_id"]:
        raise ValueError("Embedding cache predecessor is not the frozen prior release")
    if prior["catalog_target_load_id"] != plan["prior"]["load_id"]:
        raise ValueError("Prior cache plan does not bind the published catalog cut")
    if inputs.spec != harrier_embedding_spec():
        raise ValueError("Embedding execution requests another model specification")
    prior_release = read_ref(ArtifactRef.model_validate(plan["pins"]["prior_release"]))
    if EmbeddingSpec.model_validate(prior_release["embedding_spec"]) != inputs.spec:
        raise ValueError("Prior release uses another model specification")
    published = published_cache_source(prior_release, inputs.spec, inputs.region_prefix)
    if inputs.published_cache != published:
        raise ValueError("Published vector cache provenance differs from its frozen binding")
    if inputs.cache_root != shared_cache_root(plan["region_prefix"], inputs.spec):
        raise ValueError("Embedding cache is not the model's shared content namespace")
    legacy = (str(StoragePath(published.cache_root).parent),) if published else ()
    expected_roots = tuple(dict.fromkeys((plan["embed_cache_root"], prior["embed_cache_root"], *legacy)))
    expected_roots = tuple(root for root in expected_roots if root != inputs.cache_root)
    if inputs.cache_read_roots != expected_roots:
        raise ValueError("Embedding cache roots differ from the two frozen plans")
    if inputs.region_prefix != plan["region_prefix"] or inputs.artifact_root != str(
        StoragePath(plan["release_root"]) / "embedding-execution"
    ):
        raise ValueError("Embedding execution output differs from its release region")
    for root in (inputs.cache_root, *inputs.cache_read_roots):
        _regional(inputs, root)
    corpus = read_ref(inputs.corpus)
    curriculum = corpus.get("prepared_curriculum_embeddings") or prior_release["lineage"]["curriculum_vectors_root"]
    if (
        inputs.curriculum_root != curriculum
        or inputs.descriptions.uri != str(StoragePath(inputs.descriptions_root) / ".artifact.json")
        or (
            corpus.get("prepared_descriptions") is not None
            and inputs.descriptions_root != corpus["prepared_descriptions"]
        )
    ):
        raise ValueError("Embedding descriptions differ from the frozen corpus")
    record = read_record(inputs.descriptions_root)
    if (
        record is None
        or record.config is None
        or record.config.get("inputs_root") != corpus["prepared_inputs"]
        or record.config.get("output_root") != inputs.descriptions_root
    ):
        raise ValueError("Description producer does not bind the exact frozen semantic inputs")
    read_ref(inputs.descriptions)
    if inputs.semantic_inputs.uri != str(StoragePath(corpus["prepared_inputs"]) / ".artifact.json"):
        raise ValueError("Semantic input record differs from the frozen corpus")
    read_ref(inputs.semantic_inputs)
    expected_records = tuple(
        str(StoragePath(inputs.curriculum_root) / name)
        for name in (
            ".artifact.json",
            "embedding_spec.json",
            "curriculum.json",
            "nodes.json",
            "anchor_paths.json",
            "manifest.json",
        )
    )
    if tuple(record.uri for record in inputs.curriculum_records) != expected_records:
        raise ValueError("Curriculum record coverage differs from its frozen binding")
    for record in inputs.curriculum_records:
        read_ref(record)
    prepared_curriculum(inputs.curriculum_root, inputs.spec)
    if len(corpus["inventory"]) != inputs.expected_source_count:
        raise ValueError("Embedding inventory has the wrong source count")
    if sum(row["task_count"] for row in corpus["inventory"]) != inputs.expected_task_count:
        raise ValueError("Embedding inventory has the wrong task count")
    return corpus


def prepare_inputs(
    binding: ExecutionBindingInputs, prior_plan: ArtifactRef, *, revision: str, tree_sha: str, cluster: str
) -> EmbeddingExecutionInputs:
    """Bind legacy cache locations to their plans without changing vector identities."""
    plan, prior = read_ref(binding.plan), read_ref(prior_plan)
    corpus = read_ref(binding.corpus)
    prior_release = read_ref(ArtifactRef.model_validate(plan["pins"]["prior_release"]))
    roots = semantic_roots(plan, corpus, binding.corpus, prior_release)
    uri = str(StoragePath(roots.descriptions) / ".artifact.json")
    descriptions = ArtifactRef(uri=uri, sha256=hashlib.sha256(StoragePath(uri).read_bytes()).hexdigest())
    spec = harrier_embedding_spec()
    root = shared_cache_root(binding.region_prefix, spec)
    published = published_cache_source(prior_release, spec, binding.region_prefix)
    legacy = (str(StoragePath(published.cache_root).parent),) if published else ()
    reads = tuple(
        path for path in dict.fromkeys((plan["embed_cache_root"], prior["embed_cache_root"], *legacy)) if path != root
    )
    inputs = EmbeddingExecutionInputs(
        plan=binding.plan,
        prior_plan=prior_plan,
        corpus=binding.corpus,
        descriptions=descriptions,
        semantic_inputs=ArtifactRef(
            uri=str(StoragePath(corpus["prepared_inputs"]) / ".artifact.json"),
            sha256=hashlib.sha256((StoragePath(corpus["prepared_inputs"]) / ".artifact.json").read_bytes()).hexdigest(),
        ),
        descriptions_root=roots.descriptions,
        curriculum_root=roots.curriculum,
        curriculum_records=tuple(
            ArtifactRef(uri=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            for name in (
                ".artifact.json",
                "embedding_spec.json",
                "curriculum.json",
                "nodes.json",
                "anchor_paths.json",
                "manifest.json",
            )
            for path in (StoragePath(roots.curriculum) / name,)
        ),
        release_id=binding.release_id,
        source_revision=plan["source_revision"],
        producer_revision=revision,
        producer_tree_sha=tree_sha,
        cluster=cluster,
        region_prefix=binding.region_prefix,
        artifact_root=binding.output_root,
        cache_root=root,
        cache_read_roots=reads,
        spec=spec,
        expected_source_count=binding.expected_source_count,
        expected_task_count=binding.expected_task_count,
        published_cache=published,
    )
    verify_inputs(inputs)
    return inputs


def _worker(inputs: EmbeddingExecutionInputs, repo_root: Path, producer_revision: str) -> dict:
    if guard.attested_revision() != producer_revision:
        raise ValueError("Embedding worker differs from its sealed executable revision")
    guard.assert_submission_allowed(repo_root)
    regional_worker(inputs.cluster, inputs.artifact_root, inputs.artifact_root)
    return verify_inputs(inputs)


def _populate_texts(inputs: EmbeddingExecutionInputs, database: sqlite3.Connection) -> TextCounts:
    corpus = read_ref(inputs.corpus)
    read_ref(inputs.semantic_inputs)
    read_ref(inputs.descriptions)
    database.execute(
        "CREATE TABLE populations (content_hash TEXT PRIMARY KEY, source_id TEXT, described INTEGER DEFAULT 0)"
    )
    database.execute("CREATE TABLE texts (key TEXT PRIMARY KEY, part INTEGER, text TEXT, source_id TEXT)")
    source_counts = Counter()
    for uri in sorted(SemanticArtifact.raw_load(corpus["prepared_inputs"]).paths):
        with _regional(inputs, uri).open("rb") as stream:
            for batch in pq.ParquetFile(stream).iter_batches(batch_size=1024, columns=["content_hash", "source_id"]):
                rows = batch.to_pylist()
                source_counts.update(row["source_id"] for row in rows)
                database.executemany(
                    "INSERT INTO populations(content_hash,source_id) VALUES (?,?) "
                    "ON CONFLICT(content_hash) DO UPDATE SET source_id=min(source_id,excluded.source_id)",
                    [(row["content_hash"], row["source_id"]) for row in rows],
                )
    expected = {row["id"]: row["task_count"] for row in corpus["inventory"]}
    if dict(source_counts) != expected:
        raise ValueError("Semantic input population differs from the frozen per-source counts")
    scanned, ready = 0, 0
    for uri in sorted(SemanticArtifact.raw_load(inputs.descriptions_root).paths):
        with _regional(inputs, uri).open("rb") as stream:
            for batch in pq.ParquetFile(stream).iter_batches(
                batch_size=1024, columns=["content_hash", "status", "description"]
            ):
                for row in batch.to_pylist():
                    population = database.execute(
                        "SELECT source_id,described FROM populations WHERE content_hash=?", (row["content_hash"],)
                    ).fetchone()
                    if population is None or population[1]:
                        raise ValueError("Descriptions repeat or invent a semantic content identity")
                    database.execute("UPDATE populations SET described=1 WHERE content_hash=?", (row["content_hash"],))
                    scanned += 1
                    if row["status"] != DescriptionStatus.READY:
                        continue
                    ready += 1
                    record = text_record(row["description"], inputs.spec)
                    key = record["embedding_key"]
                    database.execute(
                        "INSERT INTO texts VALUES (?,?,?,?) ON CONFLICT(key) DO UPDATE SET "
                        "source_id=min(source_id,excluded.source_id)",
                        (key, embedding_cache_partition(key), record["text"], population[0]),
                    )
        logger.info("CACHE_INVENTORY_TEXTS scanned=%d ready=%d", scanned, ready)
    if database.execute("SELECT count(*) FROM populations WHERE described=0").fetchone()[0]:
        raise ValueError("Embedding descriptions omit semantic content identities")
    database.execute("CREATE INDEX partition_keys ON texts(part,key)")
    database.commit()
    return TextCounts(sum(source_counts.values()), ready, scanned)


def _cache_inventory(inputs: EmbeddingExecutionInputs, database: sqlite3.Connection) -> CacheInventorySnapshot:
    roots = tuple(str(StoragePath(root) / "vectors") for root in (inputs.cache_root, *inputs.cache_read_roots))
    hits = Counter({root: 0 for root in roots})
    panel = []
    for partition in range(EMBEDDING_CACHE_SHARDS):
        views = tuple(ReadView(embedding_cache_path(root, partition)) for root in roots)
        cursor = database.execute("SELECT key,text,source_id FROM texts WHERE part=? ORDER BY key", (partition,))
        while batch := cursor.fetchmany(CACHE_BATCH_SIZE):
            cached = read_embedding_cache([row[0] for row in batch], views[0], views[1:])
            for key, text, source_id in batch:
                if key not in cached.values:
                    continue
                payload = cached.values[key]
                vector = np.frombuffer(payload, dtype="<f4")
                if vector.shape != (inputs.spec.dimensions,) or not np.isfinite(vector).all() or not np.any(vector):
                    raise ValueError(f"Invalid exact-key cached vector: {key}")
                hits[roots[cached.origins[key]]] += 1
                rank = -int(hashlib.sha256(key.encode()).hexdigest(), 16)
                item = (
                    rank,
                    key,
                    {"embedding_key": key, "text": text, "source_id": source_id, "reference_embedding": vector.tolist()},
                )
                if len(panel) < PARITY_SAMPLE_SIZE:
                    heapq.heappush(panel, item)
                elif item[:2] > panel[0][:2]:
                    heapq.heapreplace(panel, item)
        logger.info(
            "CACHE_INVENTORY_PARTITION completed=%d total=%d hits=%d",
            partition + 1,
            EMBEDDING_CACHE_SHARDS,
            sum(hits.values()),
        )
    if len(panel) != PARITY_SAMPLE_SIZE:
        raise ValueError("Exact CPU caches cannot supply the complete strict parity panel")
    return CacheInventorySnapshot(dict(hits), [item[2] for item in sorted(panel, reverse=True)])


def _seal_parquet(uri: str, rows: list[dict]) -> ArtifactRef:
    sink = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist(rows), sink)
    raw = sink.getvalue().to_pybytes()
    StoragePath(uri).write_bytes(raw, auto_mkdir=True)
    return ArtifactRef(uri=uri, sha256=hashlib.sha256(raw).hexdigest())


def _parity_bundle(inputs: EmbeddingExecutionInputs, tasks: list[dict], root: str) -> ArtifactRef:
    path = _regional(inputs, inputs.curriculum_root)
    if EmbeddingSpec.model_validate_json((path / "embedding_spec.json").read_bytes()) != inputs.spec:
        raise ValueError("Parity anchors use another embedding specification")
    anchors = []
    for uri in json.loads((path / "anchor_paths.json").read_bytes()):
        with _regional(inputs, uri).open("rb") as stream:
            anchors.extend(pq.read_table(stream).to_pylist())
    vectors = {}
    for uri in json.loads((path / "manifest.json").read_bytes())["paths"]:
        with _regional(inputs, uri).open("rb") as stream:
            vectors.update({row["embedding_key"]: row["embedding"] for row in pq.read_table(stream).to_pylist()})
    for anchor in anchors:
        anchor["embedding"] = vectors[text_record(anchor["text"], inputs.spec)["embedding_key"]]
    files = {
        "tasks.parquet": _seal_parquet(str(StoragePath(root) / "tasks.parquet"), tasks).model_dump(mode="json"),
        "anchors.parquet": _seal_parquet(str(StoragePath(root) / "anchors.parquet"), anchors).model_dump(mode="json"),
    }
    # The model owns canonical anchor IDs; vector payloads are not part of that ID.
    ids = [
        CurriculumAnchor.model_validate({k: v for k, v in row.items() if k != "embedding"}).anchor_id for row in anchors
    ]
    return seal_json(
        str(StoragePath(root) / "bundle.json"),
        {
            "sample_size": PARITY_SAMPLE_SIZE,
            "embedding_spec": inputs.spec.model_dump(mode="json"),
            "embedding_spec_sha256": canonical_sha256(inputs.spec.model_dump(mode="json")),
            "min_vector_cosine": MIN_VECTOR_COSINE,
            "min_area_agreement": MIN_AREA_AGREEMENT,
            "keys_sha256": canonical_sha256([row["embedding_key"] for row in tasks]),
            "source_counts": dict(Counter(row["source_id"] for row in tasks)),
            "curriculum_key": canonical_sha256({"anchors": ids, "spec": inputs.spec.model_dump()}),
            "files": files,
        },
    )


def run_inventory(reference: ArtifactRef, *, repo_root: Path) -> ArtifactRef:
    """Measure exact reusable keys without inference or modifying any vector cache."""
    inputs = EmbeddingExecutionInputs.model_validate(read_ref(reference))
    _worker(inputs, repo_root, inputs.producer_revision)
    started = time.monotonic()
    root = str(StoragePath(inputs.artifact_root) / "inventory-attempts" / uuid4().hex)
    with TemporaryDirectory(prefix="atlas-embedding-keys-") as temporary:
        with sqlite3.connect(Path(temporary) / "texts.sqlite") as database:
            counts = _populate_texts(inputs, database)
            unique = database.execute("SELECT count(*) FROM texts").fetchone()[0]
            measured = _cache_inventory(inputs, database)
    bundle = _parity_bundle(inputs, measured.parity_tasks, str(StoragePath(root) / "parity"))
    result = EmbeddingCacheInventory(
        inputs=reference,
        scanned_tasks=counts.scanned,
        ready_tasks=counts.ready,
        scanned_descriptions=counts.descriptions,
        unique_texts=unique,
        cache_hits=sum(measured.hits_by_root.values()),
        cache_misses=unique - sum(measured.hits_by_root.values()),
        hits_by_root=measured.hits_by_root,
        parity_bundle=bundle,
        elapsed_seconds=time.monotonic() - started,
        completed_at=datetime.now(UTC).isoformat(),
    )
    receipt = seal_json(str(StoragePath(root) / "inventory.json"), result.model_dump(mode="json"))
    seal_json(str(StoragePath(inputs.artifact_root) / INVENTORY_REFERENCE), receipt.model_dump(mode="json"))
    return receipt


def verified_inventory(inputs: EmbeddingExecutionInputs) -> VerifiedInventory:
    reference = ArtifactRef.model_validate_json((StoragePath(inputs.artifact_root) / INVENTORY_REFERENCE).read_bytes())
    inventory = EmbeddingCacheInventory.model_validate(read_ref(reference))
    if EmbeddingExecutionInputs.model_validate(read_ref(inventory.inputs)) != inputs:
        raise ValueError("Embedding inventory belongs to another executable or frozen corpus")
    if (
        inventory.scanned_tasks != inputs.expected_task_count
        or inventory.cache_hits + inventory.cache_misses != inventory.unique_texts
    ):
        raise ValueError("Embedding cache inventory is incomplete")
    read_ref(inventory.parity_bundle)
    return VerifiedInventory(reference, inventory)


def run_parity(reference: ArtifactRef, driver_ref: ArtifactRef, *, repo_root: Path) -> ArtifactRef:
    """Use the existing strict CUDA acceptance contract before selecting GPU execution."""
    inputs = EmbeddingExecutionInputs.model_validate(read_ref(reference))
    driver = verify_parity_driver(driver_ref, reference, repo_root)
    _worker(inputs, repo_root, driver.producer_revision)
    if (StoragePath(inputs.artifact_root) / "binding.json").exists():
        raise ValueError("Embedding runtime is already selected; preserve its immutable binding")
    verified = verified_inventory(inputs)
    root = str(StoragePath(inputs.artifact_root) / "parity-attempts" / uuid4().hex)
    uri = str(StoragePath(root) / "receipt.json")
    validate_bundle(verified.inventory.parity_bundle.uri, uri)
    acceptance = accepted_parity(uri, inputs.spec)
    parity_ref = ArtifactRef(uri=uri, sha256=acceptance.sha256)
    if read_ref(parity_ref)["bundle_sha256"] != verified.inventory.parity_bundle.sha256:
        raise ValueError("Parity receipt differs from the frozen inventory bundle")
    selection = EmbeddingSelection(
        inputs=reference,
        inventory=verified.reference,
        parity_receipt=parity_ref,
        parity_driver=driver_ref,
        gpu_runtime="H100",
    )
    result = seal_json(str(StoragePath(root) / "selection.json"), selection.model_dump(mode="json"))
    seal_json(str(StoragePath(inputs.artifact_root) / SELECTION_REFERENCE), result.model_dump(mode="json"))
    return result


def select_cpu(reference: ArtifactRef) -> ArtifactRef:
    inputs = EmbeddingExecutionInputs.model_validate(read_ref(reference))
    verify_inputs(inputs)
    verified = verified_inventory(inputs)
    selection = EmbeddingSelection(inputs=reference, inventory=verified.reference)
    result = seal_json(str(StoragePath(inputs.artifact_root) / "cpu-selection.json"), selection.model_dump(mode="json"))
    seal_json(str(StoragePath(inputs.artifact_root) / SELECTION_REFERENCE), result.model_dump(mode="json"))
    return result


def execution_binding(config: ExecutionBindingInputs, *, dry_run: bool = False) -> dict:
    """Seal the selected cache/runtime as a graph dependency, separately from the plan."""
    plan_ref = config.plan
    corpus_ref = config.corpus
    path = StoragePath(config.output_root)
    pointer = StoragePath(config.selection_root or config.output_root) / SELECTION_REFERENCE
    if not pointer.exists():
        if config.require_cpu_completion:
            raise ValueError("Policy continuation requires the complete CPU selection proof")
        plan = read_ref(plan_ref)
        spec = harrier_embedding_spec()
        root = shared_cache_root(plan["region_prefix"], spec)
        document = {
            "kind": "atlas-embedding-execution-binding-v1",
            "release_id": plan["release_id"],
            "plan": plan_ref.model_dump(mode="json"),
            "corpus": corpus_ref.model_dump(mode="json"),
            "selection": None,
            "cache_root": root,
            "cache_read_roots": [plan["embed_cache_root"]] if plan["embed_cache_root"] != root else [],
            "spec": spec.model_dump(mode="json"),
            "gpu_runtime": plan["gpu_runtime"],
            "parity_receipt": plan["pins"]["parity_receipt"],
        }
        if dry_run:
            return document
        receipt = seal_json(str(path / "binding.json"), document)
        return {**document, "receipt": receipt.model_dump(mode="json")}
    selected_ref = ArtifactRef.model_validate_json(pointer.read_bytes())
    selected = EmbeddingSelection.model_validate(read_ref(selected_ref))
    inputs = EmbeddingExecutionInputs.model_validate(read_ref(selected.inputs))
    verify_inputs(inputs)
    verified = verified_inventory(inputs)
    if (
        inputs.plan != plan_ref
        or inputs.corpus != corpus_ref
        or selected.inventory != verified.reference
        or inputs.artifact_root != (config.selection_root or config.output_root)
    ):
        raise ValueError("Embedding runtime selection belongs to another frozen plan or inventory")
    if config.require_cpu_completion and selected.cpu_completion is None:
        raise ValueError("Policy continuation lacks its full exact-key CPU completion")
    if selected.cpu_completion is not None:
        completion = read_ref(selected.cpu_completion)
        if (
            selected.gpu_runtime is not None
            or completion["kind"] != "atlas-cpu-embedding-completion-v1"
            or completion["inputs"] != selected.inputs.model_dump(mode="json")
            or completion["inventory"] != selected.inventory.model_dump(mode="json")
            or completion["unique_texts"] != verified.inventory.unique_texts
            or completion["partitions"] != EMBEDDING_CACHE_SHARDS
            or completion["embedding_spec_sha256"] != canonical_sha256(inputs.spec.model_dump(mode="json"))
        ):
            raise ValueError("CPU completion differs from the selected exact-key inventory")
    if selected.parity_receipt is not None:
        if selected.parity_driver is None:
            raise ValueError("GPU selection lacks its attested numerical driver")
        driver = verify_parity_driver(selected.parity_driver, selected.inputs, Path(__file__).resolve().parents[4])
        acceptance = accepted_parity(selected.parity_receipt.uri, inputs.spec)
        if read_ref(selected.parity_receipt)["bundle_sha256"] != verified.inventory.parity_bundle.sha256:
            raise ValueError("GPU receipt differs from the frozen inventory bundle")
        if driver.numerics != acceptance.runtime.numerics or driver.numerics != CUDA_NUMERICS:
            raise ValueError("GPU numerical policy differs from its qualified driver")
        if (
            hashlib.sha256(StoragePath(selected.parity_receipt.uri).read_bytes()).hexdigest()
            != selected.parity_receipt.sha256
        ):
            raise ValueError("Embedding parity receipt changed")
    document = {
        "kind": "atlas-embedding-execution-binding-v1",
        "release_id": inputs.release_id,
        "plan": plan_ref.model_dump(mode="json"),
        "corpus": corpus_ref.model_dump(mode="json"),
        "selection": selected_ref.model_dump(mode="json"),
        "cpu_completion": selected.cpu_completion.model_dump(mode="json") if selected.cpu_completion else None,
        "cache_root": inputs.cache_root,
        "cache_read_roots": list(inputs.cache_read_roots),
        "spec": inputs.spec.model_dump(mode="json"),
        "gpu_runtime": selected.gpu_runtime,
        "parity_receipt": selected.parity_receipt.model_dump(mode="json") if selected.parity_receipt else None,
    }
    if dry_run:
        return document
    receipt = seal_json(str(path / "binding.json"), document)
    return {**document, "receipt": receipt.model_dump(mode="json")}
