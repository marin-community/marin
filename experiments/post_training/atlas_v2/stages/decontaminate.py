# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 8: decontaminate (bloom-filter paragraph-overlap decontamination over sealed eval manifests)."""

import hashlib
import json
import os
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

import dupekit
import pyarrow.parquet as pq
from marin.datakit.eval_manifests import validate_best_effort_manifest, validate_required_manifest
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.datakit.decontam.prepare_eval_corpus import DECON_EXCLUDED_EVAL_TASKS
from experiments.datakit.decontam.required_binding import (
    RequiredDatakitEvals,
    required_eval_binding,
)
from experiments.post_training.atlas_v2.db import AtlasDb, commit_stage_exclusion
from experiments.post_training.atlas_v2.models import (
    DEFAULT_STORAGE_ROOT,
    ExecutionMode,
    PrerequisiteMissingError,
    StageName,
    StageReceipt,
    TaskSpec,
    sha256_json,
    slug,
)
from experiments.post_training.atlas_v2.storage import ObjectStore

DECONTAM_LEASE_TTL = 1200
DEFAULT_BLOOM_FPR = 1e-9
DEFAULT_PARAGRAPH_DELIMITER = "\n\n"
BLOOM_ESTIMATED_DOC_COUNT = 500_000
MIN_SHORT_EXACT_TOKENS = 3
CANONICAL_NGRAM_LENGTH = 13
CANONICAL_OVERLAP_THRESHOLD = 0.5
CANONICAL_STRIDE = 0
CANONICAL_MIN_MATCHED_FEATURES = 2
_ARTIFACT_LOAD_WORKERS = 16
_BLOOM_INDEX_CACHE: dict[str, tuple[dupekit.Bloom, dict[str, dupekit.Bloom]]] = {}
_blake2b = hashlib.blake2b


@dataclass(frozen=True, kw_only=True)
class NGramConfig:
    """Word-ngram matching parameters for lexical bloom decontamination."""

    ngram_length: int = CANONICAL_NGRAM_LENGTH
    stride: int = CANONICAL_STRIDE
    overlap_threshold: float = CANONICAL_OVERLAP_THRESHOLD
    min_matched_features: int = CANONICAL_MIN_MATCHED_FEATURES
    paragraph_delimiter: str = DEFAULT_PARAGRAPH_DELIMITER

    def __post_init__(self) -> None:
        if self.min_matched_features < 1:
            raise ValueError("min_matched_features must be at least 1")


def _normalize_for_decon(text: str) -> str:
    return text.strip().lower()


def _bloom_hash(value: str) -> int:
    return int.from_bytes(_blake2b(value.encode(), digest_size=8).digest(), "big")


def _has_alpha(token: str) -> bool:
    return any(map(str.isalpha, token))


def _iter_paragraphs(text: str, delimiter: str) -> Iterator[str]:
    if not delimiter:
        raise ValueError("empty paragraph delimiter")
    for part in text.split(delimiter):
        stripped = part.strip()
        if stripped:
            yield stripped


def _short_exact_feature_from_tokens(tokens: list[str], n: int) -> str | None:
    if MIN_SHORT_EXACT_TOKENS <= len(tokens) < n and any(_has_alpha(token) for token in tokens):
        return " ".join(tokens)
    return None


def _extract_token_ngrams(tokens: list[str], n: int, stride: int) -> Iterator[str]:
    token_has_alpha = bytearray(_has_alpha(token) for token in tokens)
    for i in range(0, len(tokens) - n + 1, stride + 1):
        if any(token_has_alpha[i : i + n]):
            yield " ".join(tokens[i : i + n])


def _paragraph_feature_hashes(paragraph: str, ngram: NGramConfig) -> list[int]:
    """Extract bloom feature hashes for one normalized paragraph."""
    tokens = paragraph.split()
    short_exact = _short_exact_feature_from_tokens(tokens, ngram.ngram_length)
    if short_exact is not None:
        return [_bloom_hash(short_exact)]
    return [_bloom_hash(feature) for feature in _extract_token_ngrams(tokens, ngram.ngram_length, ngram.stride)]


def _extract_bloom_features(text: str, ngram: NGramConfig) -> list[int]:
    """Extract bloom feature hashes over paragraphs."""
    hashes: list[int] = []
    for paragraph in _iter_paragraphs(_normalize_for_decon(text), ngram.paragraph_delimiter):
        hashes.extend(_paragraph_feature_hashes(paragraph, ngram))
    return hashes


def _read_artifact_feature_hashes(
    bench_name: str,
    artifact_path: str,
    text_field: str,
    ngram: NGramConfig,
) -> tuple[str, list[int]]:
    with StoragePath(artifact_path).open("rb") as stream:
        texts = pq.ParquetFile(stream).read(columns=[text_field]).column(text_field).to_pylist()
    hashes: list[int] = []
    for text in texts:
        if isinstance(text, str) and text.strip():
            hashes.extend(_extract_bloom_features(text, ngram))
    return bench_name, hashes


def _add_benchmark_bloom(
    blooms: dict[str, dupekit.Bloom],
    combined: dupekit.Bloom,
    bench_name: str,
    feature_hashes: list[int],
) -> None:
    if not feature_hashes:
        return
    bf = dupekit.Bloom(max(len(feature_hashes), 16), DEFAULT_BLOOM_FPR)
    for h in feature_hashes:
        bf.add(h)
        combined.add(h)
    blooms[bench_name] = bf


@dataclass(frozen=True)
class BenchmarkCorpusPin:
    """Pinned eval benchmark corpus backed by marin.datakit.decon bloom filters."""

    name: str
    benchmarks: dict[str, tuple[str, ...]] = field(default_factory=dict)
    ngram_size: int = CANONICAL_NGRAM_LENGTH
    overlap_threshold: float = CANONICAL_OVERLAP_THRESHOLD
    stride: int = CANONICAL_STRIDE
    min_matched_features: int = CANONICAL_MIN_MATCHED_FEATURES
    artifact_paths: dict[str, str] = field(default_factory=dict)
    manifest_refs: tuple[str, ...] = ()
    manifest_sha256: str | None = None
    text_field: str = "text"

    @property
    def benchmark_names(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.benchmarks) | set(self.artifact_paths)))

    @property
    def benchmark_count(self) -> int:
        return len(self.benchmark_names)

    @property
    def is_empty(self) -> bool:
        return self.benchmark_count == 0

    def validate_non_empty(self) -> None:
        if self.is_empty:
            raise ValueError(
                f"BenchmarkCorpusPin {self.name!r} is empty; Stage 8 decontamination requires at least one benchmark"
            )
        if not self.artifact_paths and not any(texts for texts in self.benchmarks.values()):
            raise ValueError(
                f"BenchmarkCorpusPin {self.name!r} has no benchmark texts; "
                "Stage 8 decontamination requires matchable eval texts"
            )

    @property
    def sha256(self) -> str:
        if self.manifest_sha256 is not None:
            return self.manifest_sha256
        return sha256_json(
            {
                "name": self.name,
                "ngram_size": self.ngram_size,
                "overlap_threshold": self.overlap_threshold,
                "stride": self.stride,
                "min_matched_features": self.min_matched_features,
                "benchmarks": {k: list(v) for k, v in sorted(self.benchmarks.items())},
                "artifact_paths": dict(sorted(self.artifact_paths.items())),
                "manifest_refs": list(self.manifest_refs),
            }
        )

    def ngram_config(self) -> NGramConfig:
        return NGramConfig(
            ngram_length=self.ngram_size,
            overlap_threshold=self.overlap_threshold,
            stride=self.stride,
            min_matched_features=self.min_matched_features,
        )

    def build_bloom_index(self) -> tuple[dupekit.Bloom, dict[str, dupekit.Bloom]]:
        """Build a combined pre-filter bloom and one per-benchmark dupekit.Bloom."""
        self.validate_non_empty()
        cache_key = self.sha256
        if self.artifact_paths and cache_key in _BLOOM_INDEX_CACHE:
            return _BLOOM_INDEX_CACHE[cache_key]
        ngram = self.ngram_config()
        blooms: dict[str, dupekit.Bloom] = {}

        if self.artifact_paths:
            combined = dupekit.Bloom(BLOOM_ESTIMATED_DOC_COUNT, DEFAULT_BLOOM_FPR)
            for bench_name, texts in sorted(self.benchmarks.items()):
                feature_hashes = [h for sample_text in texts for h in _extract_bloom_features(sample_text, ngram)]
                _add_benchmark_bloom(blooms, combined, bench_name, feature_hashes)

            items = sorted(self.artifact_paths.items())
            max_workers = min(_ARTIFACT_LOAD_WORKERS, max(len(items), 1))
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                for bench_name, feature_hashes in pool.map(
                    lambda item: _read_artifact_feature_hashes(item[0], item[1], self.text_field, ngram),
                    items,
                ):
                    _add_benchmark_bloom(blooms, combined, bench_name, feature_hashes)
        else:
            hashes_by_bench: dict[str, list[int]] = {}
            total_hashes = 0
            for bench_name, texts in sorted(self.benchmarks.items()):
                feature_hashes = [h for sample_text in texts for h in _extract_bloom_features(sample_text, ngram)]
                if not feature_hashes:
                    continue
                hashes_by_bench[bench_name] = feature_hashes
                total_hashes += len(feature_hashes)
            combined = dupekit.Bloom(max(total_hashes, 16), DEFAULT_BLOOM_FPR)
            for bench_name, feature_hashes in hashes_by_bench.items():
                _add_benchmark_bloom(blooms, combined, bench_name, feature_hashes)

        if not blooms:
            raise ValueError(
                f"BenchmarkCorpusPin {self.name!r} produced zero matchable bloom features across "
                f"{self.benchmark_count} configured benchmark(s)"
            )
        if self.artifact_paths:
            _BLOOM_INDEX_CACHE[cache_key] = (combined, blooms)
        return combined, blooms


SYNTHETIC_LOCAL_SMOKE_CORPUS = BenchmarkCorpusPin(
    name="synthetic-local-smoke-v1",
    benchmarks={
        "synthetic_eval_sentinel": (
            "Synthetic heldout evaluation benchmark sentinel prompt used exclusively for local dry-run smoke tests.",
        )
    },
    ngram_size=CANONICAL_NGRAM_LENGTH,
    overlap_threshold=CANONICAL_OVERLAP_THRESHOLD,
    stride=CANONICAL_STRIDE,
    min_matched_features=CANONICAL_MIN_MATCHED_FEATURES,
)


def _read_eval_manifest(manifest_path: str) -> Mapping[str, Any]:
    storage = StoragePath(manifest_path)
    if not storage.exists():
        raise ValueError(f"eval manifest does not exist: {manifest_path}")
    with storage.open("r") as stream:
        manifest = json.load(stream)
    if not isinstance(manifest, Mapping):
        raise ValueError(f"eval manifest must be a JSON object: {manifest_path}")
    return manifest


def _load_required_manifest_entries(
    *,
    manifest_path: str,
    expected_corpus_version: str,
    expected_names: tuple[str, ...],
    text_field: str,
    expected_source_catalog_sha256: str | None = None,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    manifest = _read_eval_manifest(manifest_path)
    validate_required_manifest(
        manifest_path,
        expected_corpus_version,
        expected_names,
        text_field=text_field,
        expected_source_catalog_sha256=expected_source_catalog_sha256,
        manifest=manifest,
    )
    manifest_parent = os.path.dirname(manifest_path)
    benchmarks = manifest["benchmarks"]
    mapping: dict[str, str] = {}
    digest_entries: list[dict[str, Any]] = []
    for entry in benchmarks:
        bench_name = str(entry["name"])
        artifact_rel = str(entry["artifact"])
        mapping[bench_name] = prefix_join(manifest_parent, artifact_rel)
        digest_entries.append(
            {
                "name": bench_name,
                "artifact": artifact_rel,
                "expected_records": int(entry["expected_records"]),
                "sha256": entry.get("sha256"),
                "corpus_version": expected_corpus_version,
            }
        )
    return mapping, digest_entries


def load_canonical_eval_corpus(
    binding: RequiredDatakitEvals | None = None,
    *,
    include_lmh: bool = True,
    text_field: str = "text",
) -> BenchmarkCorpusPin:
    """Load and validate the canonical Datakit eval decontamination corpus from sealed manifests."""
    effective_binding = binding if binding is not None else required_eval_binding()

    artifact_paths: dict[str, str] = {}
    manifest_refs: list[str] = []
    digest_entries: list[dict[str, Any]] = []

    atlas_paths, atlas_digest = _load_required_manifest_entries(
        manifest_path=effective_binding.atlas.path,
        expected_corpus_version=effective_binding.atlas.version,
        expected_names=effective_binding.atlas.names,
        text_field=text_field,
        expected_source_catalog_sha256=effective_binding.atlas.source_catalog_sha256,
    )
    artifact_paths.update(atlas_paths)
    manifest_refs.append(effective_binding.atlas.path)
    digest_entries.extend(atlas_digest)

    for suite in (effective_binding.aa, effective_binding.uncheatable):
        suite_paths, suite_digest = _load_required_manifest_entries(
            manifest_path=suite.manifest_path,
            expected_corpus_version=effective_binding.version,
            expected_names=suite.names,
            text_field=text_field,
        )
        artifact_paths.update(suite_paths)
        manifest_refs.append(suite.manifest_path)
        digest_entries.extend(suite_digest)

    if include_lmh:
        lmh_manifest = _read_eval_manifest(effective_binding.lmh.manifest_path)
        validate_best_effort_manifest(
            effective_binding.lmh.manifest_path,
            effective_binding.lmh.corpus_version,
            effective_binding.lmh.required_tasks,
            manifest=lmh_manifest,
        )
        lmh_parent = os.path.dirname(effective_binding.lmh.manifest_path)
        manifest_refs.append(effective_binding.lmh.manifest_path)
        for entry in lmh_manifest["artifacts"]:
            task_name = str(entry["task"])
            artifact_rel = str(entry["artifact"])
            top_dir = artifact_rel.split("/", 1)[0]
            if task_name in DECON_EXCLUDED_EVAL_TASKS or top_dir in DECON_EXCLUDED_EVAL_TASKS:
                continue
            bench_name = f"lmh:{task_name}"
            artifact_paths[bench_name] = prefix_join(lmh_parent, artifact_rel)
            digest_entries.append(
                {
                    "name": bench_name,
                    "artifact": artifact_rel,
                    "expected_records": int(entry["records"]),
                    "sha256": entry.get("sha256"),
                    "corpus_version": effective_binding.lmh.corpus_version,
                }
            )

    corpus_name = f"datakit-required-evals:{effective_binding.version}+{effective_binding.atlas.version}"
    manifest_sha256 = sha256_json(
        {
            "name": corpus_name,
            "ngram_size": CANONICAL_NGRAM_LENGTH,
            "overlap_threshold": CANONICAL_OVERLAP_THRESHOLD,
            "stride": CANONICAL_STRIDE,
            "min_matched_features": CANONICAL_MIN_MATCHED_FEATURES,
            "entries": sorted(digest_entries, key=lambda item: item["name"]),
        }
    )
    corpus = BenchmarkCorpusPin(
        name=corpus_name,
        ngram_size=CANONICAL_NGRAM_LENGTH,
        overlap_threshold=CANONICAL_OVERLAP_THRESHOLD,
        stride=CANONICAL_STRIDE,
        min_matched_features=CANONICAL_MIN_MATCHED_FEATURES,
        artifact_paths=artifact_paths,
        manifest_refs=tuple(manifest_refs),
        manifest_sha256=manifest_sha256,
        text_field=text_field,
    )
    corpus.validate_non_empty()
    return corpus


@dataclass(frozen=True)
class DecontaminationHits:
    contaminated_task_ids: set[str] = field(default_factory=set)
    per_benchmark_counts: dict[str, int] = field(default_factory=dict)
    matches_sample: list[dict[str, str]] = field(default_factory=list)


def _is_paragraph_hit(
    *,
    matched_count: int,
    feature_count: int,
    overlap_threshold: float,
    min_matched_features: int,
) -> tuple[bool, float]:
    if feature_count == 0 or matched_count == 0:
        return False, 0.0
    score = matched_count / feature_count
    if overlap_threshold <= 0.0:
        return score > 0.0, score
    meets_evidence = matched_count >= min_matched_features or (feature_count == 1 and matched_count == 1)
    return score >= overlap_threshold and meets_evidence, score


def scan_lexical_contamination(tasks: list[TaskSpec], corpus: BenchmarkCorpusPin) -> DecontaminationHits:
    """Scan retained tasks against pinned benchmark bloom filters via marin.datakit.decon."""
    combined_bloom, blooms = corpus.build_bloom_index()
    ngram = corpus.ngram_config()
    contaminated_ids: set[str] = set()
    per_benchmark: dict[str, int] = {}
    matches_sample: list[dict[str, str]] = []

    for task in tasks:
        paragraphs = list(_iter_paragraphs(_normalize_for_decon(task.prompt), DEFAULT_PARAGRAPH_DELIMITER))
        paragraph_hashes = [
            hashes for paragraph in paragraphs if (hashes := _paragraph_feature_hashes(paragraph, ngram))
        ]
        candidate_paragraphs = [hashes for hashes in paragraph_hashes if any(h in combined_bloom for h in hashes)]
        if not candidate_paragraphs:
            continue

        matched_benchmarks: set[str] = set()
        max_overlap = 0.0
        for bench_name, bf in blooms.items():
            for hashes in candidate_paragraphs:
                matched_count = sum(1 for h in hashes if h in bf)
                is_hit, score = _is_paragraph_hit(
                    matched_count=matched_count,
                    feature_count=len(hashes),
                    overlap_threshold=corpus.overlap_threshold,
                    min_matched_features=ngram.min_matched_features,
                )
                if is_hit:
                    matched_benchmarks.add(bench_name)
                    max_overlap = max(max_overlap, score)
                    break
        if matched_benchmarks:
            contaminated_ids.add(task.task_id)
            for b in matched_benchmarks:
                per_benchmark[b] = per_benchmark.get(b, 0) + 1
            if len(matches_sample) < 25:
                matches_sample.append(
                    {
                        "task_id": task.task_id,
                        "benchmarks": ",".join(sorted(matched_benchmarks)),
                        "overlap": f"{max_overlap:.4f}",
                    }
                )

    return DecontaminationHits(
        contaminated_task_ids=contaminated_ids,
        per_benchmark_counts=dict(sorted(per_benchmark.items())),
        matches_sample=matches_sample,
    )


def run_decontaminate(
    *,
    db: AtlasDb,
    store: ObjectStore,
    source_id: str,
    benchmark_corpus: BenchmarkCorpusPin,
    run_id: UUID,
    iris_job_id: str | None,
    stage_commit_sha: str,
    decontam_mode: ExecutionMode = ExecutionMode.PERMISSIVE,
    storage_root: str = DEFAULT_STORAGE_ROOT,
) -> StageReceipt:
    """Execute Stage 8 (decontaminate) atomically for a single source."""
    benchmark_corpus.validate_non_empty()

    with db.stage_lease(
        source_id=source_id,
        stage=StageName.DECONTAMINATE,
        run_id=run_id,
        iris_job_id=iris_job_id,
        ttl=DECONTAM_LEASE_TTL,
    ) as lock:
        if existing := db.get_valid_receipt(source_id, StageName.DECONTAMINATE):
            return existing

        qc = db.get_valid_receipt(source_id, StageName.QC_REVIEW)
        rt = db.get_valid_receipt(source_id, StageName.RUNTIME_CHECK)
        dedup = db.get_valid_receipt(source_id, StageName.DEDUP)
        env = db.get_valid_receipt(source_id, StageName.BUILD_ENV)
        if qc is None or rt is None or dedup is None or env is None or qc.output_ref.get("disposition") != "pass":
            raise PrerequisiteMissingError("valid qc_review, runtime_check, dedup, and build_env receipts required")

        raw_rows = store.read_parquet_verified(
            dedup.output_ref["tasks_uri"],
            expected_sha256=dedup.output_ref["tasks_sha256"],
        )
        prior_dropped = (
            set(env.output_ref.get("dropped_task_ids") or ())
            | set(rt.output_ref.get("dropped_task_ids") or ())
            | set(qc.output_ref.get("dropped_task_ids") or ())
        )
        retained = [TaskSpec.from_row(r) for r in raw_rows if str(r["task_id"]) not in prior_dropped]

        hits = scan_lexical_contamination(retained, benchmark_corpus)
        clean_tasks = [t for t in retained if t.task_id not in hits.contaminated_task_ids]
        corpus_sha256 = benchmark_corpus.sha256
        benchmark_names = list(benchmark_corpus.benchmark_names)
        manifest_refs = list(benchmark_corpus.manifest_refs)
        input_pin = {
            "qc_receipt_id": str(qc.receipt_id),
            "benchmark_corpus_name": benchmark_corpus.name,
            "benchmark_corpus_sha256": corpus_sha256,
            "benchmark_count": len(benchmark_names),
            "decontam_mode": decontam_mode.value,
        }

        if (decontam_mode == ExecutionMode.STRICT and hits.contaminated_task_ids) or not clean_tasks:
            return commit_stage_exclusion(
                db=db,
                lock=lock,
                source_id=source_id,
                stage=StageName.DECONTAMINATE,
                stage_commit_sha=stage_commit_sha,
                input_pin=input_pin,
                output_ref={
                    "decontam_mode": decontam_mode.value,
                    "contamination_status": "CONTAMINATED",
                    "corpus_name": benchmark_corpus.name,
                    "corpus_sha256": corpus_sha256,
                    "benchmark_count": len(benchmark_names),
                    "benchmark_names": benchmark_names,
                    "manifest_refs": manifest_refs,
                    "input_tasks": len(retained),
                    "contaminated_tasks": len(hits.contaminated_task_ids),
                    "retained_tasks": 0,
                    "per_benchmark_counts": hits.per_benchmark_counts,
                    "matches_sample": hits.matches_sample,
                    "remediated_uri": None,
                    "remediated_sha256": None,
                },
                exclusion_reason="contamination-risk",
            )

        remediated_uri: str | None = None
        remediated_sha256: str | None = None
        if hits.contaminated_task_ids or prior_dropped:
            out_prefix = str(
                StoragePath.parse(storage_root) / "remediated" / slug(source_id) / corpus_sha256[:12] / str(run_id)
            )
            remediated_uri, remediated_sha256 = store.write_parquet_immutable(
                prefix_join(out_prefix, "tasks.parquet"),
                [t.to_row() for t in clean_tasks],
            )

        with db.transaction() as tx:
            receipt = tx.insert_stage_receipt(
                source_id=source_id,
                stage=StageName.DECONTAMINATE,
                stage_commit_sha=stage_commit_sha,
                input_pin=input_pin,
                output_ref={
                    "disposition": "pass",
                    "decontam_mode": decontam_mode.value,
                    "contamination_status": "REMEDIATED" if hits.contaminated_task_ids else "NO ISSUES",
                    "corpus_name": benchmark_corpus.name,
                    "corpus_sha256": corpus_sha256,
                    "benchmark_count": len(benchmark_names),
                    "benchmark_names": benchmark_names,
                    "manifest_refs": manifest_refs,
                    "input_tasks": len(retained),
                    "contaminated_tasks": len(hits.contaminated_task_ids),
                    "retained_tasks": len(clean_tasks),
                    "per_benchmark_counts": hits.per_benchmark_counts,
                    "matches_sample": hits.matches_sample,
                    "remediated_uri": remediated_uri,
                    "remediated_sha256": remediated_sha256,
                },
            )
            tx.release_source_lock(lock)
        return receipt
