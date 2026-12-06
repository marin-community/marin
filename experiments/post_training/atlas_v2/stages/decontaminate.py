# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 8: decontaminate (bloom-filter paragraph-overlap decontamination via marin.datakit.decon)."""

from dataclasses import dataclass, field
from uuid import UUID

from marin.datakit import decon as datakit_decon
from marin.datakit.decon import (
    DEFAULT_PARAGRAPH_DELIMITER,
    NGramConfig,
)
from rigging.filesystem.storage_path import StoragePath, prefix_join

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


def _normalize_for_decon(text: str) -> str:
    return text.strip().lower()


def _iter_bloom_features(text: str, ngram: NGramConfig) -> list[int]:
    """Extract canonical marin.datakit.decon bloom feature hashes over paragraphs."""
    hashes: list[int] = []
    for paragraph in datakit_decon._iter_paragraphs(_normalize_for_decon(text), DEFAULT_PARAGRAPH_DELIMITER):
        tokens = paragraph.split()
        short_exact = datakit_decon._short_exact_feature_from_tokens(tokens, ngram.ngram_length)
        if short_exact is not None:
            hashes.append(datakit_decon._bloom_hash(short_exact))
            continue
        for feature in datakit_decon._extract_token_ngrams(tokens, ngram.ngram_length, ngram.stride):
            hashes.append(datakit_decon._bloom_hash(feature))
    return hashes


@dataclass(frozen=True)
class BenchmarkCorpusPin:
    """Pinned eval benchmark corpus backed by marin.datakit.decon bloom filters."""

    name: str
    benchmarks: dict[str, tuple[str, ...]]
    ngram_size: int = 8
    overlap_threshold: float = 0.0

    @property
    def sha256(self) -> str:
        return sha256_json(
            {
                "name": self.name,
                "ngram_size": self.ngram_size,
                "overlap_threshold": self.overlap_threshold,
                "benchmarks": {k: list(v) for k, v in sorted(self.benchmarks.items())},
            }
        )

    def ngram_config(self) -> NGramConfig:
        return NGramConfig(
            ngram_length=self.ngram_size,
            overlap_threshold=self.overlap_threshold,
            stride=1,
            min_matched_features=1,
        )

    def build_blooms(self) -> dict[str, datakit_decon.dupekit.Bloom]:
        """Build one marin.datakit.decon dupekit.Bloom per pinned benchmark."""
        ngram = self.ngram_config()
        blooms: dict[str, datakit_decon.dupekit.Bloom] = {}
        for bench_name, texts in self.benchmarks.items():
            feature_hashes: list[int] = []
            for sample_text in texts:
                feature_hashes.extend(_iter_bloom_features(sample_text, ngram))
            if not feature_hashes:
                continue
            bf = datakit_decon.dupekit.Bloom(max(len(feature_hashes), 16), DEFAULT_BLOOM_FPR)
            for h in feature_hashes:
                bf.add(h)
            blooms[bench_name] = bf
        return blooms


@dataclass(frozen=True)
class DecontaminationHits:
    contaminated_task_ids: set[str] = field(default_factory=set)
    per_benchmark_counts: dict[str, int] = field(default_factory=dict)
    matches_sample: list[dict[str, str]] = field(default_factory=list)


def scan_lexical_contamination(tasks: list[TaskSpec], corpus: BenchmarkCorpusPin) -> DecontaminationHits:
    """Scan retained tasks against pinned benchmark bloom filters via marin.datakit.decon."""
    blooms = corpus.build_blooms()
    if not blooms:
        return DecontaminationHits()

    ngram = corpus.ngram_config()
    contaminated_ids: set[str] = set()
    per_benchmark: dict[str, int] = {}
    matches_sample: list[dict[str, str]] = []

    for task in tasks:
        paragraphs = list(datakit_decon._iter_paragraphs(_normalize_for_decon(task.prompt), DEFAULT_PARAGRAPH_DELIMITER))
        matched_benchmarks: set[str] = set()
        max_overlap = 0.0
        for bench_name, bf in blooms.items():
            for paragraph in paragraphs:
                ov = datakit_decon._paragraph_overlap_matches_and_presence(paragraph, bf, ngram)
                is_hit = ov.score > 0.0 if corpus.overlap_threshold <= 0.0 else ov.score >= corpus.overlap_threshold
                if is_hit:
                    matched_benchmarks.add(bench_name)
                    max_overlap = max(max_overlap, ov.score)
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
        input_pin = {
            "qc_receipt_id": str(qc.receipt_id),
            "benchmark_corpus_sha256": benchmark_corpus.sha256,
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
                StoragePath.parse(storage_root)
                / "remediated"
                / slug(source_id)
                / benchmark_corpus.sha256[:12]
                / str(run_id)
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
                    "input_tasks": len(retained),
                    "contaminated_tasks": len(hits.contaminated_task_ids),
                    "retained_tasks": len(clean_tasks),
                    "per_benchmark_counts": hits.per_benchmark_counts,
                    "remediated_uri": remediated_uri,
                    "remediated_sha256": remediated_sha256,
                },
            )
            tx.release_source_lock(lock)
        return receipt
