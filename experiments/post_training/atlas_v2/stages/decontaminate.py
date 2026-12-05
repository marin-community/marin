# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 8: decontaminate (per-source lexical n-gram scan against pinned eval benchmarks)."""

import re
from dataclasses import dataclass, field
from uuid import UUID

from experiments.post_training.atlas_v2.db import AtlasDb
from experiments.post_training.atlas_v2.models import (
    ExecutionMode,
    PrerequisiteMissingError,
    SourceStatus,
    StageName,
    StageReceipt,
    TaskSpec,
    sha256_json,
    slug,
)
from experiments.post_training.atlas_v2.storage import ObjectStore

REMEDIATED_BUCKET_PREFIX = "s3://marin-us-east-02a/marin/rl-data/atlas/remediated"
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _extract_ngrams(text: str, n: int) -> set[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if len(tokens) < n:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


@dataclass(frozen=True)
class BenchmarkCorpusPin:
    """Pinned eval benchmark texts for lexical n-gram decontamination."""

    name: str
    benchmarks: dict[str, tuple[str, ...]]
    ngram_size: int = 8

    @property
    def sha256(self) -> str:
        return sha256_json(
            {
                "name": self.name,
                "ngram_size": self.ngram_size,
                "benchmarks": {k: list(v) for k, v in sorted(self.benchmarks.items())},
            }
        )

    def build_index(self) -> dict[str, set[str]]:
        """Map each benchmark n-gram -> set of benchmark names containing it."""
        index: dict[str, set[str]] = {}
        for bench_name, texts in self.benchmarks.items():
            for sample_text in texts:
                for gram in _extract_ngrams(sample_text, self.ngram_size):
                    index.setdefault(gram, set()).add(bench_name)
        return index


@dataclass(frozen=True)
class DecontaminationHits:
    contaminated_task_ids: set[str] = field(default_factory=set)
    per_benchmark_counts: dict[str, int] = field(default_factory=dict)
    matches_sample: list[dict[str, str]] = field(default_factory=list)


def scan_lexical_contamination(
    tasks: list[TaskSpec],
    corpus: BenchmarkCorpusPin,
) -> DecontaminationHits:
    """Scan retained tasks against the pinned benchmark corpus n-gram index."""
    index = corpus.build_index()
    if not index:
        return DecontaminationHits()

    contaminated_ids: set[str] = set()
    per_benchmark: dict[str, int] = {}
    matches_sample: list[dict[str, str]] = []

    for task in tasks:
        grams = _extract_ngrams(task.prompt, corpus.ngram_size)
        matched_benchmarks: set[str] = set()
        first_gram: str | None = None
        for gram in grams:
            benches = index.get(gram)
            if benches:
                matched_benchmarks.update(benches)
                if first_gram is None:
                    first_gram = gram
        if matched_benchmarks:
            contaminated_ids.add(task.task_id)
            for b in matched_benchmarks:
                per_benchmark[b] = per_benchmark.get(b, 0) + 1
            if len(matches_sample) < 25 and first_gram is not None:
                matches_sample.append(
                    {
                        "task_id": task.task_id,
                        "benchmarks": ",".join(sorted(matched_benchmarks)),
                        "matched_ngram": first_gram,
                    }
                )

    return DecontaminationHits(
        contaminated_task_ids=contaminated_ids,
        per_benchmark_counts=dict(sorted(per_benchmark.items())),
        matches_sample=matches_sample,
    )


def _commit_decontam_exclusion(
    *,
    db: AtlasDb,
    lock: object,
    source_id: str,
    qc_receipt_id: UUID,
    corpus: BenchmarkCorpusPin,
    stage_commit_sha: str,
    decontam_mode: ExecutionMode,
    input_tasks: int,
    hits: DecontaminationHits,
) -> StageReceipt:
    with db.transaction() as tx:
        receipt = tx.insert_stage_receipt(
            source_id=source_id,
            stage=StageName.DECONTAMINATE,
            stage_commit_sha=stage_commit_sha,
            input_pin={
                "qc_receipt_id": str(qc_receipt_id),
                "benchmark_corpus_sha256": corpus.sha256,
                "decontam_mode": decontam_mode.value,
            },
            output_ref={
                "disposition": "failed",
                "decontam_mode": decontam_mode.value,
                "exclusion_reason": "contamination-risk",
                "contamination_status": "CONTAMINATED",
                "input_tasks": input_tasks,
                "contaminated_tasks": len(hits.contaminated_task_ids),
                "retained_tasks": 0,
                "per_benchmark_counts": hits.per_benchmark_counts,
                "matches_sample": hits.matches_sample,
                "remediated_uri": None,
                "remediated_sha256": None,
            },
        )
        tx.set_source_status(source_id, SourceStatus.EXCLUDED, exclusion_reason="contamination-risk")
        tx.release_source_lock(lock)  # type: ignore[arg-type]
    return receipt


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
) -> StageReceipt:
    """Execute Stage 8 (decontaminate) atomically for a single source."""
    lock = db.acquire_source_lock(
        source_id=source_id,
        stage=StageName.DECONTAMINATE,
        run_id=run_id,
        iris_job_id=iris_job_id,
        ttl=1200,
    )
    try:
        with db.source_lock_heartbeat(lock, interval=60.0, ttl=1200):
            if existing := db.get_valid_receipt(source_id, StageName.DECONTAMINATE):
                db.release_source_lock(lock)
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

            if (decontam_mode == ExecutionMode.STRICT and hits.contaminated_task_ids) or not clean_tasks:
                return _commit_decontam_exclusion(
                    db=db,
                    lock=lock,
                    source_id=source_id,
                    qc_receipt_id=qc.receipt_id,
                    corpus=benchmark_corpus,
                    stage_commit_sha=stage_commit_sha,
                    decontam_mode=decontam_mode,
                    input_tasks=len(retained),
                    hits=hits,
                )

            remediated_uri: str | None = None
            remediated_sha256: str | None = None
            # Write a remediated tasks.parquet if decontamination (or prior stages) dropped rows.
            if hits.contaminated_task_ids or prior_dropped:
                out_prefix = f"{REMEDIATED_BUCKET_PREFIX}/{slug(source_id)}/" f"{benchmark_corpus.sha256[:12]}/{run_id}"
                remediated_uri, remediated_sha256 = store.write_parquet_immutable(
                    f"{out_prefix}/tasks.parquet",
                    [t.to_row() for t in clean_tasks],
                )

            with db.transaction() as tx:
                receipt = tx.insert_stage_receipt(
                    source_id=source_id,
                    stage=StageName.DECONTAMINATE,
                    stage_commit_sha=stage_commit_sha,
                    input_pin={
                        "qc_receipt_id": str(qc.receipt_id),
                        "benchmark_corpus_sha256": benchmark_corpus.sha256,
                        "decontam_mode": decontam_mode.value,
                    },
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
    except Exception:
        db.release_source_lock(lock)
        raise
