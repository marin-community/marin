# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavioral tests for Stage 8 canonical eval decontamination and fail-closed guards."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from marin.datakit.eval_manifests import BestEffortEvalSuite, RequiredEvalManifest, RequiredEvalSuite

from experiments.datakit.decontam.required_binding import RequiredDatakitEvals
from experiments.post_training.atlas_v2.db import LocalAtlasDb
from experiments.post_training.atlas_v2.models import (
    ExecutionMode,
    GraderType,
    SourceStatus,
    StageModes,
    StageName,
    TaskSpec,
)
from experiments.post_training.atlas_v2.runner import run_batch_pipeline
from experiments.post_training.atlas_v2.stages.decontaminate import (
    BenchmarkCorpusPin,
    load_canonical_eval_corpus,
    run_decontaminate,
    scan_lexical_contamination,
)
from experiments.post_training.atlas_v2.storage import LocalObjectStore
from tests.post_training.atlas_v2.support import (
    make_per_source_deps,
    make_source,
    write_jsonl_fixture,
)


def _write_eval_parquet(path: Path, records: list[dict[str, str]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "id": [r["id"] for r in records],
            "text": [r["text"] for r in records],
        }
    )
    pq.write_table(table, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_local_required_binding(root: Path) -> RequiredDatakitEvals:
    """Materialize sealed atlas, aa, uncheatable, and lmh manifests + parquets under *root*."""
    corpus_version = "test-evals-v1"
    atlas_version = "atlas-benchmark-references-test-v1"
    atlas_catalog_sha = "a" * 64

    # Atlas reference suite
    atlas_dir = root / atlas_version
    micro_text = (
        "Prove that for every positive integer n greater than two the Diophantine equation "
        "has no nontrivial integer solutions in the ring of rational integers."
    )
    swe_text = (
        "When Django QuerySet union is combined with annotate and order_by on a sliced queryset "
        "the generated SQL drops the outer ordering clause on PostgreSQL backends."
    )
    micro_sha = _write_eval_parquet(
        atlas_dir / "micro210-math500" / "eval.parquet",
        [{"id": "micro210-math500:0", "text": micro_text}],
    )
    swe_sha = _write_eval_parquet(
        atlas_dir / "swe-bench-verified" / "eval.parquet",
        [{"id": "swe-bench-verified:django__django-12345", "text": swe_text}],
    )
    atlas_manifest_path = atlas_dir / "_manifest.json"
    atlas_manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "corpus_version": atlas_version,
                "source_catalog_sha256": atlas_catalog_sha,
                "required": True,
                "status": "complete",
                "benchmarks": [
                    {
                        "name": "micro210-math500",
                        "artifact": "micro210-math500/eval.parquet",
                        "expected_records": 1,
                        "sha256": micro_sha,
                    },
                    {
                        "name": "swe-bench-verified",
                        "artifact": "swe-bench-verified/eval.parquet",
                        "expected_records": 1,
                        "sha256": swe_sha,
                    },
                ],
            }
        )
    )

    # AA suite
    aa_dir = root / corpus_version / "aa"
    aa_text = (
        "Calculate the exact partition function of the two dimensional Ising model on a periodic "
        "square lattice at the critical Kramers Wannier self dual temperature."
    )
    _write_eval_parquet(
        aa_dir / "hle" / "test.parquet",
        [{"id": "hle-0", "text": aa_text}],
    )
    aa_manifest_path = aa_dir / "_manifest.json"
    aa_manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "corpus_version": corpus_version,
                "required": True,
                "status": "complete",
                "benchmarks": [
                    {
                        "name": "Humanity's Last Exam",
                        "artifact": "hle/test.parquet",
                        "expected_records": 1,
                    }
                ],
            }
        )
    )

    # Uncheatable suite
    unch_dir = root / corpus_version / "uncheatable"
    unch_text = (
        "An observational study of exoplanet atmospheric transmission spectra recorded by space "
        "interferometry revealed unexpected sodium absorption lines at twilight."
    )
    _write_eval_parquet(
        unch_dir / "arxiv_physics" / "test.parquet",
        [{"id": "uncheatable-arxiv_physics-0", "text": unch_text}],
    )
    unch_manifest_path = unch_dir / "_manifest.json"
    unch_manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "corpus_version": corpus_version,
                "required": True,
                "status": "complete",
                "benchmarks": [
                    {
                        "name": "Uncheatable Eval arxiv_physics",
                        "artifact": "arxiv_physics/test.parquet",
                        "expected_records": 1,
                    }
                ],
            }
        )
    )

    # LMH best-effort suite (includes one real task and one excluded false-positive task)
    lmh_dir = root / corpus_version / "lmh"
    gsm_text = (
        "Janet ducks lay sixteen eggs every single morning and she bakes muffins for her friends "
        "using four eggs and sells the remainder at the farmers market."
    )
    wiki_text = (
        "Valkyria Chronicles III is a tactical role playing video game developed by Sega and "
        "Media Vision for the PlayStation Portable handheld console."
    )
    _write_eval_parquet(
        lmh_dir / "gsm8k" / "eval.parquet",
        [{"id": "gsm8k-0", "text": gsm_text}],
    )
    _write_eval_parquet(
        lmh_dir / "wikitext" / "eval.parquet",
        [{"id": "wikitext-0", "text": wiki_text}],
    )
    lmh_manifest_path = lmh_dir / "_manifest.json"
    lmh_manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "corpus_version": corpus_version,
                "required": False,
                "status": "complete_with_failures",
                "included_leaf_tasks": ["gsm8k", "wikitext"],
                "required_tasks": {"gsm8k": ["gsm8k"]},
                "artifacts": [
                    {"task": "gsm8k", "artifact": "gsm8k/eval.parquet", "records": 1},
                    {"task": "wikitext", "artifact": "wikitext/eval.parquet", "records": 1},
                ],
            }
        )
    )

    return RequiredDatakitEvals(
        root=str(root / corpus_version),
        version=corpus_version,
        aa=RequiredEvalSuite(str(aa_manifest_path), ("Humanity's Last Exam",)),
        uncheatable=RequiredEvalSuite(str(unch_manifest_path), ("Uncheatable Eval arxiv_physics",)),
        lmh=BestEffortEvalSuite(str(lmh_manifest_path), corpus_version, {"gsm8k": 1}),
        atlas=RequiredEvalManifest(
            path=str(atlas_manifest_path),
            version=atlas_version,
            names=("micro210-math500", "swe-bench-verified"),
            source_catalog_sha256=atlas_catalog_sha,
        ),
    )


def test_empty_benchmark_corpus_fails_closed(atlas_db: LocalAtlasDb, object_store: LocalObjectStore) -> None:
    empty_corpus = BenchmarkCorpusPin(name="empty", benchmarks={})
    task = TaskSpec(task_id="t1", prompt="Solve x + 1 = 2 for x.", grader_type="python")

    with pytest.raises(ValueError, match="empty"):
        scan_lexical_contamination([task], empty_corpus)

    with pytest.raises(ValueError, match="empty"):
        run_decontaminate(
            db=atlas_db,
            store=object_store,
            source_id="demo/empty-corpus-source",
            benchmark_corpus=empty_corpus,
            run_id=uuid4(),
            iris_job_id=None,
            stage_commit_sha="1" * 40,
        )

    unmatchable_corpus = BenchmarkCorpusPin(name="punct-only", benchmarks={"b1": ("12345 67890",)})
    with pytest.raises(ValueError, match="zero matchable bloom features"):
        scan_lexical_contamination([task], unmatchable_corpus)


def test_canonical_eval_corpus_loading_scanning_and_receipt_provenance(
    tmp_path: Path,
    atlas_db: LocalAtlasDb,
    object_store: LocalObjectStore,
) -> None:
    binding = _build_local_required_binding(tmp_path / "eval_corpus")
    corpus = load_canonical_eval_corpus(binding=binding)

    # 2 atlas + 1 aa + 1 uncheatable + 1 lmh (wikitext is excluded via DECON_EXCLUDED_EVAL_TASKS)
    assert corpus.benchmark_count == 5
    assert corpus.benchmark_names == (
        "Humanity's Last Exam",
        "Uncheatable Eval arxiv_physics",
        "lmh:gsm8k",
        "micro210-math500",
        "swe-bench-verified",
    )
    assert len(corpus.manifest_refs) == 4
    assert corpus.sha256 == load_canonical_eval_corpus(binding=binding).sha256

    fixture_dir = write_jsonl_fixture(
        tmp_path / "source_rows",
        [
            {
                "task_id": "clean_task",
                "prompt": "Compute the eigenvalues of a three by three symmetric tridiagonal Toeplitz matrix.",
            },
            {
                "task_id": "leaked_micro210",
                "prompt": (
                    "Prove that for every positive integer n greater than two the Diophantine equation "
                    "has no nontrivial integer solutions in the ring of rational integers."
                ),
            },
            {
                "task_id": "leaked_lmh_gsm8k",
                "prompt": (
                    "Janet ducks lay sixteen eggs every single morning and she bakes muffins for her friends "
                    "using four eggs and sells the remainder at the farmers market."
                ),
            },
            {
                "task_id": "excluded_wikitext_should_pass",
                "prompt": (
                    "Valkyria Chronicles III is a tactical role playing video game developed by Sega and "
                    "Media Vision for the PlayStation Portable handheld console."
                ),
            },
        ],
    )

    source = make_source(
        source_id="demo/canonical-decontam-permissive",
        repo="demo/canonical-decontam",
        modes=StageModes(decontam_mode=ExecutionMode.PERMISSIVE),
    )
    deps = make_per_source_deps(
        store=object_store,
        fixtures_by_repo={"demo/canonical-decontam": fixture_dir},
        licenses_by_repo={"demo/canonical-decontam": ("Apache-2.0",)},
        benchmark_corpus=corpus,
    )
    batch = run_batch_pipeline(
        db=atlas_db,
        deps=deps,
        specs=[source],
        stage_commit_sha="1" * 40,
        main_commit_sha="1" * 40,
    )
    outcome = batch.outcomes[0]
    assert outcome.final_status == SourceStatus.AVAILABLE

    decontam_receipt = outcome.receipts[StageName.DECONTAMINATE]
    out = decontam_receipt.output_ref
    assert out["corpus_name"] == corpus.name
    assert out["corpus_sha256"] == corpus.sha256
    assert out["benchmark_count"] == 5
    assert out["benchmark_names"] == list(corpus.benchmark_names)
    assert out["manifest_refs"] == list(corpus.manifest_refs)
    assert out["contamination_status"] == "REMEDIATED"
    assert out["input_tasks"] == 4
    assert out["contaminated_tasks"] == 2
    assert out["retained_tasks"] == 2
    assert out["per_benchmark_counts"] == {
        "lmh:gsm8k": 1,
        "micro210-math500": 1,
    }
    assert decontam_receipt.input_pin["benchmark_corpus_sha256"] == corpus.sha256
    assert decontam_receipt.input_pin["benchmark_count"] == 5

    # Verify STRICT mode also records full corpus provenance on exclusion.
    strict_source = make_source(
        source_id="demo/canonical-decontam-strict",
        repo="demo/canonical-decontam",
        modes=StageModes(decontam_mode=ExecutionMode.STRICT),
    )
    strict_batch = run_batch_pipeline(
        db=atlas_db,
        deps=deps,
        specs=[strict_source],
        stage_commit_sha="1" * 40,
        main_commit_sha="1" * 40,
    )
    strict_outcome = strict_batch.outcomes[0]
    assert strict_outcome.final_status == SourceStatus.EXCLUDED
    strict_out = strict_outcome.receipts[StageName.DECONTAMINATE].output_ref
    assert strict_out["corpus_name"] == corpus.name
    assert strict_out["corpus_sha256"] == corpus.sha256
    assert strict_out["benchmark_count"] == 5
    assert strict_out["per_benchmark_counts"] == {
        "lmh:gsm8k": 1,
        "micro210-math500": 1,
    }


@pytest.mark.parametrize("manifest_sha256", [None, "a" * 64])
def test_decontamination_selects_the_pinned_parquet_column(tmp_path: Path, manifest_sha256: str | None) -> None:
    first_prompt = "Locate the largest island in the Mediterranean sea"
    second_prompt = "Compute the energy released during this chemical reaction"
    artifact = tmp_path / "benchmark.parquet"
    pq.write_table(pa.table({"text": [first_prompt], "alternate": [second_prompt]}), artifact)
    corpus = BenchmarkCorpusPin(
        name="two-columns",
        artifact_paths={"benchmark": str(artifact)},
        manifest_sha256=manifest_sha256,
    )
    alternate_corpus = replace(corpus, text_field="alternate")
    tasks = [
        TaskSpec(task_id="first", prompt=first_prompt, grader_type=GraderType.RULE_BASED),
        TaskSpec(task_id="second", prompt=second_prompt, grader_type=GraderType.RULE_BASED),
    ]

    assert scan_lexical_contamination(tasks, corpus).contaminated_task_ids == {"first"}
    assert scan_lexical_contamination(tasks, alternate_corpus).contaminated_task_ids == {"second"}
    assert corpus.sha256 != alternate_corpus.sha256


def test_default_benchmark_corpus_pin_uses_canonical_threshold_against_stock_phrases() -> None:
    """Default BenchmarkCorpusPin parameters avoid single-phrase false positives while catching copied problems."""
    eval_problem = (
        "Let ABC be a triangle with side lengths 13, 14, and 15. Compute the area of its inscribed circle "
        "expressed as m/n where m and n are relatively prime positive integers."
    )
    distinct_problem_same_boilerplate = (
        "A bag contains seven red marbles and five blue marbles drawn without replacement. Find the probability "
        "that both drawn marbles are red, written as m/n where m and n are relatively prime positive integers."
    )
    corpus = BenchmarkCorpusPin(name="math-eval-pin", benchmarks={"math500": (eval_problem,)})

    hits = scan_lexical_contamination(
        [
            TaskSpec(task_id="clean_boilerplate", prompt=distinct_problem_same_boilerplate, grader_type="python"),
            TaskSpec(task_id="copied_eval", prompt=eval_problem, grader_type="python"),
        ],
        corpus,
    )
    assert hits.contaminated_task_ids == {"copied_eval"}
    assert hits.per_benchmark_counts == {"math500": 1}
