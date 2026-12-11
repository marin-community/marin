# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The evaldash panel and comparison views: cross-cohort selection, coverage filtering, qualified
aggregates, and head-to-head difference intervals."""


import pytest
from evaldash import app as evaldash_app
from evaldash.app import MemoryRecordStore
from evaldash.catalog import CatalogFilters
from evaldash.metrics import (
    ALL_COHORTS,
    build_comparison,
    build_meta,
    build_model_detail,
    build_panel,
    eval_suites,
    panel_request,
)
from evalrecords.eval_policy import EVALCHEMY_COMMIT
from evalrecords.eval_policy_sources import POLICY_SOURCE_DIGESTS, SEPTEMBER_16_VERSION, SEPTEMBER_24_VERSION
from evalrecords.eval_stats import Completeness, MissingPolicy
from evalrecords.model_identity import model_config_digest
from evalrecords.policy_release import (
    PolicyEvalSpec,
    PolicyFormatSpec,
    PolicyRelease,
    RecordOrigin,
    ReleaseAdmission,
    ReleasedRun,
    strip_agent_budgets,
)
from evalrecords.records import (
    BenchmarkMetadataRef,
    BenchmarkMetricRef,
    CuratedAgentRef,
    CuratedRef,
    CuratedSettings,
    EvalchemyRef,
    EvalRef,
    EvalRunRecord,
    EvalTaskRef,
    HarborRef,
    HardwareRef,
    MetricKind,
    ModelAgentConfig,
    ModelConfigRef,
    ModelGenerationConfig,
    ModelRef,
    ModelResourceConfig,
    ModelServeConfig,
    PromptFormat,
    Provenance,
    ResolvedEvaluationSelection,
    RunStatus,
    ServingParams,
    TaskCoverage,
    TaskMachineSettings,
    evaluation_identity,
)
from rigging.filesystem.step_status import STATUS_SUCCESS
from starlette.testclient import TestClient

ITEMS = 1000


def _model_config(
    *,
    name: str,
    location: str,
    revision: str | None = None,
    max_model_len: int | None = None,
    max_gen_toks: int | None = None,
    chat_template_kwargs: dict[str, bool | str] | None = None,
) -> ModelConfigRef:
    """The model configuration a launch stores when the model YAML sets only these fields."""
    return ModelConfigRef(
        name=name,
        location=location,
        revision=revision,
        tokenizer=None,
        apply_chat_template=True,
        resource_hint=ModelResourceConfig(hbm_gb=None, gpu={}, cpu=None, memory=None, disk=None),
        serve=ModelServeConfig(
            backend="vllm",
            tensor_parallel_size=None,
            data_parallel_size=None,
            max_model_len=max_model_len,
            max_num_batched_tokens=None,
            max_num_seqs=None,
            hf_overrides=None,
            limit_mm_per_prompt=None,
            tool_call_parser=None,
            reasoning_parser=None,
            vllm_extra_args=(),
            chat_template=None,
            auto_overrides=True,
        ),
        generation=ModelGenerationConfig(
            max_gen_toks=max_gen_toks, extra_gen_kwargs={}, chat_template_kwargs=chat_template_kwargs or {}
        ),
        agent=ModelAgentConfig(agent_kwargs={}),
    )


def _record(
    model: str,
    eval_name: str,
    version: str | None,
    created_at: str,
    value: float | None,
    *,
    coverage: dict[str, TaskCoverage] | None = None,
    accelerator: str = "v6e-8",
    family: str | None = None,
    eval_runtime: str = "i",
    num_fewshot: int | None = 0,
    primary_metric: str | None = None,
    metric_kind: MetricKind | None = None,
    limit: int | None = None,
    metric: str = "acc,none",
) -> EvalRunRecord:
    succeeded = value is not None
    metrics = (
        {eval_name: {metric: value, f"{metric.split(',', 1)[0]}_stderr,none": 0.01, "sample_len": float(ITEMS)}}
        if succeeded
        else {}
    )
    benchmark = None
    canonical_metrics: dict[str, dict[str, float]] = {}
    if primary_metric is not None and metric_kind is not None:
        source_metric = metric.split(",", 1)[0]
        benchmark = BenchmarkMetadataRef(
            schema_version=1,
            task=eval_name,
            primary_metric=primary_metric,
            metric_kind=metric_kind,
            metrics=(
                BenchmarkMetricRef(
                    name=primary_metric,
                    source_name=source_metric,
                    kind=metric_kind,
                    higher_is_better=True,
                ),
            ),
            n_benchmark=next(iter((coverage or {}).values())).n_benchmark if coverage else None,
            n_attempted=next(iter((coverage or {}).values())).n_attempted if coverage else None,
        )
        canonical_source = {
            "acc": "accuracy",
            "exact_match": "accuracy",
            "acc_norm": "normalized_accuracy",
            "pass@1": "pass_at_1",
        }.get(source_metric, source_metric)
        if succeeded and canonical_source == primary_metric:
            canonical_metrics[eval_name] = {primary_metric: value, f"{primary_metric}_stderr": 0.01}
    return EvalRunRecord(
        run_id=f"{model}-{eval_name}-{created_at}",
        group_id=f"{model}-{created_at}",
        created_at=created_at,
        user="tester",
        version=version,
        model=ModelRef(name=model, location="loc", backend="vllm"),
        eval=EvalRef(
            name=eval_name,
            mechanism="evalchemy",
            family=family,
            tasks=(
                EvalTaskRef(
                    name=eval_name,
                    num_fewshot=num_fewshot,
                    benchmark=benchmark,
                ),
            ),
            evalchemy=(
                EvalchemyRef(
                    apply_chat_template=False,
                    max_gen_toks=128,
                    max_eval_instances=limit,
                    num_concurrent=8,
                    batch_size=None,
                    seed=0,
                )
                if limit is not None
                else None
            ),
        ),
        hardware=HardwareRef(platform="tpu", accelerator=accelerator, region_or_cluster="us-central2"),
        status=RunStatus.SUCCEEDED if succeeded else RunStatus.INFRA_FAILED,
        error=None,
        results_path="p",
        metrics=metrics,
        canonical_metrics=canonical_metrics,
        coverage=coverage or {},
        jobs={},
        log_tails={},
        provenance=Provenance(git_sha="s", eval_runtime=eval_runtime, launch_host="h"),
    )


def test_panel_takes_the_latest_valid_result_for_each_benchmark_across_cohorts():
    """A newer cohort that re-ran only part of a model's benchmark set does not hide the older
    results that are still the newest available for their own benchmark."""
    records = [
        _record("m", "mmlu", "v1", "2026-01-01T00:00:00+00:00", 0.50),
        _record("m", "mmlu", "v2", "2026-02-01T00:00:00+00:00", 0.70),
        _record("m", "gsm8k-0shot", "v1", "2026-01-01T00:00:00+00:00", 0.30),
    ]

    (row,) = build_panel(records, panel_request())["rows"]

    assert row["cells"]["mmlu"]["value"] == pytest.approx(0.70)
    assert row["cells"]["mmlu"]["version"] == "v2"
    assert row["cells"]["gsm8k-0shot"]["value"] == pytest.approx(0.30)
    assert row["cells"]["gsm8k-0shot"]["version"] == "v1"


def test_a_row_is_dated_by_its_newest_contributing_cell():
    records = [
        _record("m", "gsm8k-0shot", "v1", "2026-01-01T00:00:00+00:00", 0.30),
        _record("m", "mmlu", "v2", "2026-02-01T00:00:00+00:00", 0.70),
        _record("m", "drop", "v3", "2026-03-01T00:00:00+00:00", None),
    ]

    (row,) = build_panel(records, panel_request())["rows"]

    assert row["last_updated"] == "2026-02-01T00:00:00+00:00"


def test_panel_can_be_pinned_to_one_cohort():
    records = [
        _record("m", "mmlu", "v1", "2026-01-01T00:00:00+00:00", 0.50),
        _record("m", "mmlu", "v2", "2026-02-01T00:00:00+00:00", 0.70),
    ]

    (row,) = build_panel(records, panel_request(cohort="v1"))["rows"]

    assert row["cells"]["mmlu"]["value"] == pytest.approx(0.50)


def test_unversioned_records_form_their_own_selectable_and_comparable_cohort():
    records = [
        _record("a", "mmlu", None, "2026-01-01T00:00:00+00:00", 0.40),
        _record("b", "mmlu", None, "2026-01-02T00:00:00+00:00", 0.60),
        _record("a", "mmlu", "v1", "2026-02-01T00:00:00+00:00", 0.90),
    ]
    request = panel_request(cohort="unversioned")

    rows = {row["model"]: row for row in build_panel(records, request)["rows"]}
    comparison = build_comparison(records, request, ("a", "b"))

    assert rows["a"]["cells"]["mmlu"]["value"] == pytest.approx(0.40)
    assert {cell["version"] for row in rows.values() for cell in row["cells"].values()} == {None}
    assert comparison["shared"] == ["mmlu"]
    assert build_meta(records)["versions"][-1] == "unversioned"


@pytest.mark.parametrize("cohort", ["v1", "v2"])
def test_panel_rows_and_gap_explanations_stay_within_the_selected_cohort(cohort):
    records = [
        _record("a", "mmlu", "v1", "2026-01-01T00:00:00+00:00", 0.5),
        _record("b", "mmlu", "v2", "2026-02-01T00:00:00+00:00", 0.7),
        _record("failed", "drop", cohort, "2026-03-01T00:00:00+00:00", None),
        _record("zero", "mmlu", cohort, "2026-03-01T00:00:00+00:00", 0.0),
        _record("a", "drop", "v2", "2026-02-01T00:00:00+00:00", None),
        _record("b", "math500", "v2", "2026-02-01T00:00:00+00:00", 0.8),
    ]

    panel = build_panel(records, panel_request(cohort=cohort))
    rows = {row["model"]: row for row in panel["rows"]}

    assert set(rows) == ({"a", "failed", "zero"} if cohort == "v1" else {"a", "b", "failed", "zero"})
    assert rows["failed"]["missing"]["drop"]["reason"] == "status infra_failed"
    assert rows["zero"]["cells"]["mmlu"]["value"] == 0.0
    if cohort == "v1":
        assert rows["a"]["missing"] == {}
        assert "math500" not in panel["benchmarks"]
        assert "math500" not in panel["protocols"]
    assert all(cell["version"] == cohort for row in rows.values() for cell in row["cells"].values())


def test_a_failed_run_leaves_an_explained_gap_rather_than_a_blank_cell():
    records = [
        _record("m", "mmlu", None, "2026-01-01T00:00:00+00:00", 0.5),
        _record("m", "drop", None, "2026-01-02T00:00:00+00:00", None),
    ]

    (row,) = build_panel(records, panel_request())["rows"]

    assert "drop" not in row["cells"]
    assert row["missing"]["drop"]["reason"] == "status infra_failed"


def test_a_missing_declared_metric_explains_the_gap():
    record = _record(
        "m",
        "drop",
        None,
        "2026-01-01T00:00:00+00:00",
        0.5,
        primary_metric="f1",
        metric_kind=MetricKind.CONTINUOUS,
    )

    (row,) = build_panel([record], panel_request())["rows"]

    assert row["missing"]["drop"]["reason"] == "declared metric f1 not in canonical results"


def test_cells_carry_the_interval_and_what_it_covers():
    """A run whose mechanism reports no attempted count cannot claim it graded everything, so its
    interval is labelled as covering sampling error alone."""
    records = [_record("m", "mmlu", None, "2026-01-01T00:00:00+00:00", 0.6)]

    (row,) = build_panel(records, panel_request())["rows"]

    cell = row["cells"]["mmlu"]
    assert cell["interval_kind"] == "sampling_only"
    assert cell["low"] < 0.6 < cell["high"]
    assert cell["n_scored"] == ITEMS


def test_a_partly_graded_run_reports_a_wider_identified_interval():
    """Admitting a run that graded 92% of its trials costs at least 8 points of interval width."""
    records = [
        _record(
            "m",
            "aime",
            None,
            "2026-01-01T00:00:00+00:00",
            0.6,
            coverage={"aime": TaskCoverage(n_attempted=1087, n_scored=ITEMS, errors={"AgentTimeoutError": 87})},
        )
    ]

    (row,) = build_panel(records, panel_request())["rows"]

    cell = row["cells"]["aime"]
    assert cell["interval_kind"] == "identified"
    assert cell["high"] - cell["low"] >= 1 - ITEMS / 1087
    assert cell["errors"] == {"AgentTimeoutError": 87}


def test_a_run_below_the_coverage_gate_is_rejected_with_its_rate():
    records = [
        _record(
            "m",
            "aime",
            None,
            "2026-01-01T00:00:00+00:00",
            0.6,
            coverage={"aime": TaskCoverage(n_attempted=2000, n_scored=ITEMS, errors={"AgentTimeoutError": 1000})},
        )
    ]

    (row,) = build_panel(records, panel_request())["rows"]

    assert row["cells"] == {}
    assert row["missing"]["aime"]["reason"] == "coverage 0.500 below 0.90"


def test_capped_canary_does_not_replace_a_full_run_and_reports_the_column_protocol():
    full = _record("m", "gsm8k", None, "2026-01-01T00:00:00+00:00", 0.6)
    canary = _record(
        "m",
        "gsm8k",
        None,
        "2026-02-01T00:00:00+00:00",
        1.0,
        coverage={"gsm8k": TaskCoverage(n_benchmark=1319, n_attempted=1, n_scored=1, n_correct=1)},
        primary_metric="accuracy",
        metric_kind=MetricKind.BINARY,
        limit=1,
    )
    canary_only = _record(
        "canary-only",
        "gsm8k",
        None,
        "2026-02-01T00:00:00+00:00",
        1.0,
        coverage={"gsm8k": TaskCoverage(n_benchmark=1319, n_attempted=1, n_scored=1, n_correct=1)},
        primary_metric="accuracy",
        metric_kind=MetricKind.BINARY,
        limit=1,
    )

    panel = build_panel([full, canary, canary_only], panel_request())

    rows = {row["model"]: row for row in panel["rows"]}
    assert rows["m"]["cells"]["gsm8k"]["run_id"] == full.run_id
    assert rows["canary-only"]["missing"]["gsm8k"]["reason"] == "benchmark coverage 0.001 below 0.90"
    assert panel["protocols"] == {"gsm8k": {"metric": "accuracy", "kind": "binary"}}
    assert panel["request"]["min_benchmark_coverage"] == 0.9


def test_declared_binary_protocol_survives_continuous_interval_demotion():
    record = _record(
        "m",
        "gsm8k",
        None,
        "2026-02-01T00:00:00+00:00",
        0.6,
        coverage={"gsm8k": TaskCoverage(n_benchmark=ITEMS, n_attempted=ITEMS, n_scored=ITEMS, n_correct=0)},
        primary_metric="accuracy",
        metric_kind=MetricKind.BINARY,
    )

    panel = build_panel([record], panel_request())

    assert panel["protocols"] == {"gsm8k": {"metric": "accuracy", "kind": "binary"}}
    assert panel["rows"][0]["cells"]["gsm8k"]["metric_kind"] == "continuous"


def test_model_history_keeps_legacy_alias_compatible_with_new_protocol():
    legacy = _record("m", "drop", None, "2026-01-01T00:00:00+00:00", 0.8, metric="exact_match,none")
    declared = _record(
        "m",
        "drop",
        None,
        "2026-02-01T00:00:00+00:00",
        0.6,
        primary_metric="accuracy",
        metric_kind=MetricKind.BINARY,
    )

    detail = build_model_detail([legacy, declared], "m", panel_request())

    assert detail is not None
    assert [point["run_id"] for point in detail["history"]["drop"]] == [legacy.run_id, declared.run_id]
    runs = {run["run_id"]: run for run in detail["runs"]}
    assert runs[legacy.run_id]["headline"] is not None
    assert runs[legacy.run_id]["gap_reason"] is None


def test_comparison_accepts_legacy_filter_variants_of_one_metric():
    records = [
        _record("a", "gsm8k", None, "2026-01-01T00:00:00+00:00", 0.6, metric="acc,none"),
        _record("b", "gsm8k", None, "2026-01-01T00:00:00+00:00", 0.5, metric="acc,strict-match"),
    ]

    comparison = build_comparison(records, panel_request(), ("a", "b"))

    assert comparison["shared"] == ["gsm8k"]
    assert comparison["rows"][0]["differences"]["b"]["low"] < comparison["rows"][0]["differences"]["b"]["high"]


def test_complete_panel_filtering_keeps_only_models_with_every_selected_benchmark():
    records = [
        _record("full", "mmlu", None, "2026-01-01T00:00:00+00:00", 0.6),
        _record("full", "drop", None, "2026-01-01T00:00:00+00:00", 0.4),
        _record("partial", "mmlu", None, "2026-01-01T00:00:00+00:00", 0.7),
    ]

    panel = build_panel(records, panel_request(benchmarks=("mmlu", "drop"), completeness=Completeness.COMPLETE_PANEL))

    assert [row["model"] for row in panel["rows"]] == ["full"]


def test_panel_filters_on_run_metadata():
    records = [
        _record("tpu-model", "mmlu", None, "2026-01-01T00:00:00+00:00", 0.6),
        _record("gpu-model", "mmlu", None, "2026-01-01T00:00:00+00:00", 0.7, accelerator="h100"),
    ]

    panel = build_panel(records, panel_request(filters={"accelerator": "h100"}))

    assert [row["model"] for row in panel["rows"]] == ["gpu-model"]


def test_no_aggregate_is_produced_unless_a_policy_is_named():
    """A mean across benchmarks has no interpretation without a declared panel and missing-data
    policy, so the panel does not offer one by default."""
    records = [_record("m", "mmlu", None, "2026-01-01T00:00:00+00:00", 0.6)]

    (row,) = build_panel(records, panel_request())["rows"]

    assert row["aggregate"] is None


def test_a_requested_aggregate_carries_its_panel_and_missing_policy():
    records = [
        _record("m", "mmlu", None, "2026-01-01T00:00:00+00:00", 0.6),
        _record("m", "drop", None, "2026-01-01T00:00:00+00:00", 0.4),
    ]

    panel = build_panel(
        records,
        panel_request(benchmarks=("mmlu", "drop")),
        aggregate_policy=MissingPolicy.REQUIRE_COMPLETE,
    )

    aggregate = panel["rows"][0]["aggregate"]
    assert aggregate["value"] == pytest.approx(0.5)
    assert aggregate["panel"] == ["mmlu", "drop"]
    assert aggregate["missing_policy"] == "require_complete"
    assert aggregate["metrics"] == ["accuracy", "accuracy"]
    # Two benchmarks under the same names are not the same benchmarks if different harness versions
    # defined them, so the aggregate carries the versions it spans.
    assert aggregate["runtimes"] == ["i"]


def test_an_incomplete_panel_has_no_aggregate_under_the_default_policy():
    records = [_record("m", "mmlu", None, "2026-01-01T00:00:00+00:00", 0.6)]

    panel = build_panel(
        records,
        panel_request(benchmarks=("mmlu", "drop")),
        aggregate_policy=MissingPolicy.REQUIRE_COMPLETE,
    )

    assert panel["rows"][0]["aggregate"] is None


def test_a_bounded_aggregate_widens_for_the_benchmark_a_model_never_ran():
    records = [_record("m", "mmlu", None, "2026-01-01T00:00:00+00:00", 0.6)]

    panel = build_panel(
        records,
        panel_request(benchmarks=("mmlu", "drop")),
        aggregate_policy=MissingPolicy.BOUND,
    )

    aggregate = panel["rows"][0]["aggregate"]
    assert aggregate["covered"] == 1
    assert aggregate["total"] == 2
    assert aggregate["high"] - aggregate["low"] >= 0.5


def test_panel_annotates_archived_models():
    records = [_record("keep", "mmlu", None, "2026-01-01T00:00:00+00:00", 0.6)]

    (row,) = build_panel(records, panel_request(), frozenset({"keep"}))["rows"]

    assert row["archived"] is True


def test_smoke_suites_stay_out_of_the_panel():
    records = [
        _record("m", "mmlu", None, "2026-01-01T00:00:00+00:00", 0.6),
        _record("m", "mmlu-smoke", None, "2026-01-02T00:00:00+00:00", 0.9),
    ]

    panel = build_panel(records, panel_request())

    assert panel["benchmarks"] == ["mmlu"]


def test_a_family_opens_on_the_variant_with_results_for_the_most_models():
    half_graded = {"gsm8k": TaskCoverage(n_attempted=2 * ITEMS, n_scored=ITEMS)}
    records = [
        _record("a", "gsm8k", None, "2026-01-01T00:00:00+00:00", 0.50, family="gsm8k", coverage=half_graded),
        _record("b", "gsm8k", None, "2026-01-01T00:00:00+00:00", 0.55, family="gsm8k", coverage=half_graded),
        _record("c", "gsm8k", None, "2026-01-01T00:00:00+00:00", 0.60, family="gsm8k"),
        _record("a", "gsm8k-0shot", None, "2026-01-01T00:00:00+00:00", 0.40, family="gsm8k"),
        _record("b", "gsm8k-0shot", None, "2026-01-01T00:00:00+00:00", 0.45, family="gsm8k"),
    ]

    strict = build_panel(records, panel_request())
    relaxed = build_panel(records, panel_request(min_coverage=0.4))

    assert strict["families"] == [{"family": "gsm8k", "variants": ["gsm8k", "gsm8k-0shot"], "default": "gsm8k-0shot"}]
    assert relaxed["families"][0]["default"] == "gsm8k"


def test_a_family_counts_once_in_the_panel_the_coverage_and_the_aggregate():
    records = [
        _record("a", "gsm8k", None, "2026-01-01T00:00:00+00:00", 0.50, family="gsm8k"),
        _record("a", "gsm8k-0shot", None, "2026-01-01T00:00:00+00:00", 0.40, family="gsm8k"),
        _record("a", "mmlu", None, "2026-01-01T00:00:00+00:00", 0.60),
    ]

    panel = build_panel(records, panel_request(), aggregate_policy=MissingPolicy.REQUIRE_COMPLETE)

    assert panel["panel"] == ["gsm8k", "mmlu"]
    assert panel["benchmarks"] == ["gsm8k", "gsm8k-0shot", "mmlu"]
    (row,) = panel["rows"]
    assert row["covered"] == 2
    assert row["aggregate"]["panel"] == ["gsm8k", "mmlu"]
    assert row["aggregate"]["value"] == pytest.approx(0.55)


def test_completeness_is_judged_against_the_variant_each_column_shows():
    records = [
        _record("a", "gsm8k", None, "2026-01-01T00:00:00+00:00", 0.50, family="gsm8k"),
        _record("a", "gsm8k-0shot", None, "2026-01-01T00:00:00+00:00", 0.40, family="gsm8k"),
        _record("b", "gsm8k", None, "2026-01-01T00:00:00+00:00", 0.60, family="gsm8k"),
    ]

    panel = build_panel(records, panel_request(completeness=Completeness.COMPLETE_PANEL))

    assert panel["panel"] == ["gsm8k"]
    assert [row["model"] for row in panel["rows"]] == ["a", "b"]


def test_an_explicitly_requested_variant_is_the_one_the_column_shows():
    records = [
        _record("a", "gsm8k", None, "2026-01-01T00:00:00+00:00", 0.50, family="gsm8k"),
        _record("b", "gsm8k", None, "2026-01-01T00:00:00+00:00", 0.60, family="gsm8k"),
        _record("a", "gsm8k-0shot", None, "2026-01-01T00:00:00+00:00", 0.40, family="gsm8k"),
    ]

    panel = build_panel(records, panel_request(benchmarks=("gsm8k-0shot",)))

    assert panel["panel"] == ["gsm8k-0shot"]
    assert [row["cells"].get("gsm8k-0shot", {}).get("value") for row in panel["rows"]] == [pytest.approx(0.40)]


def test_an_eval_with_no_declared_family_is_a_column_of_one():
    records = [
        _record("a", "gsm8k", None, "2026-01-01T00:00:00+00:00", 0.5, family="gsm8k"),
        _record("a", "mmlu", None, "2026-01-01T00:00:00+00:00", 0.6),
    ]

    panel = build_panel(records, panel_request())

    assert panel["families"] == [
        {"family": "gsm8k", "variants": ["gsm8k"], "default": "gsm8k"},
        {"family": "mmlu", "variants": ["mmlu"], "default": "mmlu"},
    ]


def test_harbor_evals_share_their_dataset_family_across_versions():
    records = []
    for eval_name, dataset_version, family in (
        ("aime24-v1", "1.0", None),
        ("aime24-v2", "2.0", None),
        ("aime24-publication", "2.0", "publication-aime"),
    ):
        record = _record("a", eval_name, None, "2026-01-01T00:00:00+00:00", 0.5, family=family)
        records.append(
            record.model_copy(
                update={
                    "evaluation": record.evaluation.model_copy(
                        update={
                            "mechanism": "harbor",
                            "evalchemy": None,
                            "harbor": HarborRef(
                                dataset="aime24",
                                version=dataset_version,
                                agent="terminus-2",
                                env="daytona",
                            ),
                        }
                    )
                }
            )
        )

    assert build_meta(records)["families"] == [
        {"family": "aime24", "variants": ["aime24-v1", "aime24-v2"]},
        {"family": "publication-aime", "variants": ["aime24-publication"]},
    ]
    assert build_panel(records, panel_request())["families"] == [
        {"family": "publication-aime", "variants": ["aime24-publication"], "default": "aime24-publication"},
        {"family": "aime24", "variants": ["aime24-v1", "aime24-v2"], "default": "aime24-v1"},
    ]


def test_variants_with_equally_many_results_default_to_the_first_eval_name():
    records = [
        _record("a", "gsm8k", None, "2026-01-01T00:00:00+00:00", 0.5, family="gsm8k"),
        _record("a", "gsm8k-0shot", None, "2026-01-01T00:00:00+00:00", 0.4, family="gsm8k"),
    ]

    (column,) = build_panel(records, panel_request())["families"]

    assert column["default"] == "gsm8k"


def test_a_variant_in_a_family_keeps_its_own_cell_name_and_provenance():
    records = [
        _record(
            "a",
            "gsm8k",
            "v1",
            "2026-01-01T00:00:00+00:00",
            0.50,
            family="gsm8k",
            eval_runtime="evalchemy==1",
            num_fewshot=8,
        ),
        _record(
            "a",
            "gsm8k-0shot",
            "v2",
            "2026-02-01T00:00:00+00:00",
            0.40,
            family="gsm8k",
            eval_runtime="evalchemy==2",
            num_fewshot=0,
        ),
    ]

    (row,) = build_panel(records, panel_request())["rows"]

    assert sorted(row["cells"]) == ["gsm8k", "gsm8k-0shot"]
    assert row["cells"]["gsm8k"]["eval_runtime"] == "evalchemy==1"
    assert row["cells"]["gsm8k-0shot"]["eval_runtime"] == "evalchemy==2"
    assert row["cells"]["gsm8k"]["version"] == "v1"
    assert row["cells"]["gsm8k-0shot"]["version"] == "v2"
    assert row["cells"]["gsm8k"]["num_fewshot"] == 8
    assert row["cells"]["gsm8k-0shot"]["num_fewshot"] == 0
    assert row["cells"]["gsm8k-0shot"]["run_id"] == "a-gsm8k-0shot-2026-02-01T00:00:00+00:00"


def test_meta_keeps_the_variants_a_narrowed_panel_is_not_showing():
    records = [
        _record("a", "gsm8k", None, "2026-01-01T00:00:00+00:00", 0.5, family="gsm8k"),
        _record("a", "gsm8k-0shot", None, "2026-01-01T00:00:00+00:00", 0.4, family="gsm8k"),
    ]

    panel = build_panel(records, panel_request(benchmarks=("gsm8k-0shot",)))

    assert panel["families"] == [{"family": "gsm8k", "variants": ["gsm8k-0shot"], "default": "gsm8k-0shot"}]
    assert build_meta(records)["families"] == [{"family": "gsm8k", "variants": ["gsm8k", "gsm8k-0shot"]}]


def test_meta_reports_suites_facets_and_archived_models():
    records = [
        _record("a", "mmlu", None, "2026-01-01T00:00:00+00:00", 0.6),
        _record("b", "math500", None, "2026-01-02T00:00:00+00:00", 0.5, accelerator="h100"),
    ]

    meta = build_meta(records, frozenset({"b"}))

    assert meta["archived_models"] == ["b"]
    assert {group["suite"] for group in meta["suites"]} == {"NLP", "Chat / Math"}
    assert meta["facets"]["accelerator"] == ["h100", "v6e-8"]
    assert meta["facets"]["mechanism"] == ["evalchemy"]


def test_eval_suites_groups_known_evals_and_buckets_the_rest():
    grouped = {group["suite"]: group["evals"] for group in eval_suites({"mmlu", "drop", "math500", "mystery"}, {})}

    assert grouped["NLP"] == ["drop", "mmlu"]
    assert grouped["Chat / Math"] == ["math500"]
    assert grouped["Other"] == ["mystery"]


def test_comparison_scores_models_on_their_shared_benchmarks_only():
    records = [
        _record("a", "mmlu", None, "2026-01-01T00:00:00+00:00", 0.60),
        _record("a", "drop", None, "2026-01-01T00:00:00+00:00", 0.40),
        _record("b", "mmlu", None, "2026-01-01T00:00:00+00:00", 0.50),
    ]

    comparison = build_comparison(records, panel_request(), ("a", "b"))

    assert comparison["shared"] == ["mmlu"]
    assert set(comparison["benchmarks"]) == {"drop", "mmlu"}
    # `a` has a result on drop that `b` never ran, so the ranking number covers mmlu alone.
    assert comparison["aggregates"]["a"]["panel"] == ["mmlu"]
    assert comparison["aggregates"]["a"]["value"] == pytest.approx(0.60)


def test_comparison_model_picker_uses_selected_cohort_and_effective_family_panel():
    first = "2026-01-01T00:00:00+00:00"
    latest = "2026-02-01T00:00:00+00:00"
    records = [
        _record("archived", "mmlu", "v1", first, 0.56),
        _record("archived", "mmlu", "v2", latest, 0.60),
        _record("archived", "gsm8k", "v2", latest, 0.00, family="gsm8k"),
        _record("complete", "mmlu", "v2", latest, 0.70),
        _record("complete", "gsm8k", "v2", latest, 0.80, family="gsm8k"),
        _record("other-setting", "mmlu", "v2", latest, 0.72),
        _record("other-setting", "gsm8k-0shot", "v2", latest, 0.65, family="gsm8k"),
        _record("older-positive", "mmlu", "v1", first, 0.80),
        _record("older-positive", "mmlu", "v2", latest, 0.00),
        _record("older-positive", "gsm8k", "v2", latest, 0.00, family="gsm8k"),
        _record("smoke-only", "mmlu-smoke", "v2", latest, 0.99),
    ]
    store = MemoryRecordStore()
    store.refresh(records)
    store.set_model_archived("archived", True, None)
    complete = panel_request(
        cohort="v2",
        benchmarks=("mmlu", "gsm8k", "gsm8k-0shot"),
        completeness=Completeness.COMPLETE_PANEL,
    )

    assert store.comparison_models(complete)["models"] == ["archived", "complete"]
    assert store.comparison_models(panel_request(cohort="v1"))["models"] == ["archived", "older-positive"]
    assert store.comparison_models(panel_request())["models"] == ["archived", "complete", "other-setting"]

    request = panel_request(cohort="v2", benchmarks=("mmlu", "gsm8k"))
    assert store.comparison_models(request)["models"] == ["archived", "complete", "other-setting"]
    result = store.comparison(request, ("archived", "complete"))
    gsm8k = next(row for row in result["rows"] if row["benchmark"] == "gsm8k")
    assert gsm8k["cells"]["archived"]["value"] == 0.0

    store.refresh([_record("new-generation", "mmlu", "v2", latest, 0.9)])
    assert store.comparison_models(request)["models"] == ["new-generation"]


def test_comparison_model_picker_does_not_choose_a_protocol_from_filtered_models():
    timestamp = "2026-02-01T00:00:00+00:00"
    store = MemoryRecordStore()
    store.refresh(
        [
            _record(
                "declared",
                "mmlu",
                "v2",
                timestamp,
                0.8,
                primary_metric="accuracy",
                metric_kind=MetricKind.BINARY,
                accelerator="h100",
            ),
            _record("admitted", "mmlu", "v2", timestamp, 0.7),
            _record("other-metric", "mmlu", "v2", timestamp, 0.82, metric="acc_norm,none"),
        ]
    )
    request = panel_request(cohort="v2", filters={"accelerator": "v6e-8"})
    assert store.comparison_models(request)["models"] == ["admitted"]
    result = store.comparison(request, ("admitted", "other-metric"))
    assert result["shared"] == []
    assert list(result["rows"][0]["cells"]) == ["admitted"]


def test_comparison_reports_a_difference_interval_against_each_benchmark_leader():
    """A ten-point gap over a thousand items each is a real ordering; the interval says so without a
    reader having to compare two error bars by eye."""
    records = [
        _record("a", "mmlu", None, "2026-01-01T00:00:00+00:00", 0.60),
        _record("b", "mmlu", None, "2026-01-01T00:00:00+00:00", 0.50),
    ]

    (row,) = build_comparison(records, panel_request(), ("a", "b"))["rows"]

    assert row["leader"] == "a"
    difference = row["differences"]["b"]
    assert difference["separated"] is True
    assert difference["low"] < 0.10 < difference["high"]
    assert "a" not in row["differences"]


def test_a_difference_that_the_runs_cannot_resolve_is_not_reported_as_separated():
    records = [
        _record("a", "mmlu", None, "2026-01-01T00:00:00+00:00", 0.601),
        _record("b", "mmlu", None, "2026-01-01T00:00:00+00:00", 0.600),
    ]

    (row,) = build_comparison(records, panel_request(), ("a", "b"))["rows"]

    assert row["differences"]["b"]["separated"] is False
    assert row["differences"]["b"]["low"] < 0.0


def test_ungraded_items_can_unsettle_an_ordering_that_sampling_error_alone_would_settle():
    """The same six-point gap over the same thousand graded items, twice: an ordering when both runs
    graded everything they attempted, and no ordering once the trailing run left 8% ungraded. The
    ungraded trials could take any value, and admitting a batch means admitting that."""
    leader = _record("a", "aime", None, "2026-01-01T00:00:00+00:00", 0.56)
    complete = _record("b", "aime", None, "2026-01-01T00:00:00+00:00", 0.50)
    partial = _record(
        "b",
        "aime",
        None,
        "2026-01-01T00:00:00+00:00",
        0.50,
        coverage={"aime": TaskCoverage(n_attempted=1087, n_scored=ITEMS, errors={"AgentTimeoutError": 87})},
    )

    (settled,) = build_comparison([leader, complete], panel_request(), ("a", "b"))["rows"]
    (unsettled,) = build_comparison([leader, partial], panel_request(), ("a", "b"))["rows"]

    assert settled["differences"]["b"]["separated"] is True
    assert unsettled["differences"]["b"]["separated"] is False


def test_comparison_honours_the_benchmark_selection_it_was_asked_for():
    """A comparison launched from a narrowed panel scores the benchmarks that panel was showing."""
    records = [
        _record("a", "mmlu", None, "2026-01-01T00:00:00+00:00", 0.60),
        _record("a", "drop", None, "2026-01-01T00:00:00+00:00", 0.40),
        _record("b", "mmlu", None, "2026-01-01T00:00:00+00:00", 0.50),
        _record("b", "drop", None, "2026-01-01T00:00:00+00:00", 0.30),
    ]

    comparison = build_comparison(records, panel_request(benchmarks=("mmlu",)), ("a", "b"))

    assert comparison["benchmarks"] == ["mmlu"]
    assert comparison["aggregates"]["a"]["panel"] == ["mmlu"]


def test_policy_comparison_excludes_wrong_mode_and_groups_model_yamls():
    def policy_run(thinking: bool, config_thinking: bool, created_at: str, name: str = "same-name") -> EvalRunRecord:
        record = _record(name, "math500", SEPTEMBER_24_VERSION, created_at, 0.5)
        model_config = _model_config(
            name=name, location="org/model", chat_template_kwargs={"enable_thinking": config_thinking}
        )
        return record.model_copy(
            update={
                "model": ModelRef(name=name, location="org/model", backend="vllm", config=model_config),
                "provenance": record.provenance.model_copy(update={"eval_runtime": EVALCHEMY_COMMIT}),
                "evaluation": record.evaluation.model_copy(
                    update={
                        "source_digest": POLICY_SOURCE_DIGESTS[SEPTEMBER_24_VERSION]["math500"],
                        "tasks": (EvalTaskRef(name="MATH500", num_fewshot=0, generation=True),),
                        "evalchemy": EvalchemyRef(
                            apply_chat_template=True,
                            max_gen_toks=None,
                            max_eval_instances=None,
                            num_concurrent=16,
                            batch_size="1",
                            seed=42,
                            chat_template_kwargs={"enable_thinking": thinking},
                        ),
                    }
                ),
            }
        )

    first = policy_run(True, False, "2026-09-25T01:00:00+00:00")
    second = policy_run(True, True, "2026-09-25T02:00:00+00:00")
    invalid = policy_run(False, False, "2026-09-25T03:00:00+00:00")
    other_invalid = policy_run(False, False, "2026-09-25T04:00:00+00:00", "other-model")
    previous_cohort = invalid.model_copy(
        update={"run_id": "previous-cohort", "version": "eval-policy-2026-09-16-verified"}
    )
    smoke = invalid.model_copy(
        update={
            "run_id": "smoke-run",
            "evaluation": invalid.evaluation.model_copy(update={"name": "math500-smoke"}),
        }
    )
    records = [first, second, invalid, other_invalid, previous_cohort, smoke]
    request = panel_request(cohort=SEPTEMBER_24_VERSION, model_query="same-name")
    panel = build_panel(records, request)

    assert len(panel["rows"]) == 1
    assert panel["rows"][0]["model"] == "same-name"
    assert panel["rows"][0]["cells"]["math500"]["run_id"] == second.run_id
    assert [(item["run_id"], item["benchmark"]) for item in panel["policy_rejections"]] == [(invalid.run_id, "math500")]
    detail = build_model_detail([first, second, invalid], "same-name", request)
    assert detail is not None
    rejected_run = next(run for run in detail["runs"] if run["run_id"] == invalid.run_id)
    assert rejected_run["headline"] is None


def test_policy_violations_only_exclude_runs_in_a_named_cohort():
    policy = SEPTEMBER_24_VERSION
    prior = [_record(model, "math500", "v1", "2026-09-24T00:00:00+00:00", 0.4) for model in ("a", "b")]
    violating = [_record(model, "math500", policy, "2026-09-25T00:00:00+00:00", 0.6) for model in ("a", "b")]
    records = prior + violating
    newest = {record.model.name: record.run_id for record in violating}

    panel = build_panel(records, panel_request())
    assert {row["model"]: row["cells"]["math500"]["run_id"] for row in panel["rows"]} == newest
    assert panel["policy_rejections"] == []
    assert "math500" in build_meta(violating)["evals"]

    named_panel = build_panel(records, panel_request(cohort=policy))
    assert named_panel["rows"] == []
    assert {item["run_id"] for item in named_panel["policy_rejections"]} == set(newest.values())

    store = MemoryRecordStore()
    policy_only = _record("policy-only", "math500", policy, "2026-09-25T00:00:00+00:00", 0.6)
    older_policy_run = _record("a", "math500", SEPTEMBER_16_VERSION, "2026-09-23T00:00:00+00:00", 0.3)
    store.refresh([*records, policy_only, older_policy_run])
    config = evaldash_app.EvaldashConfig.from_env({"EVALDASH_STORE": "local", "RECORDS_PREFIXES": " "})
    api = evaldash_app.build_api(store, evaldash_app.NullClusterGateway(), config)
    with TestClient(api.app) as client:
        comparison = client.get("/compare", params={"models": "a,b", "cohort": ALL_COHORTS}).json()
        assert {model: cell["run_id"] for model, cell in comparison["rows"][0]["cells"].items()} == newest
        assert comparison["policy_rejections"] == []

        named_comparison = client.get("/compare", params={"models": "a,b", "cohort": policy}).json()
        assert named_comparison["rows"] == []
        assert {item["run_id"] for item in named_comparison["policy_rejections"]} == set(newest.values())

        candidates = []
        for cohort in (ALL_COHORTS, policy, ALL_COHORTS):
            response = client.get("/comparison-models", params={"cohort": cohort})
            assert response.status_code == 200
            candidates.append(response.json()["models"])
        assert candidates == [["a", "b", "policy-only"], [], ["a", "b", "policy-only"]]

        panel_rows = client.get("/panel", params={"cohort": ALL_COHORTS}).json()["rows"]
        panel_cell = next(row for row in panel_rows if row["model"] == "a")["cells"]["math500"]
        assert panel_cell["run_id"] == newest["a"]

        for cohort in (ALL_COHORTS, "v1", "unversioned"):
            detail = client.get("/models/a", params={"cohort": cohort}).json()
            history = client.get("/history", params={"model": "a", "task": "math500", "cohort": cohort}).json()
            assert [cohort["version"] for cohort in detail["cohorts"]] == [policy, "v1", SEPTEMBER_16_VERSION]
            assert next(run for run in detail["runs"] if run["run_id"] == newest["a"])["headline"]["value"] == 0.6
            assert detail["history"]["math500"][-1]["run_id"] == newest["a"]
            assert history["points"][-1]["run_id"] == newest["a"]

        named_detail = client.get("/models/a", params={"cohort": policy}).json()
        named_history = client.get("/history", params={"model": "a", "task": "math500", "cohort": policy}).json()
        assert [cohort["version"] for cohort in named_detail["cohorts"]] == [policy, "v1", SEPTEMBER_16_VERSION]
        assert named_detail["current_version"] == policy
        rejected = next(run for run in named_detail["runs"] if run["run_id"] == newest["a"])
        assert rejected["headline"] is None
        assert rejected["policy_violations"]
        assert named_history["points"][0]["run_id"] == older_policy_run.run_id
        assert newest["a"] not in {point["run_id"] for point in named_history["points"]}


def test_panel_groups_tau_context_override_with_other_evals_despite_archived_config_alias():
    records = []
    for evaluation, context, tokens in (("math500", 73728, None), ("tau3-pi", 131072, 32768)):
        record = _record(
            "grug",
            evaluation,
            "test-cohort",
            "2026-10-21T00:00:00+00:00",
            0.5,
            primary_metric="accuracy",
            metric_kind=MetricKind.BINARY,
            coverage={
                evaluation: TaskCoverage(
                    n_benchmark=ITEMS,
                    n_attempted=ITEMS,
                    n_scored=ITEMS,
                    n_correct=ITEMS // 2,
                )
            },
        )
        config = _model_config(
            name="grug", location="org/grug", revision="1" * 40, max_model_len=context, max_gen_toks=tokens
        )
        records.append(
            record.model_copy(
                update={
                    "model": ModelRef(
                        name="grug",
                        location="org/grug",
                        backend="vllm",
                        config=config,
                        config_digest=model_config_digest(config),
                    )
                }
            )
        )
    store = MemoryRecordStore()
    store.refresh(records)
    tau_model = records[1].model
    assert tau_model.config is not None
    store.set_model_archived(f"grug@{model_config_digest(tau_model.config)[:12]}", True, None)

    panel = store.panel(panel_request(cohort="test-cohort"), None, False)

    assert len(panel["rows"]) == 1
    assert panel["rows"][0]["model"] == "grug"
    assert set(panel["rows"][0]["cells"]) == {"math500", "tau3-pi"}
    runs = store.catalog_runs(CatalogFilters(model="grug"), offset=0, limit=10).rows
    assert {row["eval_name"] for row in runs} == {"math500", "tau3-pi"}
    saved = store.get_record(records[1].run_id)
    assert saved is not None
    assert saved["model"]["config"]["serve"]["max_model_len"] == 131072
    assert saved["model"]["config_digest"] == records[1].model.config_digest


def test_compare_complete_panel_ignores_benchmarks_unique_to_unselected_models():
    records = [
        _record("a", "mmlu", "v1", "2026-09-25T01:00:00+00:00", 0.6),
        _record("b", "mmlu", "v1", "2026-09-25T01:00:00+00:00", 0.5),
        _record("c", "math500", "v1", "2026-09-25T01:00:00+00:00", 0.4),
    ]
    request = panel_request(completeness=Completeness.COMPLETE_PANEL)

    comparison = build_comparison(records, request, ("a", "b"))

    assert comparison["shared"] == ["mmlu"]
    assert set(comparison["rows"][0]["cells"]) == {"a", "b"}


def test_historical_policy_label_keeps_its_scores_for_marked_comparisons():
    historical = _record("a", "mmlu", "eval-policy-updated", "2026-09-25T01:00:00+00:00", 0.6)

    panel = build_panel([historical], panel_request(cohort="eval-policy-updated"))

    assert panel["rows"][0]["cells"]["mmlu"]["value"] == pytest.approx(0.6)
    assert panel["policy_rejections"] == []


def test_comparison_keeps_protocol_variants_and_matches_historical_shots():
    historical = [
        _record("old", name, "historical", "2026-01-01", 0.6, num_fewshot=shots, metric="exact_match,flexible-extract")
        for name, shots in (("gsm8k-0shot", 0), ("gsm8k", 5))
    ]
    native = []
    for shots, created in ((0, "2026-02-01"), (5, "2026-03-01")):
        record = _record(
            "new",
            f"configured-{shots}",
            None,
            created,
            0.7,
            num_fewshot=shots,
            metric="exact_match,strict-match",
            primary_metric="accuracy",
            metric_kind=MetricKind.BINARY,
            coverage={
                f"configured-{shots}": TaskCoverage(
                    n_benchmark=ITEMS, n_attempted=ITEMS, n_scored=ITEMS, n_correct=700, errors={}
                )
            },
        )
        reference = record.evaluation.model_copy(
            update={
                "mechanism": "curated",
                "evalchemy": None,
                "curated": CuratedRef(
                    datasets=("fixture",),
                    settings=CuratedSettings(),
                    selection=ResolvedEvaluationSelection(
                        benchmark="gsm8k", protocol="harness", num_fewshot=shots, prompt_format="completion"
                    ),
                ),
            }
        )
        native.append(record.model_copy(update={"evaluation": reference}))
    records = historical + native
    comparison = build_comparison(records, panel_request(), ("old", "new"))
    rows = {row["benchmark"]: row for row in comparison["rows"]}
    for shots in (0, 5):
        row = rows[f"gsm8k [harness; {shots}-shot; completion]"]
        assert row["cells"]["old"]["value"] == 0.6
        assert row["cells"]["new"]["value"] == 0.7
        assert row["cells"]["new"]["num_fewshot"] == shots
    assert len(rows) == 2
    metadata = build_meta(records)
    family = next(entry for entry in metadata["families"] if entry["family"] == "gsm8k")
    assert set(family["variants"]) == set(rows)
    selected = "gsm8k [harness; 0-shot; completion]"
    request = panel_request(benchmarks=(selected,), cohort="historical")
    panel = build_panel(records, request)
    assert panel["rows"][0]["cells"][selected]["value"] == 0.6
    assert panel["rows"][0]["missing"] == {}
    assert panel["families"] == [{"family": "gsm8k", "variants": [selected], "default": selected}]
    comparison = build_comparison(records, request, ("old",))
    assert comparison["rows"][0]["benchmark"] == selected
    detail = build_model_detail(records, "old", panel_request())
    assert detail is not None
    assert set(detail["history"]) == set(rows)
    store = MemoryRecordStore()
    store.refresh(records)
    for model in ("old", "new"):
        points = store.history(model, selected, panel_request())
        assert [point["run_id"] for point in points] == [rows[selected]["cells"][model]["run_id"]]


def test_historical_harbor_and_curated_agent_scores_share_a_family_and_the_reward_metric():
    dataset = "hf://DCAgent2/terminal_bench_2"
    reward = BenchmarkMetricRef(
        name="reward", source_name="mean_reward", kind=MetricKind.CONTINUOUS, higher_is_better=True
    )
    coverage = TaskCoverage(n_benchmark=89, n_attempted=89, n_scored=89)
    harbor = _record("a", "tb2", None, "2026-01-01T00:00:00+00:00", 0.3)
    harbor = harbor.model_copy(
        update={
            "evaluation": EvalRef(
                name="tb2",
                mechanism="harbor",
                tasks=(
                    EvalTaskRef(
                        name=dataset,
                        num_fewshot=None,
                        benchmark=BenchmarkMetadataRef(
                            schema_version=1,
                            task=dataset,
                            primary_metric="reward",
                            metric_kind=MetricKind.CONTINUOUS,
                            metrics=(reward,),
                            n_benchmark=89,
                            n_attempted=89,
                        ),
                    ),
                ),
                harbor=HarborRef(dataset=dataset, version="main", agent="terminus-2", env="daytona"),
            ),
            "metrics": {dataset: {"mean_reward": 0.3, "solved": 27.0, "total": 89.0}},
            "canonical_metrics": {dataset: {"reward": 0.3, "reward_stderr": 0.05}},
            "coverage": {dataset: coverage},
        }
    )
    summary = {"reward": 0.4, "reward_stderr": 0.05, "solved": 0.4, "solved_stderr": 0.05}
    curated = _record("b", "terminal-bench-2.0", None, "2026-02-01T00:00:00+00:00", 0.4)
    curated = curated.model_copy(
        update={
            "evaluation": EvalRef(
                name="terminal-bench-2.0",
                mechanism="curated",
                family="terminal-bench-2.0",
                tasks=(
                    EvalTaskRef(
                        name="terminal-bench-2.0",
                        num_fewshot=None,
                        benchmark=BenchmarkMetadataRef(
                            schema_version=1,
                            task="terminal-bench-2.0",
                            primary_metric="reward",
                            metric_kind=MetricKind.CONTINUOUS,
                            metrics=(
                                reward.model_copy(update={"source_name": "reward"}),
                                BenchmarkMetricRef(
                                    name="solved", source_name="solved", kind=MetricKind.BINARY, higher_is_better=True
                                ),
                            ),
                            n_benchmark=89,
                            n_attempted=89,
                        ),
                    ),
                ),
                curated=CuratedRef(
                    datasets=("terminal-bench-2.0@1",),
                    settings=CuratedSettings(task_machine=TaskMachineSettings()),
                    selection=ResolvedEvaluationSelection(benchmark="terminal-bench-2.0", protocol="terminus-2"),
                    agent=CuratedAgentRef(
                        harness="terminus-2", revision="1", max_input_tokens=32768, max_output_tokens=8192
                    ),
                ),
            ),
            "metrics": {"terminal-bench-2.0": summary},
            "canonical_metrics": {"terminal-bench-2.0": summary},
            "coverage": {"terminal-bench-2.0": coverage},
        }
    )
    records = [harbor, curated]
    column = "terminal-bench-2.0 [terminus-2]"

    assert build_meta(records)["families"] == [{"family": "terminal-bench-2.0", "variants": ["tb2", column]}]
    panel = build_panel(records, panel_request())
    cells = {name: cell for row in panel["rows"] for name, cell in row["cells"].items()}
    assert {name: (cell["metric"], cell["value"]) for name, cell in cells.items()} == {
        "tb2": ("reward", 0.3),
        column: ("reward", 0.4),
    }


RELEASE_COMMIT = "c" * 40
RELEASE_RUNTIME = "taskspec:test-rev"


def _curated_policy_run(
    model: str,
    eval_name: str,
    version: str,
    value: float,
    *,
    commit: str = RELEASE_COMMIT,
    git_dirty: bool = False,
    source_limit: int | None = None,
    served_window: int | None = 73_728,
    n_undecided: int = 0,
    step_status: str | None = STATUS_SUCCESS,
) -> EvalRunRecord:
    base = _record(model, eval_name, version, "2026-11-28T00:00:00+00:00", value)
    run_id = base.run_id
    curated = CuratedRef(
        datasets=(f"{eval_name}@1",),
        settings=CuratedSettings(source_limit=source_limit),
        selection=ResolvedEvaluationSelection(benchmark=eval_name, protocol="default"),
    )
    model_cfg = _model_config(name=model, location=f"org/{model}", revision="a" * 40, max_model_len=73_728)
    return base.model_copy(
        update={
            "model": base.model.model_copy(update={"config": model_cfg, "source_config": model_cfg}),
            "results_path": f"s3://records/{run_id}/results",
            "step_status": step_status,
            "serving": ServingParams(max_model_len=served_window, effective=served_window is not None),
            "evaluation": base.evaluation.model_copy(
                update={"mechanism": "curated", "evalchemy": None, "curated": curated}
            ),
            "coverage": {
                eval_name: TaskCoverage(n_benchmark=ITEMS, n_attempted=ITEMS, n_scored=ITEMS, n_undecided=n_undecided)
            },
            "provenance": Provenance(
                git_sha=commit, git_dirty=git_dirty, eval_runtime=RELEASE_RUNTIME, launch_host="host"
            ),
        }
    )


def _eval_spec(record: EvalRunRecord) -> PolicyEvalSpec:
    fmt_spec = PolicyFormatSpec(identity=strip_agent_budgets(evaluation_identity(record.evaluation)))
    return PolicyEvalSpec(
        eval_runtime=RELEASE_RUNTIME,
        formats={PromptFormat.CHAT.value: fmt_spec, PromptFormat.COMPLETION.value: fmt_spec},
    )


def _pin(
    record: EvalRunRecord,
    *,
    records_prefix: str = "s3://records",
    record_sha256: str = "0" * 64,
    carried_from: str | None = None,
) -> ReleasedRun:
    return ReleasedRun(
        model=record.model.name,
        evaluation=record.evaluation.name,
        run_id=record.run_id,
        records_prefix=records_prefix,
        inputs_digest="1" * 32,
        commit=record.provenance.git_sha,
        record_sha256=record_sha256,
        archive_version="1",
        carried_from=carried_from,
    )


def _origins(
    *records: EvalRunRecord,
    records_prefix: str = "s3://records",
    record_sha256: str = "0" * 64,
) -> dict[str, RecordOrigin]:
    return {
        record.run_id: RecordOrigin(records_prefix=records_prefix, record_sha256=record_sha256) for record in records
    }


def test_released_cohort_admits_pinned_runs_and_verifies_post_release_checkpoints_directly():
    version = "marin-2026-12-01"
    pinned = _curated_policy_run("baseline", "mmlu", version, 0.5)
    checkpoint = _curated_policy_run("checkpoint", "mmlu", version, 0.6)
    smoke = _curated_policy_run("smoke", "mmlu", version, 0.7, source_limit=20)
    elsewhere = _curated_policy_run("elsewhere", "mmlu", version, 0.8, commit="d" * 40)
    dirty = _curated_policy_run("dirty", "mmlu", version, 0.9, git_dirty=True)
    undecided = _curated_policy_run("undecided", "mmlu", version, 0.4, n_undecided=5)
    unpinned_baseline = _curated_policy_run("baseline", "mmlu", version, 0.95).model_copy(
        update={"run_id": "baseline-rerun-a2", "results_path": "s3://records/baseline-rerun-a2/results"}
    )

    release = PolicyRelease(
        version=version,
        commit=RELEASE_COMMIT,
        baselines=("baseline",),
        evaluations={"mmlu": _eval_spec(checkpoint)},
        runs=(_pin(pinned),),
    )
    records = [pinned, checkpoint, smoke, elsewhere, dirty, undecided, unpinned_baseline]
    store = MemoryRecordStore()
    store.refresh(
        records,
        ReleaseAdmission(releases={version: release}, origins=_origins(*records)),
    )
    panel = store.panel(panel_request(cohort=version), None, include_archived=True)

    assert {row["model"]: row["cells"]["mmlu [default]"]["value"] for row in panel["rows"]} == {
        "baseline": 0.5,
        "checkpoint": 0.6,
    }
    reasons = {item["run_id"]: item["reasons"] for item in panel["policy_rejections"]}
    assert reasons.keys() == {smoke.run_id, elsewhere.run_id, dirty.run_id, undecided.run_id, unpinned_baseline.run_id}
    assert all(reasons.values())
    assert version in store.meta()["verified_cohorts"]

    # Curated panel filter keeps rejections keyed by comparison column ("mmlu [default]").
    filtered = store.panel(panel_request(cohort=version, benchmarks=("mmlu [default]",)), None, include_archived=True)
    assert {item["run_id"] for item in filtered["policy_rejections"]} == reasons.keys()
    assert {item["benchmark"] for item in filtered["policy_rejections"]} == {"mmlu [default]"}

    # Archived-model filtering preserves release admission on the derived ScoredRecords view.
    store.set_model_archived("checkpoint", True, "test")
    without_checkpoint = store.panel(panel_request(cohort=version), None, include_archived=False)
    assert {row["model"]: row["cells"]["mmlu [default]"]["value"] for row in without_checkpoint["rows"]} == {
        "baseline": 0.5
    }
    assert store.comparison_models(panel_request(cohort=version))["models"] == ["baseline", "checkpoint"]
    compared = store.comparison(panel_request(cohort=version), ("baseline", "checkpoint"))
    assert compared["models"] == ["baseline", "checkpoint"]
    detail = store.model_detail("baseline", panel_request(cohort=version))
    assert detail is not None
    pinned_run = next(run for run in detail["runs"] if run["run_id"] == pinned.run_id)
    assert pinned_run["headline"]["value"] == 0.5
    raw_history = store.history("baseline", "mmlu", panel_request(cohort=version))
    assert [(point["run_id"], point["value"]) for point in raw_history] == [(pinned.run_id, 0.5)]

    # Launch member headlines and /runs/{run_id} serve the record's own metrics without overwriting them.
    config = evaldash_app.EvaldashConfig.from_env({"EVALDASH_STORE": "local", "RECORDS_PREFIXES": " "})
    api = evaldash_app.build_api(store, evaldash_app.NullClusterGateway(), config)
    with TestClient(api.app) as client:
        run_detail = client.get(f"/runs/{pinned.run_id}").json()
    assert run_detail["headline"]["value"] == 0.5
    assert run_detail["metrics"] == pinned.metrics
    launches = store.launches_with_members(evaldash_app.CatalogFilters(), limit=20)
    member = next(m for launch in launches for m in launch["evals"] if m["run_id"] == pinned.run_id)
    assert member["headline"] is not None
    assert member["headline"]["value"] == 0.5

    # A pin only admits the record when both records_prefix and record_sha256 match.
    for mismatched_origin in (
        RecordOrigin(records_prefix="s3://other-prefix", record_sha256="0" * 64),
        RecordOrigin(records_prefix="s3://records", record_sha256="f" * 64),
    ):
        mismatched = ReleaseAdmission(releases={version: release}, origins={pinned.run_id: mismatched_origin})
        assert mismatched.pinned_runs(version) == {}
        assert mismatched.violations(pinned)
        assert mismatched.cohort_record(pinned, version) is None


def test_patch_cohort_overlays_carried_runs_without_mutating_base_cohort():
    base, patch = "marin-2026-12-01", "marin-2026-12-08"
    carried = _curated_policy_run("baseline", "mmlu", base, 0.5)
    rerun = _curated_policy_run("baseline", "gsm8k", patch, 0.7, commit="e" * 40)
    admission = ReleaseAdmission(
        releases={
            base: PolicyRelease(
                version=base,
                commit=RELEASE_COMMIT,
                baselines=("baseline",),
                evaluations={"mmlu": _eval_spec(carried)},
                runs=(_pin(carried),),
            ),
            patch: PolicyRelease(
                version=patch,
                commit="e" * 40,
                base=base,
                baselines=("baseline",),
                evaluations={"mmlu": _eval_spec(carried), "gsm8k": _eval_spec(rerun)},
                runs=(_pin(carried, carried_from=base), _pin(rerun)),
            ),
        },
        origins=_origins(carried, rerun),
    )
    store = MemoryRecordStore()
    store.refresh([carried, rerun], admission)

    patched = store.panel(panel_request(cohort=patch), None, include_archived=True)
    assert set(patched["rows"][0]["cells"]) == {"mmlu [default]", "gsm8k [default]"}
    original = store.panel(panel_request(cohort=base), None, include_archived=True)
    assert set(original["rows"][0]["cells"]) == {"mmlu [default]"}

    # Model detail lists both base and patch cohorts even when a baseline only has carried runs in the patch.
    only_carried_patch = "marin-2026-12-15"
    carried_only_admission = ReleaseAdmission(
        releases={
            base: admission.releases[base],
            only_carried_patch: PolicyRelease(
                version=only_carried_patch,
                commit="f" * 40,
                base=base,
                baselines=("baseline",),
                evaluations={"mmlu": _eval_spec(carried)},
                runs=(_pin(carried, carried_from=base),),
            ),
        },
        origins=_origins(carried),
    )
    store.refresh([carried], carried_only_admission)
    detail = store.model_detail("baseline", panel_request(cohort=only_carried_patch))
    assert detail is not None
    assert {cohort["version"] for cohort in detail["cohorts"]} == {base, only_carried_patch}
    assert detail["runs"][0]["version"] == only_carried_patch
    assert detail["runs"][0]["headline"]["value"] == 0.5
    carried_history = store.history("baseline", "mmlu", panel_request(cohort=only_carried_patch))
    assert [(point["version"], point["value"]) for point in carried_history] == [(only_carried_patch, 0.5)]
    catalog_page = store.catalog_models("", only_carried_patch, include_archived=True, offset=0, limit=24)
    assert [row["model"] for row in catalog_page.rows] == ["baseline"]


def test_unreleased_policy_run_keeps_headlines_consistently_across_views():
    version = "marin-2026-12-99"
    policy_run_id = f"policy-{version}-candidate-mmlu-{'1' * 32}-{'a' * 12}-a1"
    unreleased = _curated_policy_run("candidate", "mmlu", version, 0.65).model_copy(
        update={"run_id": policy_run_id, "results_path": f"s3://records/{policy_run_id}/results"}
    )
    store = MemoryRecordStore()
    store.refresh([unreleased])

    panel = store.panel(panel_request(cohort=version), None, include_archived=True)
    assert panel["rows"][0]["cells"]["mmlu [default]"]["value"] == 0.65

    detail = store.model_detail("candidate", panel_request(cohort=version))
    assert detail is not None
    assert detail["runs"][0]["headline"]["value"] == 0.65

    launches = store.launches_with_members(evaldash_app.CatalogFilters(), limit=20)
    launch_headline = launches[0]["evals"][0]["headline"]
    assert launch_headline is not None
    assert launch_headline["value"] == 0.65

    config = evaldash_app.EvaldashConfig.from_env({"EVALDASH_STORE": "local", "RECORDS_PREFIXES": " "})
    api = evaldash_app.build_api(store, evaldash_app.NullClusterGateway(), config)
    with TestClient(api.app) as client:
        run_detail = client.get(f"/runs/{unreleased.run_id}").json()
    assert run_detail["headline"]["value"] == 0.65
    assert run_detail["policy_violations"] == []
