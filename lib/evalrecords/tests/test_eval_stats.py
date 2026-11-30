# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The eval statistics engine: intervals under attrition, panel aggregates, and result selection."""

import math
import random
import statistics
from dataclasses import replace

import pytest
from evalrecords.eval_measurements import (
    declared_metric_rows,
    measurement_from_record,
    task_item_count,
    undeclared_metric_rows,
)
from evalrecords.eval_stats import (
    AggregationProtocol,
    CohortMode,
    Completeness,
    Coverage,
    IntervalKind,
    ItemAttempts,
    Measurement,
    MissingPolicy,
    ResultFlag,
    SelectionRequest,
    difference_interval,
    imbens_manski_critical,
    measurement_interval,
    normal_cdf,
    paired_difference_interval,
    panel_aggregate,
    select,
    wilson_interval,
)
from evalrecords.records import (
    BenchmarkMetadataRef,
    BenchmarkMetricRef,
    EvalchemyRef,
    EvalRef,
    EvalRunRecord,
    EvalTaskRef,
    HarborRef,
    HardwareRef,
    MetricKind,
    ModelRef,
    Provenance,
    RunStatus,
    TaskCoverage,
)


def test_task_item_count_rejects_fractional_counts():
    assert task_item_count({"total_examples": 3.5}) is None


def test_task_item_count_uses_scored_count_before_attempted_total():
    assert task_item_count({"total_examples": 3, "scored_count": 2}) == 2


def _measurement(
    *,
    benchmark: str = "gsm8k",
    n_correct: int = 60,
    n_scored: int = 100,
    n_attempted: int | None = 100,
    model: str = "m",
    created_at: str = "2026-01-01T00:00:00+00:00",
    version: str | None = None,
    status: RunStatus = RunStatus.SUCCEEDED,
    run_id: str = "run",
    flags: frozenset[ResultFlag] = frozenset(),
    metric: str = "exact_match,flexible-extract",
    kind: MetricKind = MetricKind.BINARY,
    declared: bool = False,
    protocol_metric: str | None = None,
    protocol_kind: MetricKind | None = None,
    n_benchmark: int | None = None,
    item_cap: int | None = None,
) -> Measurement:
    return Measurement(
        benchmark=benchmark,
        metric=metric,
        kind=kind,
        value=n_correct / n_scored,
        coverage=Coverage(n_scored=n_scored, n_benchmark=n_benchmark, n_attempted=n_attempted),
        n_correct=n_correct,
        run_id=run_id,
        created_at=created_at,
        version=version,
        model=model,
        status=status,
        flags=flags,
        declared=declared,
        protocol_metric=protocol_metric or (metric.split(",", 1)[0] if declared else None),
        protocol_kind=protocol_kind or (kind if declared else None),
        item_cap=item_cap,
    )


# --------------------------------------------------------------------------------------------------
# Intervals
# --------------------------------------------------------------------------------------------------


def test_wilson_interval_is_not_degenerate_when_nothing_was_solved():
    """A model that solves none of 8 agentic trials is not known to score exactly 0.

    The normal approximation gives zero width here, which is why the engine does not use it.
    """
    interval = wilson_interval(0, 8)

    assert interval.low == 0.0
    assert interval.high == pytest.approx(0.324, abs=0.001)


def test_wilson_interval_is_not_degenerate_when_everything_was_solved():
    interval = wilson_interval(8, 8)

    assert interval.low == pytest.approx(0.676, abs=0.001)
    assert interval.high == 1.0


def test_wilson_interval_matches_the_textbook_value():
    """A hand-checkable case: 60 of 100 at the 95% two-sided quantile."""
    interval = wilson_interval(60, 100)

    assert interval.low == pytest.approx(0.5020, abs=0.0005)
    assert interval.high == pytest.approx(0.6906, abs=0.0005)


def test_imbens_manski_critical_value_spans_the_two_limits():
    """The critical value is the two-sided quantile with nothing missing and falls toward the
    one-sided quantile as the unidentified region dominates the sampling error."""
    assert imbens_manski_critical(0.0, 0.05) == pytest.approx(1.96, abs=0.001)
    assert imbens_manski_critical(1.0, 1e-6) == pytest.approx(1.645, abs=0.001)
    assert 1.645 < imbens_manski_critical(0.05, 0.03) < 1.96


@pytest.mark.parametrize("alpha", [0.05, 0.10, 0.01])
def test_imbens_manski_critical_value_solves_its_defining_equation(alpha):
    delta, sigma = 0.077, 0.032
    critical = imbens_manski_critical(delta, sigma, alpha)

    coverage = normal_cdf(critical + delta / sigma) - normal_cdf(-critical)

    assert coverage == pytest.approx(1 - alpha, abs=1e-6)


def test_partial_coverage_widens_the_interval_by_at_least_the_missing_fraction():
    """Admitting a run that graded 92.5% of its trials costs at least 7.5 points of interval width,
    however many trials it ran -- the ungraded trials could have gone either way."""
    partial = _measurement(n_correct=120, n_scored=222, n_attempted=240)

    interval = measurement_interval(partial)

    assert interval.kind is IntervalKind.IDENTIFIED
    assert interval.width >= 1 - 222 / 240
    assert interval.low < 120 / 240 < interval.high


def test_complete_coverage_reduces_to_the_wilson_interval():
    complete = _measurement(n_correct=60, n_scored=100, n_attempted=100)

    interval = measurement_interval(complete)
    wilson = wilson_interval(60, 100)

    assert interval.kind is IntervalKind.IDENTIFIED
    assert (interval.low, interval.high) == pytest.approx((wilson.low, wilson.high))


def test_unreported_coverage_is_labelled_rather_than_assumed_complete():
    """A record that does not say how many items were attempted cannot claim it graded them all."""
    unknown = _measurement(n_correct=60, n_scored=100, n_attempted=None)

    interval = measurement_interval(unknown)

    assert interval.kind is IntervalKind.SAMPLING_ONLY
    assert interval.width == pytest.approx(wilson_interval(60, 100).width)


def test_ranking_uses_the_lower_bound_so_attrition_cannot_buy_rank():
    """Two runs with the same complete-case rate rank by how much of the panel they actually graded.

    Ranking on ``k / n_scored`` would tie them, which rewards losing the hardest items.
    """
    complete = _measurement(n_correct=60, n_scored=100, n_attempted=100)
    partial = _measurement(n_correct=60, n_scored=100, n_attempted=125)

    assert complete.value == partial.value
    assert measurement_interval(complete).low > measurement_interval(partial).low


def test_continuous_metric_uses_the_recorded_standard_error():
    measurement = Measurement(
        benchmark="tb2",
        metric="mean_reward",
        kind=MetricKind.CONTINUOUS,
        value=0.4,
        coverage=Coverage(n_scored=50, n_attempted=50),
        recorded_stderr=0.05,
    )

    interval = measurement_interval(measurement)

    assert interval.low == pytest.approx(0.4 - 1.96 * 0.05, abs=1e-3)
    assert interval.high == pytest.approx(0.4 + 1.96 * 0.05, abs=1e-3)


# --------------------------------------------------------------------------------------------------
# Differences
# --------------------------------------------------------------------------------------------------


def test_difference_interval_separates_two_complete_runs():
    better = _measurement(n_correct=132, n_scored=240, n_attempted=240, model="a")
    worse = _measurement(n_correct=108, n_scored=240, n_attempted=240, model="b")

    difference = difference_interval(better, worse)

    assert difference.low > 0.0


def test_attrition_at_the_gate_makes_the_same_ordering_unidentified():
    """The ordering above survives only while both runs are near-complete. At the 90% gate the
    unidentified width alone is 0.2, so a 10-point gap cannot be resolved."""
    better = _measurement(n_correct=122, n_scored=221, n_attempted=240, model="a")
    worse = _measurement(n_correct=99, n_scored=221, n_attempted=240, model="b")

    difference = difference_interval(better, worse)

    assert difference.low < 0.0 < difference.high


def test_difference_widening_is_asymmetric_in_which_run_lost_items():
    """The opposing run's ungraded items drive your lower bound, so losing items on one side is not
    the same as losing them on the other."""
    complete_a = _measurement(n_correct=120, n_scored=200, n_attempted=200, model="a")
    complete_b = _measurement(n_correct=100, n_scored=200, n_attempted=200, model="b")
    partial_a = _measurement(n_correct=120, n_scored=200, n_attempted=220, model="a")
    partial_b = _measurement(n_correct=100, n_scored=200, n_attempted=220, model="b")

    a_lost = difference_interval(partial_a, complete_b)
    b_lost = difference_interval(complete_a, partial_b)

    assert a_lost.high > difference_interval(complete_a, complete_b).high
    assert b_lost.low < difference_interval(complete_a, complete_b).low
    assert (a_lost.low, a_lost.high) != (b_lost.low, b_lost.high)


def test_difference_requires_one_metric_protocol():
    with pytest.raises(ValueError, match="different metrics"):
        difference_interval(_measurement(metric="acc"), _measurement(metric="f1", kind=MetricKind.CONTINUOUS))


def test_difference_accepts_legacy_filters_and_interval_kinds_for_one_metric():
    binary = _measurement(metric="exact_match,flexible-extract")
    continuous = _measurement(metric="exact_match,none", kind=MetricKind.CONTINUOUS, n_correct=50)

    interval = difference_interval(binary, continuous)

    assert interval.low == pytest.approx(-0.409513)
    assert interval.high == pytest.approx(0.608142)


def _single_attempts(scores: list[float]) -> dict[str, ItemAttempts]:
    return {f"item-{index}": ItemAttempts((score,), 1) for index, score in enumerate(scores)}


def test_paired_difference_interval_matches_the_hand_computation():
    """Differences 0.4, 0.2, 0.0, 0.2, 0.2: mean 0.2, sample variance 0.08 / 4 = 0.02, standard error
    sqrt(0.02 / 5) = 0.063246, half-width 1.959964 * 0.063246 = 0.123959."""
    a = {"mmlu-pro": _single_attempts([0.9, 0.7, 0.5, 0.6, 0.4])}
    b = {"mmlu-pro": _single_attempts([0.5, 0.5, 0.5, 0.4, 0.2])}

    interval = paired_difference_interval(a, b)

    assert interval.low == pytest.approx(0.076041, abs=1e-6)
    assert interval.high == pytest.approx(0.323959, abs=1e-6)


def test_paired_difference_interval_takes_its_quantile_from_alpha():
    """The hand computation's differences at 90%: half-width 1.644854 * 0.063246 = 0.104030."""
    a = {"mmlu-pro": _single_attempts([0.9, 0.7, 0.5, 0.6, 0.4])}
    b = {"mmlu-pro": _single_attempts([0.5, 0.5, 0.5, 0.4, 0.2])}

    interval = paired_difference_interval(a, b, alpha=0.10)

    assert interval.low == pytest.approx(0.095970, abs=1e-6)
    assert interval.high == pytest.approx(0.304030, abs=1e-6)


def test_paired_difference_resolves_an_offset_that_the_unpaired_interval_cannot():
    """Item difficulty dominates both runs' variance and cancels in the per-item differences. The
    differences alternate 0.12 and 0.08: mean 0.1, sample variance 8 * 0.02^2 / 7 = 0.000457, standard
    error sqrt(0.000457 / 8) = 0.007559, half-width 1.959964 * 0.007559 = 0.014816."""
    scores_b = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    scores_a = [score + (0.12 if index % 2 == 0 else 0.08) for index, score in enumerate(scores_b)]

    paired = paired_difference_interval({"mrcr": _single_attempts(scores_a)}, {"mrcr": _single_attempts(scores_b)})
    unpaired = difference_interval(
        *(
            Measurement(
                benchmark="mrcr",
                metric="reward",
                kind=MetricKind.CONTINUOUS,
                value=statistics.fmean(scores),
                coverage=Coverage(n_scored=len(scores), n_attempted=len(scores)),
                recorded_stderr=statistics.stdev(scores) / math.sqrt(len(scores)),
            )
            for scores in (scores_a, scores_b)
        )
    )

    assert paired.low == pytest.approx(0.085184, abs=1e-6)
    assert paired.high == pytest.approx(0.114816, abs=1e-6)
    assert unpaired.low < 0.0 < unpaired.high


def test_paired_difference_counts_repeated_attempts_of_one_task_as_one_item():
    """Ten attempts of one task enter as their mean, 0.7 against 0.3, so the differences are 0.4, -0.1,
    0.1, -0.1 with mean 0.075; pooling the attempts as items would give 3.9 / 13 = 0.3."""
    repeated_a = ItemAttempts((1.0,) * 7 + (0.0,) * 3, 10)
    repeated_b = ItemAttempts((1.0,) * 3 + (0.0,) * 7, 10)
    singles_a = _single_attempts([0.5, 0.6, 0.2])
    singles_b = _single_attempts([0.6, 0.5, 0.3])

    clustered = paired_difference_interval(
        {"aime24": {"aime/1": repeated_a, **singles_a}}, {"aime24": {"aime/1": repeated_b, **singles_b}}
    )
    means = paired_difference_interval(
        {"aime24": {"aime/1": ItemAttempts((0.7,), 1), **singles_a}},
        {"aime24": {"aime/1": ItemAttempts((0.3,), 1), **singles_b}},
    )

    assert (clustered.low + clustered.high) / 2 == pytest.approx(0.075)
    assert (clustered.low, clustered.high) == pytest.approx((means.low, means.high))


def test_paired_difference_bounds_an_item_one_run_did_not_grade():
    """Four items differ by 0.2; b did not grade the fifth, which a scored 0.6, so its difference lies
    in [-0.4, 0.6]. The bounds' means are 0.08 and 0.28 with standard errors 0.12 and 0.08, and the
    critical value is Imbens-Manski for the unidentified width 1/5."""
    a = {"gpqa": _single_attempts([0.6, 0.7, 0.5, 0.4, 0.6])}
    b = {"gpqa": {**_single_attempts([0.4, 0.5, 0.3, 0.2]), "item-4": ItemAttempts((), 1)}}

    interval = paired_difference_interval(a, b)
    critical = imbens_manski_critical(0.2, 0.12)

    assert 1.645 < critical < 1.96
    assert interval.low == pytest.approx(0.08 - critical * 0.12)
    assert interval.high == pytest.approx(0.28 + critical * 0.08)
    partial = ItemAttempts((1.0, 0.0), 3).bounds
    assert (partial.low, partial.high) == pytest.approx((1 / 3, 2 / 3))


def test_paired_difference_weights_benchmarks_equally_and_stratifies_the_variance():
    """Four aime24 items differ by 0.2 and ten gsm8k items by 0.0. The equal-weight difference is 0.1;
    pooling the 14 items would give 0.8 / 14. Neither benchmark varies within itself."""
    a = {"aime24": _single_attempts([0.5] * 4), "gsm8k": _single_attempts([0.9] * 10)}
    b = {"aime24": _single_attempts([0.3] * 4), "gsm8k": _single_attempts([0.9] * 10)}

    interval = paired_difference_interval(a, b)

    assert interval.low == pytest.approx(0.1)
    assert interval.high == pytest.approx(0.1)


def test_paired_difference_refuses_runs_of_different_items():
    with pytest.raises(ValueError, match="different items"):
        paired_difference_interval({"gsm8k": _single_attempts([0.5, 0.6])}, {"gsm8k": _single_attempts([0.5, 0.6, 0.7])})


def test_paired_difference_covers_the_true_difference_at_the_nominal_rate():
    """Four benchmarks of ten items with ten attempts each. An item's pass rate is uniform on
    [0.05, 0.9] in b and 0.05 higher in a, so the runs share item difficulty and differ by exactly 0.05.
    Over 400 seeded panels the coverage standard error is sqrt(0.95 * 0.05 / 400) = 0.011; treating the
    runs as independent covers every panel here."""
    generator = random.Random(0)
    covered = 0
    for _ in range(400):
        a, b = {}, {}
        for benchmark in ("aime24", "gpqa", "gsm8k", "mmlu-pro"):
            rates = [generator.uniform(0.05, 0.9) for _ in range(10)]
            a[benchmark], b[benchmark] = (
                {
                    f"item-{index}": ItemAttempts(tuple(float(generator.random() < rate + shift) for _ in range(10)), 10)
                    for index, rate in enumerate(rates)
                }
                for shift in (0.05, 0.0)
            )
        interval = paired_difference_interval(a, b)
        covered += interval.low <= 0.05 <= interval.high

    assert covered / 400 == pytest.approx(0.95, abs=0.03)


# --------------------------------------------------------------------------------------------------
# Panel aggregation
# --------------------------------------------------------------------------------------------------


def test_aggregate_requires_a_complete_panel_by_default():
    """A mean over whichever benchmarks a model happens to have run has no definition, so the
    default protocol declines to produce one."""
    cells = {"gsm8k": _measurement(benchmark="gsm8k")}
    protocol = AggregationProtocol(panel=("gsm8k", "mmlu"))

    assert panel_aggregate(cells, protocol) is None


def test_bounded_aggregate_widens_by_one_panel_share_per_missing_benchmark():
    cells = {"gsm8k": _measurement(benchmark="gsm8k", n_correct=100, n_scored=100, n_attempted=100)}
    protocol = AggregationProtocol(panel=("gsm8k", "mmlu"), missing=MissingPolicy.BOUND)

    aggregate = panel_aggregate(cells, protocol)

    assert aggregate is not None
    assert aggregate.covered == 1
    assert aggregate.high - aggregate.low >= 0.5


def test_aggregate_over_a_complete_panel_combines_sampling_error_across_benchmarks():
    cells = {
        "gsm8k": _measurement(benchmark="gsm8k", n_correct=60, n_scored=100, n_attempted=100),
        "mmlu": _measurement(benchmark="mmlu", n_correct=40, n_scored=100, n_attempted=100),
    }
    protocol = AggregationProtocol(panel=("gsm8k", "mmlu"))

    aggregate = panel_aggregate(cells, protocol)

    assert aggregate is not None
    assert aggregate.value == pytest.approx(0.5)
    assert aggregate.covered == 2
    # Independent item sets: the mean's standard error is sqrt(sum(w^2 se^2)), so the aggregate is
    # tighter than either cell's own interval.
    single = measurement_interval(cells["gsm8k"])
    assert aggregate.high - aggregate.low < single.width


def test_aggregate_of_unreported_coverage_is_labelled_sampling_only():
    cells = {
        "gsm8k": _measurement(benchmark="gsm8k", n_attempted=None),
        "mmlu": _measurement(benchmark="mmlu", n_attempted=None),
    }

    aggregate = panel_aggregate(cells, AggregationProtocol(panel=("gsm8k", "mmlu")))

    assert aggregate is not None
    assert aggregate.kind is IntervalKind.SAMPLING_ONLY


def test_aggregate_carries_the_protocol_that_defines_it():
    """No surface can render an aggregate without the panel and policy behind it."""
    cells = {"gsm8k": _measurement(benchmark="gsm8k")}
    protocol = AggregationProtocol(panel=("gsm8k",))

    aggregate = panel_aggregate(cells, protocol)

    assert aggregate is not None
    assert aggregate.protocol == protocol
    assert aggregate.metrics == ("exact_match,flexible-extract",)


# --------------------------------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------------------------------


def test_selection_takes_the_newest_result_per_benchmark_across_cohorts():
    """A newer cohort that re-ran only part of a model's benchmark set does not hide the older
    results that are still the newest available for their own benchmark."""
    measurements = [
        _measurement(benchmark="mmlu", version="v1", created_at="2026-01-01T00:00:00+00:00", n_correct=50),
        _measurement(benchmark="mmlu", version="v2", created_at="2026-02-01T00:00:00+00:00", n_correct=70),
        _measurement(benchmark="gsm8k", version="v1", created_at="2026-01-01T00:00:00+00:00", n_correct=30),
    ]

    selection = select(measurements, SelectionRequest())

    assert selection.cells["m"]["mmlu"].value == pytest.approx(0.70)
    assert selection.cells["m"]["gsm8k"].value == pytest.approx(0.30)


def test_single_cohort_selection_keeps_only_that_cohort():
    measurements = [
        _measurement(benchmark="mmlu", version="v1", created_at="2026-01-01T00:00:00+00:00"),
        _measurement(benchmark="gsm8k", version="v2", created_at="2026-02-01T00:00:00+00:00"),
    ]

    selection = select(
        measurements,
        SelectionRequest(cohort=CohortMode.SINGLE_COHORT, cohort_version="v2"),
    )

    assert set(selection.cells["m"]) == {"gsm8k"}
    assert [rejection.reason for rejection in selection.rejections] == ["cohort v1"]


def test_selection_rejects_below_gate_coverage_and_says_why():
    measurements = [_measurement(n_scored=80, n_attempted=100, run_id="thin")]

    selection = select(measurements, SelectionRequest())

    assert selection.cells == {}
    (rejection,) = selection.rejections
    assert rejection.run_id == "thin"
    assert "coverage 0.800" in rejection.reason


def test_selection_rejects_a_cap_that_covers_too_little_of_the_benchmark():
    capped = _measurement(n_benchmark=1000, n_attempted=100, n_scored=100, item_cap=100)

    selection = select([capped], SelectionRequest(min_coverage=0, min_benchmark_coverage=0.9))

    assert selection.cells == {}
    assert selection.rejections[0].reason == "benchmark coverage 0.100 below 0.90"


def test_zero_benchmark_gate_admits_known_caps_but_never_unknown_caps():
    known = _measurement(run_id="known", n_benchmark=1000, n_attempted=100, n_scored=100, item_cap=100)
    unknown = _measurement(run_id="unknown", n_attempted=100, n_scored=100, item_cap=100)

    selection = select([known, unknown], SelectionRequest(min_benchmark_coverage=0))

    assert selection.cells["m"]["gsm8k"].run_id == "known"
    assert selection.rejections[0].reason == "capped run with unreported benchmark size"


def test_newest_declared_protocol_excludes_legacy_metrics_for_the_column():
    legacy = _measurement(
        benchmark="drop",
        run_id="legacy",
        metric="exact_match,none",
        created_at="2026-01-01T00:00:00+00:00",
    )
    declared = _measurement(
        benchmark="drop",
        run_id="declared",
        metric="f1,none",
        kind=MetricKind.CONTINUOUS,
        declared=True,
        created_at="2026-02-01T00:00:00+00:00",
    )

    selection = select([legacy, declared], SelectionRequest())

    assert selection.cells["m"]["drop"].run_id == "declared"
    assert {rejection.run_id for rejection in selection.rejections} == {"legacy"}


@pytest.mark.parametrize(
    "identity,shots,metric,kind,admitted",
    [
        (None, 5, "accuracy", MetricKind.BINARY, True),
        (None, None, "accuracy", MetricKind.BINARY, True),
        (None, 0, "accuracy", MetricKind.BINARY, False),
        (None, 5, "normalized_accuracy", MetricKind.BINARY, False),
        (None, 5, "accuracy", MetricKind.CONTINUOUS, False),
        ("previous-corpus", 5, "accuracy", MetricKind.BINARY, False),
        ("current-corpus", 5, "accuracy", MetricKind.BINARY, True),
    ],
)
def test_historical_comparisons_preserve_known_protocol_differences(identity, shots, metric, kind, admitted):
    current = replace(
        _measurement(
            model="native", run_id="native", declared=True, protocol_metric="accuracy", created_at="2026-11-05T00:00:00Z"
        ),
        protocol_identity="current-corpus",
        num_fewshot=5,
    )
    previous = replace(
        current,
        model="historical",
        run_id="historical",
        created_at="2026-10-01T00:00:00Z",
        protocol_identity=identity,
        num_fewshot=shots,
        protocol_metric=metric,
        protocol_kind=kind,
    )
    selection = select([previous, current], SelectionRequest())
    assert ("historical" in selection.cells) is admitted
    assert selection.cells["native"]["gsm8k"].run_id == "native"
    assert bool(selection.rejections) is not admitted


def test_newer_unknown_corpus_does_not_merge_distinct_known_protocols():
    measurements = [
        replace(
            _measurement(model=name, run_id=name, declared=True, protocol_metric="accuracy", created_at=date),
            protocol_identity=identity,
        )
        for name, identity, date in (
            ("old", "corpus-a", "2026-11-01T00:00:00Z"),
            ("current", "corpus-b", "2026-11-02T00:00:00Z"),
            ("unknown", None, "2026-11-03T00:00:00Z"),
        )
    ]
    selection = select(measurements, SelectionRequest())
    assert set(selection.cells) == {"current", "unknown"}
    assert {rejection.run_id for rejection in selection.rejections} == {"old"}


def test_selection_rejects_failed_runs_but_keeps_them_explainable():
    measurements = [_measurement(status=RunStatus.INFRA_FAILED, run_id="broken")]

    selection = select(measurements, SelectionRequest())

    assert selection.cells == {}
    assert selection.rejections[0].reason == "status infra_failed"


def test_a_flagged_result_does_not_replace_the_valid_one_it_supersedes():
    """A newer run whose grader extracted nothing scored zero on the strength of nothing. Letting it
    stand as the model's current result would report a collapse the evidence does not support, so the
    last result that measured something holds and the flagged run is reported as the reason."""
    measurements = [
        _measurement(n_correct=60, created_at="2026-01-01T00:00:00+00:00", run_id="good"),
        _measurement(
            n_correct=0,
            created_at="2026-02-01T00:00:00+00:00",
            run_id="unanswered",
            flags=frozenset({ResultFlag.NO_ANSWERS}),
        ),
    ]

    selection = select(measurements, SelectionRequest())

    assert selection.cells["m"]["gsm8k"].run_id == "good"
    (rejection,) = selection.rejections
    assert rejection.run_id == "unanswered"
    assert rejection.reason == "flagged no_answers"


def test_a_caller_can_readmit_flagged_results():
    """Exclusion is the default policy, not a claim the result is wrong; a caller that wants to see it
    clears the flag set and gets the newest run back."""
    measurements = [
        _measurement(n_correct=60, created_at="2026-01-01T00:00:00+00:00", run_id="good"),
        _measurement(
            n_correct=0,
            created_at="2026-02-01T00:00:00+00:00",
            run_id="unanswered",
            flags=frozenset({ResultFlag.NO_ANSWERS}),
        ),
    ]

    selection = select(measurements, SelectionRequest(exclude_flags=frozenset()))

    assert selection.cells["m"]["gsm8k"].run_id == "unanswered"
    assert selection.rejections == ()


def test_complete_panel_filtering_drops_models_missing_a_selected_benchmark():
    measurements = [
        _measurement(benchmark="mmlu", model="full"),
        _measurement(benchmark="gsm8k", model="full"),
        _measurement(benchmark="mmlu", model="partial"),
    ]

    selection = select(
        measurements,
        SelectionRequest(panel=("mmlu", "gsm8k"), completeness=Completeness.COMPLETE_PANEL),
    )

    assert set(selection.cells) == {"full"}


def test_selection_filters_on_run_metadata_and_model_name():
    measurements = [
        _measurement(model="qwen3-0.6b", run_id="tpu"),
        _measurement(model="llama-3.1-8b", run_id="gpu"),
    ]
    metadata = {"tpu": {"accelerator": "v6e-8"}, "gpu": {"accelerator": "h100"}}

    by_accelerator = select(measurements, SelectionRequest(filters={"accelerator": "h100"}), metadata)
    by_name = select(measurements, SelectionRequest(model_query="qwen"), metadata)

    assert set(by_accelerator.cells) == {"llama-3.1-8b"}
    assert set(by_name.cells) == {"qwen3-0.6b"}


# --------------------------------------------------------------------------------------------------
# Record adapter
# --------------------------------------------------------------------------------------------------


def _record(
    *,
    eval_name: str = "gsm8k",
    metrics: dict[str, dict[str, float]],
    coverage: dict[str, TaskCoverage] | None = None,
    mechanism: str = "evalchemy",
    harbor: HarborRef | None = None,
    evalchemy: EvalchemyRef | None = None,
    primary_metric: str | None = None,
    metric_kind: MetricKind | None = None,
    source_metric: str | None = None,
    canonical_metrics: dict[str, dict[str, float]] | None = None,
    declared_metrics: tuple[BenchmarkMetricRef, ...] | None = None,
    tasks: tuple[EvalTaskRef, ...] | None = None,
) -> EvalRunRecord:
    benchmark = None
    if primary_metric is not None and metric_kind is not None:
        benchmark = BenchmarkMetadataRef(
            schema_version=1,
            task=eval_name,
            primary_metric=primary_metric,
            metric_kind=metric_kind,
            metrics=declared_metrics
            or (
                BenchmarkMetricRef(
                    name=primary_metric,
                    source_name=source_metric or primary_metric,
                    kind=metric_kind,
                    higher_is_better=True,
                ),
            ),
            n_benchmark=next(iter((coverage or {}).values())).n_benchmark if coverage else None,
            n_attempted=next(iter((coverage or {}).values())).n_attempted if coverage else None,
        )
    return EvalRunRecord(
        run_id="run-1",
        group_id="group-1",
        created_at="2026-01-01T00:00:00+00:00",
        user="tester",
        model=ModelRef(name="qwen3-0.6b", location="loc", backend="vllm"),
        eval=EvalRef(
            name=eval_name,
            mechanism=mechanism,
            tasks=tasks
            or (
                EvalTaskRef(
                    name=eval_name,
                    num_fewshot=5,
                    benchmark=benchmark,
                ),
            ),
            harbor=harbor,
            evalchemy=evalchemy,
        ),
        hardware=HardwareRef(platform="tpu", accelerator="v6e-8", region_or_cluster="us-central2"),
        status=RunStatus.SUCCEEDED,
        error=None,
        results_path="gs://bucket/run-1/results",
        metrics=metrics,
        canonical_metrics=canonical_metrics or {},
        coverage=coverage or {},
        jobs={},
        log_tails={},
        provenance=Provenance(git_sha="sha", eval_runtime="runtime", launch_host="host"),
    )


def test_record_adapter_recovers_the_item_counts_lm_eval_records():
    """lm-eval writes the graded-document count beside the metrics, so (k, n) is recoverable."""
    record = _record(
        metrics={
            "gsm8k_5shot": {
                "sample_len": 128.0,
                "exact_match,strict-match": 0.2265625,
                "exact_match_stderr,strict-match": 0.0371,
                "exact_match,flexible-extract": 0.421875,
                "exact_match_stderr,flexible-extract": 0.0438,
            }
        }
    )

    measurement = measurement_from_record(record)

    assert measurement is not None
    assert measurement.metric == "accuracy"
    assert measurement.num_fewshot == 5
    assert measurement.coverage.n_scored == 128
    assert measurement.n_correct == 54
    assert measurement.kind is MetricKind.BINARY
    assert ResultFlag.ATTRITION_UNREPORTED in measurement.flags


def test_record_adapter_uses_the_declared_metric_and_filter_priority():
    record = _record(
        metrics={
            "drop_3shot": {
                "exact_match,none": 0.2,
                "f1,strict-match": 0.4,
                "f1,flexible-extract": 0.6,
                "f1_stderr,flexible-extract": 0.03,
                "sample_len": 100,
            }
        },
        primary_metric="f1",
        metric_kind=MetricKind.CONTINUOUS,
        canonical_metrics={"drop_3shot": {"f1": 0.6, "f1_stderr": 0.03}},
    )

    measurement = measurement_from_record(record)

    assert measurement is not None
    assert measurement.metric == "f1"
    assert measurement.value == 0.6
    assert measurement.kind is MetricKind.CONTINUOUS
    assert measurement.declared


def test_record_adapter_pairs_chat_average_with_its_recorded_standard_error():
    record = _record(
        metrics={"aime24": {"accuracy_avg": 0.5, "accuracy_std_err": 0.04, "num_total": 30}},
        primary_metric="accuracy",
        metric_kind=MetricKind.CONTINUOUS,
        source_metric="accuracy_avg",
        canonical_metrics={"aime24": {"accuracy": 0.5, "accuracy_stderr": 0.04}},
    )

    measurement = measurement_from_record(record)

    assert measurement is not None
    assert measurement.recorded_stderr == 0.04


def test_record_adapter_rejects_results_missing_the_declared_metric():
    record = _record(
        metrics={"drop_3shot": {"exact_match,none": 0.2, "sample_len": 100}},
        primary_metric="f1",
        metric_kind=MetricKind.CONTINUOUS,
        canonical_metrics={"drop_3shot": {"accuracy": 0.2}},
    )

    assert measurement_from_record(record) is None


def test_record_adapter_keeps_an_undeclared_custom_task_beside_metadata_tasks():
    record = _record(
        metrics={
            "gsm8k": {"exact_match,none": 0.6, "sample_len": 10},
            "custom": {"exact_match,none": 0.8, "sample_len": 10},
        },
        primary_metric="accuracy",
        metric_kind=MetricKind.BINARY,
        source_metric="exact_match",
        canonical_metrics={"gsm8k": {"accuracy": 0.6}},
    )
    record = record.model_copy(
        update={
            "evaluation": record.evaluation.model_copy(
                update={
                    "tasks": (
                        record.evaluation.tasks[0],
                        EvalTaskRef(name="custom", num_fewshot=0, task_alias="custom"),
                    )
                }
            )
        }
    )

    measurement = measurement_from_record(record)

    assert measurement is not None
    assert measurement.value == pytest.approx(0.7)
    assert measurement.metric == "accuracy"


def test_record_adapter_reads_benchmark_coverage_and_flags_inconsistent_counts():
    record = _record(
        metrics={"gsm8k_5shot": {"exact_match,none": 0.5, "sample_len": 20}},
        coverage={"gsm8k_5shot": TaskCoverage(n_benchmark=10, n_attempted=12, n_scored=20)},
    )

    measurement = measurement_from_record(record)

    assert measurement is not None
    assert measurement.coverage.benchmark_rate == 1.0
    assert ResultFlag.INCONSISTENT_COVERAGE in measurement.flags


def test_record_adapter_scores_a_group_task_from_its_aggregate_row():
    """lm-eval writes a group's document-weighted aggregate beside the subtask rows it summarizes;
    re-averaging the two would be a different estimand and would double the item count."""
    record = _record(
        eval_name="mmlu",
        metrics={
            "mmlu_5shot/mmlu": {"sample_len": 14042.0, "acc,none": 0.635, "acc_stderr,none": 0.0038},
            "mmlu_5shot/mmlu_anatomy": {"sample_len": 135.0, "acc,none": 0.7, "acc_stderr,none": 0.04},
            "mmlu_5shot/mmlu_astronomy": {"sample_len": 152.0, "acc,none": 0.6, "acc_stderr,none": 0.04},
        },
    )

    measurement = measurement_from_record(record)

    assert measurement is not None
    assert measurement.value == pytest.approx(0.635)
    assert measurement.coverage.n_scored == 14042


def test_record_adapter_does_not_double_count_a_duplicated_task_directory():
    """A real record carries the whole mmlu panel twice, under ``mmlu_5shot`` and a ``tmp`` directory
    left by the launcher. Both copies measure the same documents, so the item count is not doubled."""
    record = _record(
        eval_name="mmlu",
        metrics={
            "mmlu_5shot/mmlu": {"sample_len": 14042.0, "acc,none": 0.63502, "acc_stderr,none": 0.0038},
            "tmp6jnnx8cc/mmlu": {"sample_len": 14042.0, "acc,none": 0.63488, "acc_stderr,none": 0.0038},
        },
    )

    measurement = measurement_from_record(record)

    assert measurement is not None
    assert measurement.coverage.n_scored == 14042
    assert measurement.value == pytest.approx(0.63502)


def test_record_adapter_excludes_scratch_attempt_from_single_task_score():
    record = _record(
        eval_name="olympiadbench",
        metrics={
            "tmpvu7bt1e4": {"sample_len": 30.0, "acc,none": 4 / 30},
            "olympiadbench": {"sample_len": 30.0, "acc,none": 2 / 30},
        },
        coverage={
            "tmpvu7bt1e4": TaskCoverage(n_attempted=30, n_scored=30, n_correct=4),
            "olympiadbench": TaskCoverage(n_attempted=30, n_scored=30, n_correct=2),
        },
    )

    measurement = measurement_from_record(record)

    assert measurement is not None
    assert measurement.value == pytest.approx(2 / 30)
    assert measurement.coverage.n_scored == 30


def test_record_adapter_reads_harbor_coverage_and_its_error_histogram():
    record = _record(
        eval_name="tb2",
        mechanism="harbor",
        harbor=HarborRef(dataset="tb2", version="1", agent="terminus-2", env="daytona"),
        metrics={"tb2": {"accuracy": 0.5, "mean_reward": 0.5, "solved": 111.0, "total": 222.0}},
        coverage={"tb2": TaskCoverage(n_attempted=240, n_scored=222, errors={"AgentTimeoutError": 18})},
    )

    measurement = measurement_from_record(record)

    assert measurement is not None
    assert measurement.coverage.n_attempted == 240
    assert measurement.coverage.rate == pytest.approx(222 / 240)
    assert measurement.coverage.errors == {"AgentTimeoutError": 18}
    assert ResultFlag.ATTRITION in measurement.flags
    assert measurement_interval(measurement).kind is IntervalKind.IDENTIFIED


def test_record_adapter_flags_a_declared_item_cap():
    record = _record(
        metrics={"gsm8k_5shot": {"sample_len": 128.0, "exact_match,none": 0.5, "exact_match_stderr,none": 0.04}},
        evalchemy=EvalchemyRef(
            apply_chat_template=True,
            max_gen_toks=512,
            max_eval_instances=128,
            num_concurrent=8,
            batch_size=None,
            seed=0,
        ),
    )

    measurement = measurement_from_record(record)

    assert measurement is not None
    assert measurement.item_cap == 128
    assert ResultFlag.CAPPED in measurement.flags


def test_record_adapter_falls_back_to_dispersion_when_a_value_is_not_a_count():
    """An unweighted mean across subtasks is not k/n, so it cannot take the Wilson path."""
    record = _record(
        eval_name="suite",
        metrics={
            "suite/one": {"sample_len": 7.0, "acc,none": 1 / 3, "acc_stderr,none": 0.1},
            "suite/two": {"sample_len": 11.0, "acc,none": 1 / 7, "acc_stderr,none": 0.1},
        },
    )

    measurement = measurement_from_record(record)

    assert measurement is not None
    assert measurement.kind is MetricKind.CONTINUOUS
    assert measurement.recorded_stderr == pytest.approx(math.sqrt(0.02) / 2)


def test_evalchemy_coverage_identifies_an_interval_lm_eval_metrics_alone_cannot():
    """The counts a run's own samples establish are what take it off the sampling-only path."""
    metrics = {"gsm8k_5shot": {"sample_len": 128.0, "exact_match,none": 0.5, "exact_match_stderr,none": 0.04}}
    without = measurement_from_record(_record(metrics=metrics))
    with_coverage = measurement_from_record(
        _record(metrics=metrics, coverage={"gsm8k_5shot": TaskCoverage(n_attempted=128, n_scored=128, n_correct=64)})
    )

    assert without is not None and with_coverage is not None
    assert measurement_interval(without).kind is IntervalKind.SAMPLING_ONLY
    assert measurement_interval(with_coverage).kind is IntervalKind.IDENTIFIED
    assert ResultFlag.ATTRITION_UNREPORTED not in with_coverage.flags


def test_a_recorded_pass_count_is_preferred_to_inverting_the_reported_rate():
    """The harness counted its own passes; recovering that count from a rounded rate is a fallback."""
    record = _record(
        metrics={"gsm8k_5shot": {"sample_len": 3.0, "exact_match,none": 1 / 3, "exact_match_stderr,none": 0.27}},
        coverage={"gsm8k_5shot": TaskCoverage(n_attempted=3, n_scored=3, n_correct=1)},
    )

    measurement = measurement_from_record(record)

    assert measurement is not None
    assert measurement.n_correct == 1
    assert measurement.kind is MetricKind.BINARY


def test_a_pass_count_that_contradicts_the_reported_value_is_not_substituted_for_it():
    """Pooled k/n and an unweighted mean over unequal subtasks are different numbers. Taking the
    tally as the numerator for a value it does not belong to would republish the run at a score it
    never reported."""
    record = _record(
        eval_name="suite",
        metrics={
            "suite/one": {"sample_len": 10.0, "acc,none": 0.9, "acc_stderr,none": 0.1},
            "suite/two": {"sample_len": 90.0, "acc,none": 0.1, "acc_stderr,none": 0.03},
        },
        coverage={
            "suite/one": TaskCoverage(n_attempted=10, n_scored=10, n_correct=9),
            "suite/two": TaskCoverage(n_attempted=90, n_scored=90, n_correct=9),
        },
    )

    measurement = measurement_from_record(record)

    assert measurement is not None
    # The record's headline is the unweighted mean of 0.9 and 0.1; the tallies pool to 18/100.
    assert measurement.value == pytest.approx(0.5)
    assert measurement.kind is MetricKind.CONTINUOUS
    assert measurement.n_correct is None


def test_a_run_whose_grader_extracted_no_answers_is_flagged_rather_than_dropped():
    """A benchmark-wide zero is a real score and a suspect one. The flag reports the evidence and
    leaves admission to the caller."""
    record = _record(
        metrics={"gsm8k_5shot": {"sample_len": 40.0, "exact_match,none": 0.0, "exact_match_stderr,none": 0.0}},
        coverage={"gsm8k_5shot": TaskCoverage(n_attempted=40, n_scored=40, n_correct=0, n_unanswered=40)},
    )

    measurement = measurement_from_record(record)

    assert measurement is not None
    assert measurement.value == 0.0
    assert ResultFlag.NO_ANSWERS in measurement.flags


def test_a_run_the_model_merely_failed_is_not_flagged_as_unanswered():
    record = _record(
        metrics={"gsm8k_5shot": {"sample_len": 40.0, "exact_match,none": 0.0, "exact_match_stderr,none": 0.0}},
        coverage={"gsm8k_5shot": TaskCoverage(n_attempted=40, n_scored=40, n_correct=0, n_unanswered=3)},
    )

    measurement = measurement_from_record(record)

    assert measurement is not None
    assert ResultFlag.NO_ANSWERS not in measurement.flags


def test_record_adapter_returns_nothing_for_a_run_that_produced_no_metrics():
    assert measurement_from_record(_record(metrics={})) is None


def test_record_adapter_reads_the_standard_error_of_a_repeated_sample_task():
    """Evalchemy's aime24 writes ``accuracy_avg`` with ``accuracy_std_err``, not lm-eval's ``_stderr``.

    Without that pairing the measurement has no dispersion and its interval is [0, 1], so the cell
    shows a score with no precision behind it and Compare cannot rank it.
    """
    record = _record(
        eval_name="aime24",
        metrics={
            "aime24": {
                "num_total": 30.0,
                "solved_avg": 4.9,
                "accuracy_avg": 4.9 / 30,
                "accuracy_std_err": 0.0173,
                "num_repeat": 10.0,
            }
        },
    )

    measurement = measurement_from_record(record)

    assert measurement is not None
    assert measurement.metric == "accuracy"  # the legacy alias for accuracy_avg
    assert measurement.recorded_stderr == pytest.approx(0.0173)
    assert ResultFlag.NO_DISPERSION not in measurement.flags
    interval = measurement_interval(measurement)
    assert interval.low > 0.1
    assert interval.high < 0.25


@pytest.mark.parametrize(
    "name,metrics,metric,value,kind,correct",
    [
        ("piqa", {"acc": 0.25, "acc_norm": 0.75}, "normalized_accuracy", 0.75, MetricKind.BINARY, 3),
        (
            "ifbench",
            {"strict_prompt_accuracy": 0.25, "loose_prompt_accuracy": 0.75},
            "strict_prompt_accuracy",
            0.25,
            MetricKind.BINARY,
            1,
        ),
        ("truthfulqa", {"acc": 1.0}, "accuracy", 1.0, MetricKind.CONTINUOUS, None),
    ],
)
def test_publication_metric_projects_score_and_coverage_without_changing_record(
    name, metrics, metric, value, kind, correct
):
    record = _record(
        eval_name=name,
        metrics={name: metrics},
        coverage={name: TaskCoverage(n_benchmark=5, n_attempted=5, n_scored=4, n_correct=2, errors={"ungraded": 1})},
    )
    original = record.model_dump()

    measurement = measurement_from_record(record)

    assert measurement is not None
    assert (measurement.metric, measurement.value, measurement.kind) == (metric, value, kind)
    assert measurement.n_correct == correct
    assert measurement.coverage.n_correct == correct
    assert measurement.coverage.n_scored == 4
    assert measurement.coverage.n_attempted == 5
    assert measurement.coverage.errors == {"ungraded": 1}
    assert record.model_dump() == original


def test_historical_mrcr_normalization_preserves_continuous_uncertainty():
    record = _record(
        eval_name="mrcr",
        metrics={"mrcr": {"mrcr_accuracy": 0.5, "mrcr_accuracy_stderr": 0.1, "sample_len": 4}},
        coverage={"mrcr": TaskCoverage(n_benchmark=4, n_attempted=4, n_scored=4)},
    )
    original = record.model_dump()
    measurement = measurement_from_record(record)
    assert measurement is not None
    assert (measurement.metric, measurement.value, measurement.kind) == ("accuracy", 0.5, MetricKind.CONTINUOUS)
    assert measurement.n_correct is None
    assert measurement.recorded_stderr == 0.1
    interval = measurement_interval(measurement)
    assert 0.3 < interval.low < interval.high < 0.7
    assert record.model_dump() == original


def test_publication_metric_uses_canonical_results_without_rewriting_evaluator_metadata():
    record = _record(
        eval_name="piqa",
        metrics={"piqa": {"acc": 0.25, "acc_norm": 0.75}},
        primary_metric="accuracy",
        metric_kind=MetricKind.BINARY,
        source_metric="acc",
        canonical_metrics={"piqa": {"accuracy": 0.25, "normalized_accuracy": 0.75}},
        coverage={"piqa": TaskCoverage(n_benchmark=4, n_attempted=4, n_scored=4, n_correct=1)},
    )
    original = record.model_dump()

    measurement = measurement_from_record(record)

    assert measurement is not None
    assert measurement.metric == "normalized_accuracy"
    assert measurement.value == 0.75
    assert measurement.n_correct == 3
    assert record.model_dump() == original


def test_missing_publication_metric_does_not_fall_back_to_another_score():
    record = _record(eval_name="piqa", metrics={"piqa": {"acc": 1.0}})
    assert measurement_from_record(record) is None


def test_declared_metric_rows_list_the_primary_first_and_prefer_the_filter_priority():
    record = _record(
        eval_name="gsm8k",
        metrics={
            "gsm8k_5shot": {
                "exact_match,strict-match": 0.2,
                "exact_match,flexible-extract": 0.42,
                "f1,strict-match": 0.3,
                "f1,flexible-extract": 0.6,
                "f1_stderr,flexible-extract": 0.03,
                "sample_len": 100,
            }
        },
        primary_metric="accuracy",
        metric_kind=MetricKind.BINARY,
        source_metric="exact_match",
        declared_metrics=(
            BenchmarkMetricRef(name="f1", source_name="f1", kind=MetricKind.CONTINUOUS, higher_is_better=True),
            BenchmarkMetricRef(
                name="accuracy", source_name="exact_match", kind=MetricKind.BINARY, higher_is_better=True
            ),
        ),
        canonical_metrics={"gsm8k_5shot": {"accuracy": 0.42}},
    )

    rows = declared_metric_rows(record)

    assert [(row.task, row.metric, row.value, row.declared) for row in rows] == [
        ("gsm8k", "accuracy", 0.42, True),
        ("gsm8k", "f1", 0.6, True),
    ]


def test_declared_metric_rows_match_task_directories_and_keep_undeclared_tasks_raw():
    def declared(task: str, source_metric: str) -> BenchmarkMetadataRef:
        return BenchmarkMetadataRef(
            schema_version=1,
            task=task,
            primary_metric="accuracy",
            metric_kind=MetricKind.BINARY,
            metrics=(
                BenchmarkMetricRef(
                    name="accuracy", source_name=source_metric, kind=MetricKind.BINARY, higher_is_better=True
                ),
            ),
            n_benchmark=10,
            n_attempted=10,
        )

    record = _record(
        eval_name="mixed",
        metrics={
            "AIME24_0shot": {"accuracy": 0.5},
            "swe/bench_a": {"accuracy": 0.25},
            "tmpabc12345/AIME24_0shot": {"accuracy": 0.9},
            "legacy_3shot": {"acc,none": 0.6, "acc_norm,none": 0.7},
        },
        tasks=(
            EvalTaskRef(name="AIME24", num_fewshot=0, benchmark=declared("aime24", "accuracy")),
            EvalTaskRef(name="swe", num_fewshot=0, benchmark=declared("bench_a", "accuracy")),
            EvalTaskRef(name="legacy", num_fewshot=3, task_alias="legacy_alias"),
        ),
    )

    declared_rows = declared_metric_rows(record)
    assert [(row.task, row.metric, row.value) for row in declared_rows] == [
        ("AIME24", "accuracy", 0.5),
        ("swe", "accuracy", 0.25),
    ]

    undeclared_rows = undeclared_metric_rows(record)
    assert [(row.task, row.metric, row.value, row.declared) for row in undeclared_rows] == [
        ("legacy_3shot", "acc,none", 0.6, False),
        ("legacy_3shot", "acc_norm,none", 0.7, False),
    ]


def test_metric_rows_cover_a_record_without_any_declaration():
    record = _record(metrics={"legacy_5shot": {"acc,none": 0.6, "acc_norm,none": 0.7}})

    assert declared_metric_rows(record) == []
    assert [(row.task, row.metric, row.value) for row in undeclared_metric_rows(record)] == [
        ("legacy_5shot", "acc,none", 0.6),
        ("legacy_5shot", "acc_norm,none", 0.7),
    ]
