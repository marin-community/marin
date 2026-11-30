# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Eval statistics: what a run measured, over how many items, and how uncertain the answer is.

A benchmark score is a mean over a finite item set, and a run does not always grade every item it set
out to grade. This module carries both facts as one type -- :class:`Measurement` holds the sufficient
statistics (scored items, binary successes or recorded dispersion, and the coverage of the attempted
panel) and the intervals are derived on read, so changing the interval rule never requires re-deriving
stored data.

The estimand is fixed once: **theta, the mean score over the items the run set out to grade.** With
``c = n_scored / n_attempted``, ``theta = c * theta_obs + (1 - c) * theta_miss``. ``theta_obs`` is
estimated from the graded items; ``theta_miss`` is not identified -- a trial that times out is more
likely to be a hard trial -- so it is bounded rather than imputed, and the reported interval widens by
at least ``1 - c``. Admitting a partial item set therefore costs interval width proportional to what
was missed, which is the whole point: a complete-case rate (``k / n_scored``) rewards a run for losing
the items it found hardest, so nothing here ranks on it.

Coverage has two denominators. ``n_attempted / n_benchmark`` says how much of the benchmark the run
set out to grade and gates admission; ``n_scored / n_attempted`` says how much of that it graded and
widens the interval. A one-item run of a 1319-item benchmark passes the second and fails the first.

Nothing here knows what a harness writes: :mod:`evalrecords.eval_measurements` turns records into
measurements, and this module takes them from there. It depends only on the evaluation record and
archive contracts, with no training, Levanter, or Iris imports.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from evalrecords.metric_selection import canonical_metric_name
from evalrecords.records import MetricKind, RepeatAggregate, RunStatus

ALPHA = 0.05

# The share of its attempted items a result must have graded to be admitted for display. Comparison
# needs a far stricter floor; see :func:`difference_interval`.
DEFAULT_MIN_COVERAGE = 0.9

# Legacy records do not carry an evaluator-declared metric kind. These known binary names select the
# Wilson interval for that fallback path; new records use their benchmark metadata directly.
BINARY_METRICS = frozenset({"acc", "acc_norm", "exact_match", "accuracy", "normalized_accuracy", "pass@1", "pass_at_1"})

# lm-eval records a task's graded-document count under this key, beside the metrics themselves.
SAMPLE_COUNT_METRIC = "sample_len"
# Evalchemy code tasks report graded items under scored_count; other task totals may
# include attempted-but-ungraded items, so scored_count takes precedence when present.
SCORED_COUNT_METRIC = "scored_count"
TOTAL_METRICS = (SCORED_COUNT_METRIC, "num_total", "total", "total_examples")
UNGRADED_ERROR = "ungraded"

# Bisection bounds for the Imbens-Manski critical value: the two-sided normal quantile when nothing is
# missing, the one-sided quantile in the limit where the unidentified width dominates.
_Z_TWO_SIDED = 1.959963984540054
_Z_ONE_SIDED = 1.6448536269514722
_BISECTION_STEPS = 60


class IntervalKind(StrEnum):
    """What a measurement's interval covers."""

    IDENTIFIED = "identified"
    """Sampling error plus the unidentified contribution of ungraded items: covers theta."""

    SAMPLING_ONLY = "sampling_only"
    """Sampling error alone, because the attempted item count is unreported. Covers theta only if the
    run graded every item it attempted, which the record does not establish."""


class ResultFlag(StrEnum):
    """A property of a measurement that a consumer may want to admit, exclude, or display."""

    ATTRITION = "attrition"
    """Items the run attempted were not graded."""

    ATTRITION_UNREPORTED = "attrition_unreported"
    """The mechanism records no attempted-item count, so completeness cannot be established."""

    CAPPED = "capped"
    """The run declared an item cap, so it measured a prefix of the benchmark rather than all of it."""

    NO_ITEMS = "no_items"
    """A value with no item count behind it: no interval can be computed."""

    NO_DISPERSION = "no_dispersion"
    """A continuous metric whose harness recorded no usable standard error."""

    DEGENERATE_STDERR = "degenerate_stderr"
    """A standard error recorded as exactly zero over more than one item. lm-eval writes this when
    every item agrees; it is a degenerate value, not a missing one, and asserts a certainty the data
    does not support."""

    NO_ANSWERS = "no_answers"
    """No graded item yielded an extractable answer. The score is real -- unextractable answers score
    zero -- but a run in this state is as consistent with a broken grader or a mis-served prompt as
    with a model that cannot do the task, so it is evidence rather than a verdict."""

    INCONSISTENT_COVERAGE = "inconsistent_coverage"


# Flags a panel excludes unless a caller asks otherwise. Kept here beside the flags themselves so
# producers and the dashboard cannot disagree on what counts as suspect.
DEFAULT_EXCLUDE_FLAGS = frozenset({ResultFlag.NO_ANSWERS, ResultFlag.INCONSISTENT_COVERAGE})


@dataclass(frozen=True)
class Interval:
    """A closed interval on a score."""

    low: float
    high: float

    @property
    def width(self) -> float:
        return self.high - self.low


@dataclass(frozen=True)
class ScoreInterval:
    """A measurement's interval together with what it covers."""

    low: float
    high: float
    kind: IntervalKind

    @property
    def width(self) -> float:
        return self.high - self.low


@dataclass(frozen=True)
class Coverage:
    """How much of a task's intended item set a run actually graded.

    ``n_attempted`` is the number of items the run set out to grade after any declared cap, and is
    ``None`` when the mechanism reports no such count. ``errors`` is the error-type histogram over
    attempted-but-ungraded items, which is what distinguishes a model's score from the quality of the
    infrastructure that produced it.

    ``n_correct`` is the harness's own count of passing items, so a binary measurement need not
    recover its numerator by inverting a rate; ``n_unanswered`` counts graded items that yielded no
    extractable answer, which is what tells a genuinely-zero score apart from a broken extraction.
    Both are ``None``/zero for a mechanism that reports neither.
    """

    n_scored: int
    n_benchmark: int | None = None
    n_attempted: int | None = None
    n_correct: int | None = None
    n_unanswered: int = 0
    errors: Mapping[str, int] = field(default_factory=dict)

    @property
    def reported(self) -> bool:
        return self.n_attempted is not None

    @property
    def rate(self) -> float | None:
        """``n_scored / n_attempted``, or None when the attempted count is unreported."""
        if self.n_attempted is None or self.n_attempted <= 0:
            return None
        return min(1.0, self.n_scored / self.n_attempted)

    @property
    def n_missing(self) -> int | None:
        if self.n_attempted is None:
            return None
        return max(0, self.n_attempted - self.n_scored)

    @property
    def benchmark_rate(self) -> float | None:
        """``n_attempted / n_benchmark``, or None when either count is unreported."""
        if self.n_benchmark is None or self.n_benchmark <= 0 or self.n_attempted is None:
            return None
        return min(1.0, self.n_attempted / self.n_benchmark)


@dataclass(frozen=True)
class Measurement:
    """One benchmark result for one run: the sufficient statistics, not a derived interval.

    ``value`` is the rate over graded items. It is the complete-case estimate and is biased upward
    under difficulty-correlated attrition, so it is reported but never ranked on: every ordering in
    the system sorts on :func:`measurement_interval`'s lower bound instead.
    """

    benchmark: str
    """The registry eval name: the leaderboard column."""

    metric: str
    """The headline metric key, e.g. ``exact_match,flexible-extract``."""

    kind: MetricKind
    value: float
    coverage: Coverage
    n_correct: int | None = None
    """Graded items scored correct, for a binary metric whose value is integral in k."""

    recorded_stderr: float | None = None
    """The standard error used for the continuous score interval."""

    repeat_aggregation: RepeatAggregate | None = None

    item_cap: int | None = None
    """A declared per-run item cap. A comparability attribute, not part of benchmark identity: making
    it identity would split a benchmark's history in two whenever a cap changed."""

    flags: frozenset[ResultFlag] = frozenset()
    num_fewshot: int | None = None
    """Few-shot setting shared by the eval's tasks, or None when unspecified or mixed."""

    run_id: str = ""
    created_at: str = ""
    version: str | None = None
    model: str = ""
    git_sha: str = ""
    eval_runtime: str | None = None
    status: RunStatus = RunStatus.SUCCEEDED
    declared: bool = False
    protocol_metric: str | None = None
    protocol_kind: MetricKind | None = None
    protocol_identity: str | None = None


# --------------------------------------------------------------------------------------------------
# Intervals
# --------------------------------------------------------------------------------------------------


def normal_cdf(x: float) -> float:
    """The standard normal CDF."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def wilson_interval(n_correct: int, n_scored: int, z: float = _Z_TWO_SIDED) -> Interval:
    """The Wilson score interval for ``n_correct`` successes in ``n_scored`` Bernoulli trials.

    Preferred over the normal approximation because eval results really do sit at the boundary: a
    model that solves none of 8 agentic trials has a normal interval of zero width, asserting a
    certainty the data does not support, where Wilson gives ``[0.000, 0.324]``.
    """
    if n_scored <= 0:
        return Interval(0.0, 1.0)
    proportion = n_correct / n_scored
    denominator = 1.0 + z * z / n_scored
    center = (proportion + z * z / (2 * n_scored)) / denominator
    margin = z * math.sqrt(proportion * (1 - proportion) / n_scored + z * z / (4 * n_scored * n_scored)) / denominator
    return Interval(max(0.0, center - margin), min(1.0, center + margin))


def imbens_manski_critical(unidentified_width: float, sigma: float, alpha: float = ALPHA) -> float:
    """The critical value that covers the *parameter* at ``1 - alpha`` given an unidentified width.

    Solves ``Phi(C + delta/sigma) - Phi(-C) = 1 - alpha`` by bisection. Applying the ordinary
    two-sided quantile to an interval that already spans an unidentified region covers the identified
    *set* at ``1 - alpha`` and so over-covers the parameter (empirically ~97.5% at realistic coverage
    rates). ``C`` runs from the two-sided quantile when nothing is missing to the one-sided quantile
    when the unidentified width dominates. ``delta`` is known exactly here rather than estimated, so
    the usual small-``delta`` objection to this correction does not apply.
    """
    if unidentified_width <= 0.0:
        return _Z_TWO_SIDED
    if sigma <= 0.0:
        return _Z_ONE_SIDED
    ratio = unidentified_width / sigma
    low, high = _Z_ONE_SIDED, _Z_TWO_SIDED
    target = 1.0 - alpha
    for _ in range(_BISECTION_STEPS):
        middle = (low + high) / 2
        if normal_cdf(middle + ratio) - normal_cdf(-middle) < target:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def _widen_for_attrition(observed: Interval, rate: float) -> Interval:
    """Scale an interval on the graded items to the attempted panel, bounding the ungraded ones.

    ``theta = c*theta_obs + (1-c)*theta_miss`` with ``theta_miss`` in [0, 1], so the identified region
    is ``[c*low, c*high + (1-c)]`` and the width is at least ``1 - c``.
    """
    return Interval(rate * observed.low, rate * observed.high + (1.0 - rate))


def measurement_interval(measurement: Measurement, alpha: float = ALPHA) -> ScoreInterval:
    """The interval for one measurement, and what it covers.

    Binary metrics use Wilson on ``(n_correct, n_scored)``; continuous metrics use the recorded
    standard error. When the attempted count is reported and items are missing, both are scaled and
    widened for attrition at the Imbens-Manski critical value; when it is unreported, the interval
    covers sampling error alone and says so, rather than assuming the run was complete.
    """
    coverage = measurement.coverage
    rate = coverage.rate
    unidentified = 0.0 if rate is None else 1.0 - rate
    sigma = _sigma(measurement) * (1.0 if rate is None else rate)
    z = imbens_manski_critical(unidentified, sigma, alpha)
    observed = _observed_interval(measurement, z)
    if rate is None:
        return ScoreInterval(observed.low, observed.high, IntervalKind.SAMPLING_ONLY)
    widened = _widen_for_attrition(observed, rate)
    return ScoreInterval(widened.low, widened.high, IntervalKind.IDENTIFIED)


def _sigma(measurement: Measurement) -> float:
    """The standard error of the score over graded items, used only to pick the critical value."""
    if measurement.kind is MetricKind.BINARY and measurement.coverage.n_scored > 0:
        proportion = measurement.value
        return math.sqrt(max(0.0, proportion * (1 - proportion)) / measurement.coverage.n_scored)
    return measurement.recorded_stderr or 0.0


def _observed_interval(measurement: Measurement, z: float) -> Interval:
    """The interval on the graded items alone, before any attrition widening."""
    if measurement.kind is MetricKind.BINARY and measurement.n_correct is not None:
        return wilson_interval(measurement.n_correct, measurement.coverage.n_scored, z)
    stderr = measurement.recorded_stderr
    if stderr is None:
        return Interval(0.0, 1.0)
    margin = z * stderr
    return Interval(max(0.0, measurement.value - margin), min(1.0, measurement.value + margin))


def difference_interval(a: Measurement, b: Measurement, alpha: float = ALPHA) -> Interval:
    """The identification region for ``theta_a - theta_b``, with sampling error folded in.

    The widening is asymmetric: the *opposing* run's ungraded items drive your bound, because they can
    take any value. Adding both coverage terms to both ends would be a different, wider interval.
    A difference interval that contains zero means the ordering is not identified, not that the models
    are equal -- at a 90% coverage gate the unidentified width alone is 0.2, so ordering claims need a
    much stricter coverage threshold than display does.
    """
    metric_a = effective_protocol(a).metric
    metric_b = effective_protocol(b).metric
    if metric_a != metric_b:
        raise ValueError(f"measurements use different metrics: {metric_a} and {metric_b}")
    rate_a = a.coverage.rate if a.coverage.rate is not None else 1.0
    rate_b = b.coverage.rate if b.coverage.rate is not None else 1.0
    unidentified = (1.0 - rate_a) + (1.0 - rate_b)
    sigma = math.hypot(rate_a * _sigma(a), rate_b * _sigma(b))
    z = imbens_manski_critical(unidentified, sigma, alpha)
    interval_a = _observed_interval(a, z)
    interval_b = _observed_interval(b, z)
    center = rate_a * a.value - rate_b * b.value
    below = math.hypot(rate_a * (a.value - interval_a.low), rate_b * (interval_b.high - b.value))
    above = math.hypot(rate_a * (interval_a.high - a.value), rate_b * (b.value - interval_b.low))
    return Interval(center - (1.0 - rate_b) - below, center + (1.0 - rate_a) + above)


@dataclass(frozen=True)
class ItemAttempts:
    """One item's attempts in one run: the scores of the graded ones and how many the run set out to grade.

    An ungraded attempt is bounded in [0, 1] rather than imputed, as in :func:`measurement_interval`,
    so the item's mean score is known to within ``(attempts - len(graded)) / attempts``.
    """

    graded: tuple[float, ...]
    attempts: int

    def __post_init__(self) -> None:
        if self.attempts < max(1, len(self.graded)):
            raise ValueError(f"{len(self.graded)} graded attempts of {self.attempts}")
        if any(not 0.0 <= score <= 1.0 for score in self.graded):
            raise ValueError(f"attempt scores must lie in [0, 1]: {self.graded}")

    @property
    def bounds(self) -> Interval:
        """The item's mean score over its attempts, with each ungraded attempt anywhere in [0, 1]."""
        low = math.fsum(self.graded) / self.attempts
        return Interval(low, low + (self.attempts - len(self.graded)) / self.attempts)


def paired_difference_interval(
    a: Mapping[str, Mapping[str, ItemAttempts]],
    b: Mapping[str, Mapping[str, ItemAttempts]],
    alpha: float = ALPHA,
) -> Interval:
    """The interval for ``theta_a - theta_b`` from item-by-item differences between two runs of one panel.

    ``a`` and ``b`` map each benchmark to its items and each item to that run's attempts; both runs
    must have set out to grade the same items. An item's score is its mean over attempts, so repeated
    attempts of one task count as one item. theta is the equal-weight mean over benchmarks of the
    mean item score, as in :func:`panel_aggregate`; pass one benchmark for that benchmark's difference.

    Pairing removes the item difficulty that both runs share, which :func:`difference_interval`
    treats as independent noise in each run: the variance is that of the per-item differences within
    each benchmark, combined as ``sum(w^2 var / n)``. An ungraded attempt may score anything in
    [0, 1], so each item's difference is bounded rather than imputed, and the critical value is
    Imbens-Manski for the unidentified width, as in :func:`difference_interval`.

    The interval covers item sampling and attrition only. It does not cover run-to-run or
    training-seed reproducibility. A benchmark whose item differences are all equal contributes no
    sampling error, and with ten items the normal quantile covers a single benchmark at about 92%
    against the nominal 95%.

    Raises:
        ValueError: if the runs set out to grade different benchmarks or items, or a benchmark has
            fewer than two items.
    """
    if not a or a.keys() != b.keys():
        raise ValueError(f"runs set out to grade different benchmarks: {sorted(a)} and {sorted(b)}")
    weight = 1.0 / len(a)
    low = high = variance_low = variance_high = 0.0
    for benchmark, items_a in a.items():
        items_b = b[benchmark]
        if items_a.keys() != items_b.keys():
            raise ValueError(f"runs set out to grade different items of {benchmark}")
        if len(items_a) < 2:
            raise ValueError(f"a paired variance needs at least two items; {benchmark} has {len(items_a)}")
        lows = [items_a[item].bounds.low - items_b[item].bounds.high for item in items_a]
        highs = [items_a[item].bounds.high - items_b[item].bounds.low for item in items_a]
        low += weight * statistics.fmean(lows)
        high += weight * statistics.fmean(highs)
        variance_low += weight**2 * statistics.variance(lows) / len(lows)
        variance_high += weight**2 * statistics.variance(highs) / len(highs)
    sigma_low, sigma_high = math.sqrt(variance_low), math.sqrt(variance_high)
    z = imbens_manski_critical(high - low, max(sigma_low, sigma_high), alpha)
    return Interval(low - z * sigma_low, high + z * sigma_high)


# --------------------------------------------------------------------------------------------------
# Panel aggregation
# --------------------------------------------------------------------------------------------------


class MissingPolicy(StrEnum):
    """What an aggregate does about a panel cell a model has no admissible result for."""

    REQUIRE_COMPLETE = "require_complete"
    """No aggregate at all, rather than a mean over whichever benchmarks happen to be present."""

    BOUND = "bound"
    """The missing cell contributes [0, 1], widening the aggregate by ``1/panel`` per absence."""


@dataclass(frozen=True)
class AggregationProtocol:
    """Everything needed to give a cross-benchmark aggregate a definition.

    An aggregate without its panel, its per-benchmark metric, and its missing-data policy has no
    interpretation, so no surface may render one without carrying this alongside.
    """

    panel: tuple[str, ...]
    missing: MissingPolicy = MissingPolicy.REQUIRE_COMPLETE


@dataclass(frozen=True)
class Aggregate:
    """A panel aggregate with the protocol that defines it."""

    value: float
    low: float
    high: float
    kind: IntervalKind
    protocol: AggregationProtocol
    covered: int
    """Panel cells backed by an admissible measurement."""

    metrics: tuple[str, ...]
    """The per-benchmark metric each cell contributed, in panel order, so the aggregate can show what
    it averaged. A missing cell contributes an empty string."""

    runtimes: tuple[str, ...]
    """Distinct harness versions across the contributing cells, sorted. Two benchmarks under the same
    name are not the same benchmark if different harness versions defined them, so an aggregate that
    spans more than one says so."""


def panel_aggregate(
    cells: Mapping[str, Measurement],
    protocol: AggregationProtocol,
    alpha: float = ALPHA,
) -> Aggregate | None:
    """The equal-weight mean over a panel, with an interval, or None when the protocol forbids one.

    Sampling error combines as ``sqrt(sum(w^2 se^2))`` across benchmarks, whose item sets are
    disjoint. Attrition bounds combine linearly and exactly. The Imbens-Manski critical value is
    recomputed from the aggregate's own unidentified width and sigma: per-cell corrected intervals
    cannot be averaged, because each carries a different critical value.

    The interval covers item sampling and attrition only. It does not cover run-to-run
    reproducibility -- a serving-stack difference moves every benchmark in the panel together.
    """
    panel = protocol.panel
    if not panel:
        return None
    present = [cells.get(benchmark) for benchmark in panel]
    if protocol.missing is MissingPolicy.REQUIRE_COMPLETE and any(cell is None for cell in present):
        return None
    weight = 1.0 / len(panel)
    total = 0.0
    unidentified = 0.0
    variance = 0.0
    kind = IntervalKind.IDENTIFIED
    for cell in present:
        if cell is None:
            # An absent benchmark is entirely unidentified: it contributes [0, 1].
            unidentified += weight
            continue
        rate = cell.coverage.rate
        if rate is None:
            kind = IntervalKind.SAMPLING_ONLY
            rate = 1.0
        total += weight * rate * cell.value
        unidentified += weight * (1.0 - rate)
        variance += (weight * rate * _sigma(cell)) ** 2
    sigma = math.sqrt(variance)
    z = imbens_manski_critical(unidentified, sigma, alpha)
    margin = z * sigma
    scored = [cell for cell in present if cell is not None]
    return Aggregate(
        value=sum(cell.value for cell in scored) / len(scored) if scored else 0.0,
        low=max(0.0, total - margin),
        high=min(1.0, total + margin + unidentified),
        kind=kind,
        protocol=protocol,
        covered=len(scored),
        metrics=tuple(cell.metric if cell is not None else "" for cell in present),
        runtimes=tuple(sorted({cell.eval_runtime for cell in scored if cell.eval_runtime})),
    )


# --------------------------------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------------------------------


class CohortMode(StrEnum):
    """Which of a model's version cohorts a benchmark's result may come from."""

    LATEST_VALID = "latest_valid"
    """The newest admissible result per benchmark, across every cohort. A recent cohort that re-ran
    only part of a model's benchmark set does not hide the older results that are still the newest
    available for their benchmark."""

    SINGLE_COHORT = "single_cohort"
    """Only the named cohort, for cohort-specific comparisons."""


class Completeness(StrEnum):
    """Which models a panel keeps."""

    ANY = "any"
    COMPLETE_PANEL = "complete_panel"
    """Only models with an admissible result for every selected benchmark."""


@dataclass(frozen=True)
class SelectionRequest:
    """The query a panel view is built from."""

    statuses: frozenset[RunStatus] = frozenset({RunStatus.SUCCEEDED})
    min_coverage: float = DEFAULT_MIN_COVERAGE
    min_benchmark_coverage: float = DEFAULT_MIN_COVERAGE

    exclude_flags: frozenset[ResultFlag] = DEFAULT_EXCLUDE_FLAGS
    """Flags that make a result inadmissible. A run whose grader extracted no answer from any item
    scored zero on the strength of nothing, and letting it stand as a model's newest result would
    replace a real measurement with an unresolved question about the harness. It is rejected rather
    than dropped -- the cell names the flag and links the run -- and a caller that wants to see it
    anyway clears this."""

    cohort: CohortMode = CohortMode.LATEST_VALID
    cohort_version: str | None = None
    panel: tuple[str, ...] | None = None
    completeness: Completeness = Completeness.ANY
    filters: Mapping[str, str] = field(default_factory=dict)
    model_query: str | None = None


@dataclass(frozen=True)
class Rejection:
    """One measurement the request excluded, and why -- so an empty cell can be explained."""

    model: str
    benchmark: str
    run_id: str
    reason: str


@dataclass(frozen=True)
class Selection:
    """The chosen measurement per (model, benchmark), plus what was rejected on the way."""

    cells: Mapping[str, Mapping[str, Measurement]]
    rejections: tuple[Rejection, ...]
    benchmarks: tuple[str, ...]


@dataclass(frozen=True)
class MetricProtocol:
    """The headline metric and uncertainty model for a benchmark column."""

    metric: str
    kind: MetricKind
    identity: str | None = None
    num_fewshot: int | None = None


@dataclass(frozen=True)
class LegacyMetric:
    """The newest inferred metric for a benchmark without a declaration."""

    created_at: str
    run_id: str
    metric: str


def effective_protocol(measurement: Measurement) -> MetricProtocol:
    """Resolve a measurement's declared protocol or its legacy inferred protocol."""
    if measurement.declared and measurement.protocol_metric is not None and measurement.protocol_kind is not None:
        return MetricProtocol(
            metric=canonical_metric_name(measurement.protocol_metric, measurement.benchmark),
            kind=measurement.protocol_kind,
            identity=measurement.protocol_identity,
            num_fewshot=measurement.num_fewshot,
        )
    return MetricProtocol(
        metric=canonical_metric_name(measurement.metric, measurement.benchmark),
        kind=measurement.kind,
        num_fewshot=measurement.num_fewshot,
    )


def declared_protocols(measurements: Iterable[Measurement]) -> Mapping[str, MetricProtocol]:
    """Prefer the newest identified corpus; unknown identities cannot erase its constraints."""
    newest: dict[str, Measurement] = {}
    for measurement in measurements:
        current = newest.get(measurement.benchmark)
        if measurement.declared and (
            current is None
            or (measurement.protocol_identity is not None, measurement.created_at)
            > (current.protocol_identity is not None, current.created_at)
        ):
            newest[measurement.benchmark] = measurement
    return {
        benchmark: effective_protocol(measurement)
        for benchmark, measurement in newest.items()
        if measurement.protocol_metric is not None and measurement.protocol_kind is not None
    }


def matches_protocol(measurement: Measurement, protocol: MetricProtocol) -> bool:
    """Admit historical scores by metric and shots when their corpus identity is unknown."""
    observed = effective_protocol(measurement)
    if (observed.metric, observed.kind) != (protocol.metric, protocol.kind):
        return False
    if (
        observed.num_fewshot is not None
        and protocol.num_fewshot is not None
        and observed.num_fewshot != protocol.num_fewshot
    ):
        return False
    # Historical Evalchemy records predate corpus identities. Preserve their comparisons without
    # weakening the identity check between two runs that both declare their corpus.
    return observed.identity is None or protocol.identity is None or observed.identity == protocol.identity


def _admission_reason(measurement: Measurement, request: SelectionRequest) -> str | None:
    """Why ``measurement`` is inadmissible under ``request``, or None when it is admissible."""
    if measurement.status not in request.statuses:
        return f"status {measurement.status.value}"
    if ResultFlag.NO_ITEMS in measurement.flags:
        return "no item count"
    excluded = sorted(flag.value for flag in measurement.flags & request.exclude_flags)
    if excluded:
        return f"flagged {', '.join(excluded)}"
    rate = measurement.coverage.rate
    if rate is not None and rate < request.min_coverage:
        return f"coverage {rate:.3f} below {request.min_coverage:.2f}"
    benchmark_rate = measurement.coverage.benchmark_rate
    if benchmark_rate is not None and benchmark_rate < request.min_benchmark_coverage:
        return f"benchmark coverage {benchmark_rate:.3f} below {request.min_benchmark_coverage:.2f}"
    if benchmark_rate is None and measurement.item_cap is not None:
        return "capped run with unreported benchmark size"
    if request.cohort is CohortMode.SINGLE_COHORT and measurement.version != request.cohort_version:
        return f"cohort {measurement.version}"
    return None


def matches_filters(model: str, metadata: Mapping[str, str], request: SelectionRequest) -> bool:
    """Whether a run belongs to ``request``'s slice, by model name and run metadata.

    Takes the model name and metadata rather than a :class:`Measurement` so a caller can apply the
    same predicate to a run that produced no measurement at all -- which is how an empty cell gets a
    reason instead of being silently dropped.
    """
    if request.model_query and request.model_query.lower() not in model.lower():
        return False
    return all(metadata.get(key) == value for key, value in request.filters.items() if value)


def select(
    measurements: Iterable[Measurement],
    request: SelectionRequest,
    metadata: Mapping[str, Mapping[str, str]] | None = None,
    protocols: Mapping[str, MetricProtocol] | None = None,
) -> Selection:
    """Choose one measurement per (model, benchmark) under ``request``.

    ``metadata`` supplies each run's filterable properties keyed by run id (accelerator, backend, user
    and so on), so metadata filtering stays a property of the request rather than of the measurement.
    """
    measurements = list(measurements)
    metadata = metadata or {}
    protocols = declared_protocols(measurements) if protocols is None else protocols
    legacy_metrics: dict[str, LegacyMetric] = {}
    for measurement in measurements:
        if measurement.benchmark in protocols:
            continue
        current = legacy_metrics.get(measurement.benchmark)
        candidate = LegacyMetric(measurement.created_at, measurement.run_id, effective_protocol(measurement).metric)
        if current is None or (candidate.created_at, candidate.run_id) > (current.created_at, current.run_id):
            legacy_metrics[measurement.benchmark] = candidate
    chosen: dict[str, dict[str, Measurement]] = {}
    rejections: list[Rejection] = []
    for measurement in measurements:
        if not matches_filters(measurement.model, metadata.get(measurement.run_id, {}), request):
            continue
        if request.panel is not None and measurement.benchmark not in request.panel:
            continue
        protocol = protocols.get(measurement.benchmark)
        effective = effective_protocol(measurement)
        metric = effective.metric
        kind = effective.kind
        if protocol is not None and not matches_protocol(measurement, protocol):
            if metric != protocol.metric:
                reason = f"metric {metric} differs from declared {protocol.metric}"
            elif kind != protocol.kind:
                reason = f"metric kind {kind.value} differs from declared {protocol.kind.value}"
            elif (
                effective.identity is not None
                and protocol.identity is not None
                and effective.identity != protocol.identity
            ):
                reason = "corpus identity differs from declared protocol"
            else:
                reason = f"few-shot count {effective.num_fewshot} differs from declared {protocol.num_fewshot}"
            rejections.append(
                Rejection(
                    model=measurement.model,
                    benchmark=measurement.benchmark,
                    run_id=measurement.run_id,
                    reason=reason,
                )
            )
            continue
        legacy_metric = legacy_metrics.get(measurement.benchmark)
        if protocol is None and legacy_metric is not None and metric != legacy_metric.metric:
            rejections.append(
                Rejection(
                    model=measurement.model,
                    benchmark=measurement.benchmark,
                    run_id=measurement.run_id,
                    reason=f"metric {metric} differs from current {legacy_metric.metric}",
                )
            )
            continue
        reason = _admission_reason(measurement, request)
        if reason is not None:
            rejections.append(
                Rejection(
                    model=measurement.model,
                    benchmark=measurement.benchmark,
                    run_id=measurement.run_id,
                    reason=reason,
                )
            )
            continue
        current = chosen.setdefault(measurement.model, {}).get(measurement.benchmark)
        if current is None or (measurement.created_at or "") > (current.created_at or ""):
            chosen[measurement.model][measurement.benchmark] = measurement

    benchmarks = tuple(sorted({name for cells in chosen.values() for name in cells}))
    panel = request.panel if request.panel is not None else benchmarks
    if request.completeness is Completeness.COMPLETE_PANEL:
        chosen = {model: cells for model, cells in chosen.items() if covers_panel(cells, panel)}
    return Selection(cells=chosen, rejections=tuple(rejections), benchmarks=benchmarks)


def covers_panel(cells: Mapping[str, Measurement], panel: Sequence[str]) -> bool:
    return all(name in cells for name in panel)
