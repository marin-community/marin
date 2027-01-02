# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reduce completed validation receipts and pinned seed evidence by task family."""

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from pydantic import TypeAdapter
from taskcompendium.models import TextMessage, task_subset

from taskforge.model.content_hash import digest
from taskforge.model.quality import QualityStatus, TaskQuality
from taskforge.model.workpiece import Generated, Workpiece
from taskforge.stages.quality import words

MIN_SEED_CAPACITY = 50_000
MIN_DUPLICATE_SAMPLE = 1_000
FIRST_SENTENCE = re.compile(r"(?<=[.?!])\s+|\n")


class Axis(StrEnum):
    FIRST_SENTENCE = "first_sentence"
    TURN_ROLES = "turn_roles"
    RULE = "rule"
    KEY_POSITION = "key_position"
    NUMERIC_KEY_RANK = "numeric_key_rank"
    KEY_LENGTH_RANK = "key_length_rank"


@dataclass(frozen=True, slots=True)
class SeedAssignment:
    """Immutable selection recorded by the program's proposal driver."""

    input_id: str
    seed_id: str
    category: str
    rule: str = ""


@dataclass(frozen=True, slots=True)
class SeedPoolEvidence:
    """Aggregates from the licensed, holdout-screened corpus and its duplicate sample."""

    distinct_eligible: int
    eligible_by_category: Mapping[str, int]
    sample_size: int
    near_duplicate_seeds: int
    method: str
    evidence_uri: str


@dataclass(frozen=True, slots=True)
class FamilyPolicy:
    family: str
    assignments: tuple[SeedAssignment, ...]
    category_quota: Mapping[str, int]
    seed_pool: SeedPoolEvidence
    max_mode_share: Mapping[Axis, float] = field(default_factory=dict)
    near_duplicate_limit: float | None = None
    minimum_seed_capacity: int | None = MIN_SEED_CAPACITY

    def __post_init__(self) -> None:
        if not self.family or any(not assignment.seed_id for assignment in self.assignments):
            raise ValueError("A family manifest requires its family and seed identifiers")
        if len({assignment.input_id for assignment in self.assignments}) != len(self.assignments):
            raise ValueError(f"Repeated input ID in {self.family}")
        if any(category not in self.category_quota for category in self.seed_pool.eligible_by_category):
            raise ValueError(f"Seed census for {self.family} includes an undeclared category")
        if any(needed < 0 for needed in self.category_quota.values()):
            raise ValueError(f"Negative category quota for {self.family}")
        if any(not 0 < share <= 1 for share in self.max_mode_share.values()):
            raise ValueError(f"Invalid maximum mode share for {self.family}")
        if self.near_duplicate_limit is not None and not 0 <= self.near_duplicate_limit <= 1:
            raise ValueError(f"Invalid near-duplicate limit for {self.family}")
        if self.minimum_seed_capacity is not None and self.minimum_seed_capacity < MIN_DUPLICATE_SAMPLE:
            raise ValueError(f"Minimum seed capacity for {self.family} must cover its duplicate sample")
        pool = self.seed_pool
        if (
            not 0 <= pool.near_duplicate_seeds <= pool.sample_size <= pool.distinct_eligible
            or sum(pool.eligible_by_category.values()) != pool.distinct_eligible
            or any(count < 0 for count in pool.eligible_by_category.values())
            or not pool.method
            or not pool.evidence_uri
        ):
            raise ValueError(f"Inconsistent seed census for {self.family}")


@dataclass(frozen=True, slots=True)
class CheckReport:
    status: QualityStatus
    counts: Mapping[QualityStatus, int]
    offending_workpiece_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CohortFinding:
    check: str
    status: QualityStatus
    detail: str
    offending_workpiece_ids: tuple[str, ...]
    missing_input_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class FamilyQuality:
    family: str
    task_count: int
    checks: Mapping[str, CheckReport]
    cohort_findings: tuple[CohortFinding, ...]
    mode_histograms: Mapping[Axis, Mapping[str, int]]
    category_counts: Mapping[str, int]
    seed_pool: SeedPoolEvidence | None = None
    near_duplicate_rate: float | None = None
    grader_probes: Mapping[str, CheckReport] = field(default_factory=dict)


FAMILY_POLICIES = TypeAdapter(tuple[FamilyPolicy, ...])
FAMILY_QUALITY = TypeAdapter(tuple[FamilyQuality, ...])


def modes(workpiece: Workpiece, assignment: SeedAssignment | None) -> tuple[tuple[Axis, str], ...]:
    """Bucket normalized opening words, turn roles, seed rule and one-based option ranks."""
    if workpiece.submission is None:
        return ()
    result = []
    events = workpiece.submission.task.context.events
    if events:
        result.append(
            (
                Axis.TURN_ROLES,
                "|".join(event.role if isinstance(event, TextMessage) else event.type for event in events),
            )
        )
    prompt = next((event.content for event in events if isinstance(event, TextMessage) and event.role == "user"), "")
    first_sentence = FIRST_SENTENCE.split(prompt.strip(), maxsplit=1)[0]
    tokens = tuple("#" if word.isnumeric() else word for word in words(first_sentence)[:16])
    if tokens:
        result.append((Axis.FIRST_SENTENCE, digest(tokens)[:16]))
    if assignment is not None and assignment.rule:
        result.append((Axis.RULE, assignment.rule))

    quality = final_quality(workpiece)
    if quality is not None and (choice := quality.choice) is not None:
        result.append((Axis.KEY_POSITION, str(choice.key_index + 1)))
        if choice.numeric_key_rank is not None:
            result.append((Axis.NUMERIC_KEY_RANK, str(choice.numeric_key_rank + 1)))
        key_words = choice.word_counts[choice.key_index]
        position = (
            "tied" if choice.word_counts.count(key_words) > 1 else str(sorted(choice.word_counts).index(key_words) + 1)
        )
        result.append((Axis.KEY_LENGTH_RANK, position))
    return tuple(result)


def final_quality(workpiece: Workpiece) -> TaskQuality | None:
    submission = workpiece.submission
    if submission is None:
        return None
    latest = workpiece.evidence_for(submission)
    return latest.quality if latest is not None else None


def check_report(observations: Sequence[tuple[str, QualityStatus]]) -> CheckReport:
    counts = Counter(status for _, status in observations)
    order = (QualityStatus.FAIL, QualityStatus.FLAGGED, QualityStatus.UNMEASURED, QualityStatus.PASS)
    status = next((value for value in order if counts[value]), QualityStatus.NOT_APPLICABLE)
    failures = tuple(sorted(workpiece_id for workpiece_id, outcome in observations if outcome is QualityStatus.FAIL))
    return CheckReport(status, dict(counts), failures)


def check_reports(workpieces: Sequence[Workpiece]) -> dict[str, CheckReport]:
    receipts = []
    for workpiece in workpieces:
        quality = final_quality(workpiece)
        results = {check.check.value: check.status for check in quality.checks} if quality is not None else {}
        receipts.append((workpiece.id, results))
    names = sorted({name for _, results in receipts for name in results})
    if not names:
        return {
            "validation_receipt": CheckReport(QualityStatus.UNMEASURED, {QualityStatus.UNMEASURED: len(receipts)}, ())
        }
    return {
        name: check_report([(key, results.get(name, QualityStatus.UNMEASURED)) for key, results in receipts])
        for name in names
    }


def replay_reports(workpieces: Sequence[Workpiece]) -> dict[str, CheckReport]:
    observations: dict[str, list[tuple[str, QualityStatus]]] = defaultdict(list)
    for workpiece in workpieces:
        if (quality := final_quality(workpiece)) is not None:
            for probe in quality.replay:
                observations[probe.probe].append((workpiece.id, probe.status))
    return {name: check_report(results) for name, results in sorted(observations.items())}


def cohort_finding(check: str, passed: bool, detail: str, ids: Iterable[str] = ()) -> CohortFinding:
    return CohortFinding(
        check,
        QualityStatus.PASS if passed else QualityStatus.FAIL,
        detail,
        tuple(sorted(set(ids))) if not passed else (),
    )


def pool_findings(policy: FamilyPolicy, category: Mapping[str, Sequence[str]]) -> tuple[CohortFinding, ...]:
    pool = policy.seed_pool

    def sample_finding() -> CohortFinding:
        enough = pool.sample_size >= MIN_DUPLICATE_SAMPLE
        within = (
            policy.near_duplicate_limit is None
            or pool.near_duplicate_seeds <= policy.near_duplicate_limit * pool.sample_size
        )
        return cohort_finding(
            "seed_near_duplicates",
            enough and within,
            f"{pool.near_duplicate_seeds}/{pool.sample_size} sampled seeds ({pool.method})",
        )

    deficient = tuple(
        name
        for name, quota in policy.category_quota.items()
        if pool.eligible_by_category.get(name, 0) < quota or len(category.get(name, ())) < quota
    )
    return (
        cohort_finding(
            "seed_capacity",
            policy.minimum_seed_capacity is None or pool.distinct_eligible >= policy.minimum_seed_capacity,
            str(pool.distinct_eligible),
        ),
        cohort_finding(
            "category_quotas",
            not deficient,
            ", ".join(sorted(deficient)),
            (task for name in deficient for task in category.get(name, ())),
        ),
        sample_finding(),
    )


def source_id(workpiece: Workpiece) -> str:
    """Return the proposal or source-task identity that exists before execution."""
    origin = workpiece.origin
    if isinstance(origin, Generated):
        return origin.proposal.header.id
    return origin.source.task.id


def summarize_family(family: str, workpieces: Sequence[Workpiece], policy: FamilyPolicy | None) -> FamilyQuality:
    assignments = {assignment.input_id: assignment for assignment in policy.assignments} if policy else {}
    measures: dict[Axis, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    categories: dict[str, list[str]] = defaultdict(list)
    for workpiece in workpieces:
        assignment = assignments.get(source_id(workpiece))
        if assignment is not None and workpiece.submission is not None:
            categories[assignment.category].append(workpiece.id)
        for axis, value in modes(workpiece, assignment):
            measures[axis][value].append(workpiece.id)
    findings = (CohortFinding("seed_pool", QualityStatus.UNMEASURED, "no seed manifest", ()),)
    if policy is not None:
        missing = set(assignments) - {source_id(workpiece) for workpiece in workpieces}
        concentration = []
        for axis, limit in sorted(policy.max_mode_share.items()):
            values = measures.get(axis, {})
            total = sum(map(len, values.values()))
            if not total:
                concentration.append(CohortFinding(f"{axis}_concentration", QualityStatus.UNMEASURED, "no modes", ()))
                continue
            over = {value for value, ids in values.items() if len(ids) / total > limit}
            concentration.append(
                cohort_finding(
                    f"{axis}_concentration",
                    not over,
                    f"maximum share {limit:.3f}",
                    (task for value in over for task in values[value]),
                )
            )
        findings = (
            CohortFinding(
                "covered_assignments",
                QualityStatus.FAIL if missing else QualityStatus.PASS,
                f"{len(missing)} missing receipts",
                (),
                tuple(sorted(missing)),
            ),
            *pool_findings(policy, categories),
            *concentration,
        )
    pool = policy.seed_pool if policy is not None else None
    return FamilyQuality(
        family,
        len(workpieces),
        check_reports(workpieces),
        findings,
        {axis: {value: len(ids) for value, ids in sorted(values.items())} for axis, values in sorted(measures.items())},
        {name: len(ids) for name, ids in sorted(categories.items())},
        pool,
        pool.near_duplicate_seeds / pool.sample_size if pool is not None and pool.sample_size else None,
        grader_probes=replay_reports(workpieces),
    )


def summarize_quality(workpieces: Iterable[Workpiece], policies: Sequence[FamilyPolicy]) -> tuple[FamilyQuality, ...]:
    by_family = {policy.family: policy for policy in policies}
    by_id = {assignment.input_id: policy.family for policy in policies for assignment in policy.assignments}
    if len(by_family) != len(policies) or len(by_id) != sum(len(policy.assignments) for policy in policies):
        raise ValueError("A quality manifest must cover each family and input at most once")
    grouped: dict[str, list[Workpiece]] = {family: [] for family in by_family}
    seen = set()
    for workpiece in workpieces:
        if workpiece.id in seen:
            raise ValueError(f"Duplicate workpiece receipt: {workpiece.id}")
        seen.add(workpiece.id)
        source = task_subset(workpiece.submission.task) if workpiece.submission is not None else "unsubmitted"
        grouped.setdefault(by_id.get(source_id(workpiece), source), []).append(workpiece)
    return tuple(summarize_family(family, items, by_family.get(family)) for family, items in sorted(grouped.items()))
