# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mode ifeval: the answer file is checked against the IFEval constraints the spec lists.

The detail records each constraint's verdict. ``IfevalAggregation.ALL`` scores one only when every
constraint holds; ``IfevalAggregation.FRACTION`` scores the share that hold. An unknown constraint
raises ``InvalidTask`` before the candidate is read.
"""

from collections.abc import Mapping
from pathlib import Path

from verifyit.grade import (
    InvalidTask,
    Reward,
    empty_output_policy,
    read_output,
    scored,
)
from verifyit.modes.ifeval import CONSTRAINTS, Check
from verifyit.spec import Constraint, EmptyOutputPolicy, IfevalAggregation, IfevalSpec


def resolve_checks(
    constraints: tuple[Constraint, ...], registry: Mapping[str, Check] | None = None
) -> list[tuple[Constraint, Check]]:
    if not constraints:
        raise InvalidTask("ifeval spec lists no constraints")
    checks = CONSTRAINTS
    if registry is not None:
        if set(registry) & set(CONSTRAINTS) or any(not callable(check) for check in registry.values()):
            raise InvalidTask("custom ifeval checks must be callable and use distinct names")
        checks = {**CONSTRAINTS, **registry}
    unknown = sorted({c.name for c in constraints} - set(checks))
    if unknown:
        raise InvalidTask(f"unknown ifeval constraints: {unknown}")
    return [(c, checks[c.name]) for c in constraints]


def grade(spec: IfevalSpec, tests_dir: Path, workspace: Path) -> Reward:
    checks = resolve_checks(spec.constraints)
    text = read_output(spec, workspace)
    if text is None:
        return scored(0.0, reason="no_output")

    return _grade_checks(checks, text, spec.aggregation)


def validate_ifeval(spec: IfevalSpec) -> None:
    empty_output_policy(spec)
    resolve_checks(spec.constraints)


def grade_ifeval_candidate(spec: IfevalSpec, candidate: str, *, registry: Mapping[str, Check] | None = None) -> Reward:
    """Grade prepared text with optional additional trusted, process-local checks."""
    checks = resolve_checks(spec.constraints, registry)
    policy = empty_output_policy(spec)
    if not isinstance(candidate, str):
        raise InvalidTask("ifeval candidate must be text")
    if not candidate.strip() and policy is EmptyOutputPolicy.ZERO:
        return scored(0.0, reason="no_output")
    return _grade_checks(checks, candidate, spec.aggregation)


def _grade_checks(checks: list[tuple[Constraint, Check]], text: str, aggregation: IfevalAggregation) -> Reward:
    results = []
    for constraint, check in checks:
        try:
            passed, detail = check(text, constraint.params)
        except Exception as error:
            passed, detail = False, f"{type(error).__name__}: {error}"
        if type(passed) is not bool or not isinstance(detail, str):
            raise RuntimeError("ifeval check returned an invalid result")
        results.append({"name": constraint.name, "passed": passed, "detail": detail})
    failed = [result["name"] for result in results if not result["passed"]]
    satisfied = len(results) - len(failed)
    passed = not failed
    reward = satisfied / len(results) if aggregation is IfevalAggregation.FRACTION else float(passed)
    return scored(reward, passed=passed, satisfied=satisfied, total=len(results), constraints=results, failed=failed)
