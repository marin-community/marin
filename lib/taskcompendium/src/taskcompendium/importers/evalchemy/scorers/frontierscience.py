# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score FrontierScience Research with the Appendix B rubric."""

import re
from decimal import Decimal
from pathlib import Path
from typing import Any

from verifyit.grade import GradingInfraError, InvalidTask, Reward, infra_error, invalid_task, scored, write_reward
from verifyit.modes.grade_judge import judge_reply
from verifyit.spec import JudgeSpec, parse_spec

PASS_RATE = "pass_rate"
RUBRIC_POINTS = "rubric_points"
MAX_RUBRIC_POINTS = Decimal(10)
PASS_THRESHOLD = Decimal(7)
POINTS_PREFIX = "POINTS:"
VERDICT_PREFIX = "VERDICT:"
_DECIMAL_PATTERN = re.compile(r"[0-9]+(?:\.[0-9]+)?")
_TRAILING_TOTAL_PATTERN = re.compile(rf"\s*=\s*{_DECIMAL_PATTERN.pattern}\s*$")


def _research_score(points: Decimal, **detail: Any) -> Reward:
    passed = float(points >= PASS_THRESHOLD)
    return scored(passed, **detail, metrics={PASS_RATE: passed, RUBRIC_POINTS: float(points)})


def _parse_points_line(preceding_lines: list[str], detail: dict[str, Any]) -> tuple[Decimal, ...]:
    non_empty = [line.strip() for line in preceding_lines if line.strip()]
    points_lines = [line for line in non_empty if line.startswith(POINTS_PREFIX)]
    if len(points_lines) != 1 or points_lines[0] != non_empty[-1]:
        raise GradingInfraError("judge must place a single POINTS line directly before VERDICT", **detail)
    expression = points_lines[0].removeprefix(POINTS_PREFIX).strip()
    # Judges sometimes echo "= <total>" at the end of the sum; drop a valid trailing total before summing terms.
    expression = _TRAILING_TOTAL_PATTERN.sub("", expression)
    parts = re.split(r"\s*\+\s*", expression) if expression else []
    if not parts or not all(_DECIMAL_PATTERN.fullmatch(part) for part in parts):
        raise GradingInfraError("judge POINTS line must list non-negative decimal terms separated by +", **detail)
    return tuple(Decimal(part) for part in parts)


def grade_research(judge: JudgeSpec, response: str) -> Reward:
    """Sum the judge's itemized POINTS and pass answers earning at least seven out of ten."""
    if not response.strip():
        return _research_score(Decimal(0), reason="no_output")

    prompt = judge.prompt_template.format(question=judge.question, reference=judge.references[0], candidate=response)
    reply = judge_reply(judge, [{"role": "user", "content": prompt}])
    detail = {**reply.detail, "completion": reply.text}
    lines = reply.text.strip().splitlines()
    verdicts = [line.strip() for line in lines if line.strip().startswith(VERDICT_PREFIX)]
    if len(verdicts) != 1 or verdicts[0] != lines[-1].strip():
        raise GradingInfraError("judge must end with a single Research verdict", **detail)
    verdict_value = verdicts[0].removeprefix(VERDICT_PREFIX)
    if not verdict_value.startswith(" ") or not _DECIMAL_PATTERN.fullmatch(verdict_value[1:]):
        raise GradingInfraError("judge must return a non-negative decimal Research verdict", **detail)
    claimed_points = Decimal(verdict_value[1:])
    terms = _parse_points_line(lines[:-1], detail)
    points = sum(terms, Decimal(0))
    if points > MAX_RUBRIC_POINTS:
        raise GradingInfraError("judge itemized Research rubric points must sum to between 0 and 10", **detail)
    detail["points_terms"] = [str(term) for term in terms]
    detail["claimed_verdict"] = str(claimed_points)
    if points != claimed_points:
        detail["arithmetic_corrected"] = True
    return _research_score(points, **detail, verdict=verdicts[0])


if __name__ == "__main__":
    try:
        judge = parse_spec(Path("/tests/judge.toml").read_text())
        assert isinstance(judge, JudgeSpec)
        result = grade_research(judge, Path("/app/answer.txt").read_text())
    except InvalidTask as error:
        result = invalid_task(str(error))
    except GradingInfraError as error:
        result = infra_error(str(error), **error.detail)
    write_reward(Path("/app"), result)
