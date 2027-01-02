# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mode format_regex: the answer carries lines matching a declared format pattern.

Each pattern is compiled with Python's regular-expression syntax and searched within a line.
A line matches when any declared pattern matches it, and a reply passes when at least
``min_matches`` lines match. A blank answer fails closed, and malformed patterns or a
nonpositive threshold are task defects rather than silent zeros.
"""

import re
from pathlib import Path

from verifyit.grade import InvalidTask, Reward, empty_output_policy, read_output, scored
from verifyit.spec import FormatRegexSpec

MALFORMED_VERIFIER_DATA = "malformed_verifier_data"
FORMAT_MATCH = "format_match"
NO_FORMAT_MATCH = "no_format_match"
NO_ANSWER = "no_answer"


def compiled_patterns(spec: FormatRegexSpec) -> tuple[re.Pattern[str], ...]:
    """The compiled patterns, rejecting a malformed or vacuous specification."""
    if not isinstance(spec.patterns, (tuple, list)) or not spec.patterns:
        raise InvalidTask(f"{MALFORMED_VERIFIER_DATA}: format_regex needs at least one pattern")
    if isinstance(spec.min_matches, bool) or not isinstance(spec.min_matches, int) or spec.min_matches < 1:
        raise InvalidTask(f"{MALFORMED_VERIFIER_DATA}: min_matches must be a positive integer")
    compiled = []
    for pattern in spec.patterns:
        if not isinstance(pattern, str) or not pattern:
            raise InvalidTask(f"{MALFORMED_VERIFIER_DATA}: format patterns must be nonempty strings")
        try:
            regex = re.compile(pattern)
        except re.error as error:
            raise InvalidTask(f"{MALFORMED_VERIFIER_DATA}: invalid format pattern {pattern!r}: {error}") from error
        if regex.search("") is not None:
            raise InvalidTask(f"{MALFORMED_VERIFIER_DATA}: format pattern {pattern!r} matches an empty line")
        compiled.append(regex)
    return tuple(compiled)


def validate_format_regex(spec: FormatRegexSpec) -> None:
    """Reject a specification whose patterns cannot describe a line-format contract."""
    empty_output_policy(spec)
    compiled_patterns(spec)


def matching_lines(text: str, patterns: tuple[re.Pattern[str], ...]) -> int:
    """The number of lines matched by at least one pattern."""
    return sum(any(pattern.search(line) for pattern in patterns) for line in text.splitlines())


def grade_format_regex_candidate(spec: FormatRegexSpec, candidate: str) -> Reward:
    """Score one answer that the caller extracted from its submission format."""
    validate_format_regex(spec)
    if not isinstance(candidate, str):
        raise InvalidTask("format_regex candidate must be text")
    if not candidate.strip():
        return scored(0.0, reason=NO_ANSWER)
    matched = matching_lines(candidate, compiled_patterns(spec))
    passed = matched >= spec.min_matches
    return scored(
        float(passed),
        reason=FORMAT_MATCH if passed else NO_FORMAT_MATCH,
        matching_lines=matched,
        min_matches=spec.min_matches,
        passed=passed,
    )


def grade(spec: FormatRegexSpec, _tests_dir: Path, workspace: Path) -> Reward:
    validate_format_regex(spec)
    answer = read_output(spec, workspace)
    if answer is None:
        return scored(0.0, reason="no_output")
    return grade_format_regex_candidate(spec, answer)
