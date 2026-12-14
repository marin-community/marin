# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Identify possible ShellSim compatibility gaps in SWE-smith control output."""

import re
from dataclasses import asdict, dataclass, field

from taskcompendium.grading_result import GradeResult

from experiments.post_training.task_curation.swesmith_shellsim import Control

ANSI_COLOR = re.compile(r"\x1b\[[0-9;]*m")
# A failed test can expose a project bug or a missing dependency. These are
# diagnostic signatures, independent of the control verdict.
ATTRIBUTE = re.compile(
    r"""AttributeError: (?:module |type object )?['"]([\w.]+)['"](?: object)? has no attribute ['"](\w+)['"]"""
)
IMPORT = re.compile(r"""ImportError: cannot import name ['"](\w+)['"] from ['"]([\w.]+)['"]""")
MODULE = re.compile(r"""(?:ModuleNotFoundError|ImportError): No module named ['"]?([\w.]+)""")
WASI = re.compile(r"unknown import: `(wasi[\w]*::[\w-]+)`")
COMMAND = re.compile(r"(?:^|\s)([\w./+-]+): (?:command not found|not implemented in shellsim)\s*$")
UNAVAILABLE = re.compile(r"\b(NotImplementedError|ImportError)(?::\s*(.*)|$)")
ENOSYS = re.compile(
    r"\bENOSYS\b|OSError: \[Errno (?:38|52)\] (?:Function not implemented|Not implemented)", re.IGNORECASE
)
MAX_EXAMPLE = 240


def _signature(line: str) -> str | None:
    if match := WASI.search(line):
        return match[1]
    if match := COMMAND.search(line):
        return f"command:{match[1]}"
    if match := ATTRIBUTE.search(line):
        return f"python:{match[1]}.{match[2]}"
    if match := IMPORT.search(line):
        return f"python:{match[2]}.{match[1]}"
    if match := MODULE.search(line):
        return f"python:{match[1]}"
    if ENOSYS.search(line):
        return "errno:ENOSYS"
    if match := UNAVAILABLE.search(line):
        return f"python:{match[1]}:{(match[2] or "")[:MAX_EXAMPLE]}".rstrip(":")
    return None


def compatibility_signals(grade: GradeResult) -> dict[str, str]:
    """Keep one bounded diagnostic line per signature."""
    signals = {}
    for output in (grade.error, grade.diagnostics.get("stderr"), grade.diagnostics.get("stdout")):
        for line in ANSI_COLOR.sub("", output or "").splitlines():
            if signature := _signature(line):
                signals.setdefault(signature, line.strip()[-MAX_EXAMPLE:])
    return signals


@dataclass(frozen=True)
class Example:
    task_id: str
    repository: str
    control: Control
    message: str


@dataclass
class Impact:
    example: Example
    tasks: set[str] = field(default_factory=set)
    repositories: set[str] = field(default_factory=set)


def record_gaps(
    impacts: dict[str, Impact], task_id: str, repository: str, control: Control, signals: dict[str, str]
) -> None:
    """Count a task once across repeated controls and prefer an oracle reproducer."""
    for signature, message in signals.items():
        example = Example(task_id, repository, control, message)
        if signature not in impacts:
            impacts[signature] = Impact(example)
        impact = impacts[signature]
        impact.tasks.add(task_id)
        impact.repositories.add(repository)
        if control == Control.ORACLE and impact.example.control != Control.ORACLE:
            impact.example = example


def compatibility_report(impacts: dict[str, Impact]) -> list[dict]:
    """Rank candidate gaps by distinct tasks, then repositories."""
    return [
        dict(
            signature=signature,
            tasks=len(impact.tasks),
            repositories=len(impact.repositories),
            example=asdict(impact.example),
        )
        for signature, impact in sorted(
            impacts.items(), key=lambda pair: (-len(pair[1].tasks), -len(pair[1].repositories), pair[0])
        )
    ]
