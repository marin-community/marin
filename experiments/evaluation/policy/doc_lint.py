# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Evidence and public-link linting for evaluation policy documentation."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

_EVIDENCE_SECTIONS = frozenset({"known limitations", "known caveats"})
_INTERNAL_EVIDENCE_KINDS = frozenset({"echo", "evaldash", "run_id", "issue", "pr", "other"})
_PRIVATE_BODY_RE = re.compile(r"(?:https?://[^\s)\]>]*marina\.oa\.dev[^\s)\]>]*|\b(?:s3|gs)://[^\s`\"')\]>]+)")
_MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\([^)\s]+\)")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


class EvidenceViolationKind(StrEnum):
    """Category of evidence or public-link violation in a documentation file."""

    INTERNAL_EVIDENCE_SCHEMA = "internal_evidence_schema"
    PRIVATE_LINK = "private_link"
    UNSUBSTANTIATED_CAVEAT = "unsubstantiated_caveat"


@dataclass(frozen=True)
class EvidenceViolation:
    """One evidence or public-link rule failure in a documentation file."""

    kind: EvidenceViolationKind
    message: str


def _check_internal_evidence(frontmatter: Mapping[str, Any]) -> list[EvidenceViolation]:
    raw_internal = frontmatter.get("internal_evidence")
    if raw_internal is None:
        return []
    if not isinstance(raw_internal, list):
        return [
            EvidenceViolation(
                kind=EvidenceViolationKind.INTERNAL_EVIDENCE_SCHEMA,
                message="internal_evidence frontmatter must be a list of mappings",
            )
        ]
    violations: list[EvidenceViolation] = []
    for index, entry in enumerate(raw_internal):
        if not isinstance(entry, Mapping):
            violations.append(
                EvidenceViolation(
                    kind=EvidenceViolationKind.INTERNAL_EVIDENCE_SCHEMA,
                    message=f"internal_evidence[{index}] must be a mapping",
                )
            )
            continue
        kind = entry.get("kind")
        if kind not in _INTERNAL_EVIDENCE_KINDS:
            violations.append(
                EvidenceViolation(
                    kind=EvidenceViolationKind.INTERNAL_EVIDENCE_SCHEMA,
                    message=f"internal_evidence[{index}].kind {kind!r} not in {sorted(_INTERNAL_EVIDENCE_KINDS)}",
                )
            )
        if not (entry.get("url") or entry.get("ref")):
            violations.append(
                EvidenceViolation(
                    kind=EvidenceViolationKind.INTERNAL_EVIDENCE_SCHEMA,
                    message=f"internal_evidence[{index}] must specify 'url' or 'ref'",
                )
            )
    return violations


def _iter_unfenced_lines(body: str) -> list[str]:
    lines: list[str] = []
    in_fence = False
    for line in body.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            lines.append("")
            continue
        if not in_fence:
            lines.append(line)
    return lines


def _check_private_urls(unfenced_lines: list[str]) -> list[EvidenceViolation]:
    violations: list[EvidenceViolation] = []
    for line in unfenced_lines:
        for match in _PRIVATE_BODY_RE.finditer(line):
            violations.append(
                EvidenceViolation(
                    kind=EvidenceViolationKind.PRIVATE_LINK,
                    message=(
                        f"private link {match.group(0)!r} in public doc body; move to internal_evidence frontmatter "
                        "and cite a public code, GitHub, or release artifact link in the body"
                    ),
                )
            )
    return violations


def _check_caveat_citations(unfenced_lines: list[str]) -> list[EvidenceViolation]:
    violations: list[EvidenceViolation] = []
    current_h2: str | None = None
    active_bullet: list[str] | None = None

    def flush_bullet() -> None:
        nonlocal active_bullet
        if active_bullet is None or current_h2 is None:
            active_bullet = None
            return
        bullet_text = " ".join(active_bullet)
        if _MARKDOWN_LINK_RE.search(bullet_text) is None:
            preview = bullet_text[:72] + ("..." if len(bullet_text) > 72 else "")
            violations.append(
                EvidenceViolation(
                    kind=EvidenceViolationKind.UNSUBSTANTIATED_CAVEAT,
                    message=(
                        f"unsubstantiated bullet under {current_h2!r}: {preview!r}; "
                        "add a public code, PR/issue, measurement, or paper citation"
                    ),
                )
            )
        active_bullet = None

    for line in unfenced_lines:
        stripped = line.strip()
        heading = _HEADING_RE.match(line)
        if heading is not None:
            flush_bullet()
            level = len(heading.group(1))
            if level <= 2:
                current_h2 = heading.group(2).strip() if level == 2 else None
            continue

        if current_h2 is not None and current_h2.lower() in _EVIDENCE_SECTIONS:
            if line.startswith("- "):
                flush_bullet()
                active_bullet = [line[2:].strip()]
            elif active_bullet is not None and line.startswith(("  ", "\t")) and stripped:
                active_bullet.append(stripped)
            elif not stripped:
                flush_bullet()

    flush_bullet()
    return violations


def check_evidence(frontmatter: Mapping[str, Any], body: str) -> tuple[EvidenceViolation, ...]:
    """Validate internal_evidence frontmatter, forbid private URLs in body, and require links on caveats."""
    unfenced_lines = _iter_unfenced_lines(body)
    return tuple(
        [
            *_check_internal_evidence(frontmatter),
            *_check_private_urls(unfenced_lines),
            *_check_caveat_citations(unfenced_lines),
        ]
    )
