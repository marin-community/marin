# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Evidence and public-link linting for evaluation policy documentation."""

import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml

_EVIDENCE_SECTIONS = frozenset({"known limitations", "known caveats"})
_INTERNAL_EVIDENCE_KINDS = frozenset({"echo", "evaldash", "run_id", "issue", "pr", "other"})
_PRIVATE_BODY_RE = re.compile(r"(?:https?://[^\s)\]>]*marina\.oa\.dev[^\s)\]>]*|\b(?:s3|gs)://[^\s`\"')\]>]+)")
_MOVING_MAIN_RE = re.compile(r"https://github\.com/marin-community/marin/(?:blob|tree)/main/[^\s)\]>]*")
# Require an external URL or non-fragment relative path; bare "#anchor" links do not substantiate caveats.
_CITATION_LINK_RE = re.compile(r"\[[^\]]+\]\((?:https?://[^)\s]+|[^#)\s][^)\s]*)\)")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FRONTMATTER_RE = re.compile(r"\A---\n(.*?)\n---\n?", re.DOTALL)


class EvidenceViolationKind(StrEnum):
    """Category of evidence or public-link violation in a documentation file."""

    INTERNAL_EVIDENCE_SCHEMA = "internal_evidence_schema"
    PRIVATE_LINK = "private_link"
    MOVING_REPO_LINK = "moving_repo_link"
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


def _check_moving_repo_links(unfenced_lines: list[str], ref: str) -> list[EvidenceViolation]:
    if ref == "main":
        return []
    violations: list[EvidenceViolation] = []
    for line in unfenced_lines:
        for match in _MOVING_MAIN_RE.finditer(line):
            violations.append(
                EvidenceViolation(
                    kind=EvidenceViolationKind.MOVING_REPO_LINK,
                    message=(
                        f"moving main-branch link {match.group(0)!r} in frozen doc (expected ref {ref!r}); "
                        "run `policy docs --write` with the release ref"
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
        if _CITATION_LINK_RE.search(bullet_text) is None:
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


def check_evidence(frontmatter: Mapping[str, Any], body: str, *, ref: str = "main") -> tuple[EvidenceViolation, ...]:
    """Validate internal_evidence frontmatter, public-link hygiene, moving-ref freezes, and caveat citations."""
    unfenced_lines = _iter_unfenced_lines(body)
    return tuple(
        [
            *_check_internal_evidence(frontmatter),
            *_check_private_urls(unfenced_lines),
            *_check_moving_repo_links(unfenced_lines, ref),
            *_check_caveat_citations(unfenced_lines),
        ]
    )


def _load_markdown(path: Path) -> tuple[dict[str, Any], str]:
    text = path.read_text(encoding="utf-8")
    match = _FRONTMATTER_RE.match(text)
    if match is None:
        return {}, text
    loaded = yaml.safe_load(match.group(1))
    return (loaded if isinstance(loaded, dict) else {}), text[match.end() :]


def _snapshot_ref(docs_dir: Path) -> str:
    index = docs_dir / "index.md"
    if not index.is_file():
        return "main"
    frontmatter, _ = _load_markdown(index)
    snapshot = frontmatter.get("policy_snapshot")
    if isinstance(snapshot, Mapping) and isinstance(snapshot.get("ref"), str) and snapshot["ref"]:
        return snapshot["ref"]
    return "main"


def lint_docs_dir(docs_dir: Path) -> list[str]:
    """Run evidence and public-link checks on every Markdown file under ``docs_dir``."""
    default_ref = _snapshot_ref(docs_dir)
    issues: list[str] = []
    for path in sorted(docs_dir.rglob("*.md")):
        frontmatter, body = _load_markdown(path)
        file_ref = (
            frontmatter["policy_ref"]
            if isinstance(frontmatter.get("policy_ref"), str) and frontmatter["policy_ref"]
            else default_ref
        )
        for violation in check_evidence(frontmatter, body, ref=file_ref):
            issues.append(f"{path}: {violation.message}")
    return issues


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    target = Path(args[0]) if args else Path("docs/evaluations")
    issues = lint_docs_dir(target)
    if issues:
        for line in issues:
            print(line)
        return 1
    print(f"Evaluation policy docs evidence lint: OK ({target})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
