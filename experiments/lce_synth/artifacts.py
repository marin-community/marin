# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Operational-artifact grammars: the text the generators are allowed to quote.

MRCR's registers are creative writing (poems, blog posts, letters) about english
nouns. This module is deliberately the other register: machine-generated
operational artifacts -- postmortems, migrations, rollback plans, run logs,
changelogs, manifests, annotation guidelines, lab notebooks -- about opaque
generated subjects. The distinction is load-bearing for decontamination: no
artifact-type name, field name, or body template here appears in MRCR, RULER or
the other long-context evals, and a build-time style gate enforces the ban list.

Every artifact body carries a *signal line* that names one discriminating value.
Question families target the whole body (instance recall) or the signal line
(field extraction); both are unique in the rendered conversation because the
first line carries the record's ticket id.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Creative-writing registers that MRCR (and other evals) use. Never emitted here.
BANNED_FORMAT_WORDS = (
    "poem",
    "blog post",
    "social media post",
    "essay",
    "story",
    "song",
    "haiku",
    "letter",
    "speech",
    "screenplay",
    "tweet",
    "editorial",
)

ARTIFACT_KINDS = (
    "incident_postmortem",
    "migration_note",
    "rollback_plan",
    "run_log",
    "changelog_entry",
    "manifest",
    "annotation_guideline_diff",
    "lab_notebook_entry",
)

# Split-private artifact registries. A dev or internal-test model has never seen
# these kinds in training, which is how template memorization is detected.
SPLIT_ARTIFACT_KINDS = {
    "train": (
        "incident_postmortem",
        "migration_note",
        "rollback_plan",
        "run_log",
        "changelog_entry",
        "manifest",
    ),
    "dev": ("annotation_guideline_diff", "lab_notebook_entry"),
    "internal_test": ("annotation_guideline_diff", "lab_notebook_entry"),
}

# Eval phrasings a leak would reproduce verbatim: RULER's magic strings
# (NVIDIA/RULER@db43f92, Apache-2.0) and MRCR's question grammar (openai/mrcr,
# MIT). Our questions must not converge on either.
EVAL_PHRASE_DENYLIST = (
    "best thing to do in san francisco",
    "special magic number",
    "special magic uuid",
    "special magic word",
    "magic word is",
    "the magic word",
    "one of the special",
    "prepend",
    "1-indexed",
    "1 indexed",
    "poem about",
    "blog post about",
    "social media post about",
    "essay about",
    "haiku about",
)

TEMPLATE_NAMESPACE_ROOT = "marin.insttrace"
RESERVED_EVAL_NAMESPACE = "marin.eval"

MIN_ARTIFACT_LINES = 4


@dataclass(frozen=True)
class ArtifactFields:
    """The structured record an artifact renders.

    Fields are uniform across kinds so that one question machinery can address
    any artifact: the kind decides the layout, the fields decide the values.
    """

    kind: str
    subject: str
    ticket: str
    version: str
    metric: str
    value: int
    unit: str
    severity: str
    state: str
    offset_min: int
    embedded_note: str | None = None

    @property
    def signal_line(self) -> str:
        """The single line that names this record's discriminating value."""
        return f"{self.metric}: {self.value} {self.unit} (record {self.ticket})"


def _kind_label(kind: str) -> str:
    return kind.replace("_", " ")


def _padding_rows(kind: str, noise: int, pad_lines: int, unit: str) -> list[str]:
    """Deterministic filler rows whose length never depends on the record's ordinal."""
    rows: list[str] = []
    for i in range(pad_lines):
        mixed = (noise // (3 ** (i % 12)) + i * 977) % 100_000
        if kind in ("run_log", "lab_notebook_entry"):
            rows.append(f"  - sample_{mixed:05d}: {mixed % 97 + 3} {unit}, rechecked at step {mixed % 13 + 1}")
        elif kind in ("manifest", "changelog_entry"):
            rows.append(f"  - item {mixed:05d} qty {mixed % 41 + 1} bin {mixed % 251:03d}")
        elif kind == "annotation_guideline_diff":
            marker = "+" if mixed % 3 else "-"
            rows.append(f"  {marker} rule {mixed:05d}: keep spans up to {mixed % 61 + 5} tokens when ambiguous")
        elif kind == "rollback_plan":
            rows.append(f"  step {i + 2}. run verify_{mixed:05d} --window {mixed % 29 + 2}m")
        elif kind == "migration_note":
            rows.append(f"  -- backfill {mixed:05d} from staging_shard_{mixed % 97:02d} in batches")
        else:
            rows.append(f"  - t+{mixed % 900 + 5}m: checked dependency {mixed % 97:02d} and saw no change")
    return rows


def render_artifact(fields: ArtifactFields, *, pad_lines: int, noise: int) -> str:
    """Render one artifact body. ``pad_lines`` sets the payload length."""
    pad_lines = max(pad_lines, MIN_ARTIFACT_LINES)
    head = f"{_kind_label(fields.kind)} for {fields.subject} (record {fields.ticket}, version {fields.version})"
    rows = _padding_rows(fields.kind, noise, pad_lines, fields.unit)
    note = f"\nnote from reviewer: {fields.embedded_note}" if fields.embedded_note else ""

    if fields.kind == "incident_postmortem":
        body = [
            f"severity {fields.severity}; state {fields.state}",
            "timeline:",
            f"  - t+0m: alert fired on {fields.metric}",
            f"  - t+{fields.offset_min}m: {fields.metric}: {fields.value} {fields.unit} (record {fields.ticket})",
            *rows,
            f"mitigation: ramped traffic away from {fields.subject}",
            "open follow-ups: none",
        ]
    elif fields.kind == "migration_note":
        body = [
            f"migration id {fields.ticket}; target {fields.subject}",
            f"ALTER TABLE {fields.subject} ADD COLUMN staged_at timestamptz;",
            f"-- observed {fields.metric}: {fields.value} {fields.unit} (record {fields.ticket})",
            "risks:",
            *rows,
            f"state {fields.state}; severity {fields.severity}",
        ]
    elif fields.kind == "rollback_plan":
        body = [
            f"plan {fields.ticket} for {fields.subject}; severity {fields.severity}",
            "steps:",
            f"  1. freeze writes on {fields.subject} (offset t+{fields.offset_min}m)",
            f"  2. assert {fields.metric}: {fields.value} {fields.unit} (record {fields.ticket})",
            *rows,
            f"state {fields.state}",
        ]
    elif fields.kind == "run_log":
        body = [
            f"run log {fields.ticket} for {fields.subject}; version {fields.version}",
            "metrics:",
            f"  {fields.metric}: {fields.value} {fields.unit} (record {fields.ticket})",
            *rows,
            f"state {fields.state}; severity {fields.severity}",
        ]
    elif fields.kind == "changelog_entry":
        body = [
            f"{fields.subject} {fields.version} ({fields.ticket})",
            f"  * changed {fields.metric}: {fields.value} {fields.unit} (record {fields.ticket})",
            *rows,
            f"state {fields.state}; severity {fields.severity}",
        ]
    elif fields.kind == "manifest":
        body = [
            f"manifest {fields.ticket} for {fields.subject}; severity {fields.severity}",
            f"  {fields.metric}: {fields.value} {fields.unit} (record {fields.ticket})",
            *rows,
            f"state {fields.state}",
        ]
    elif fields.kind == "annotation_guideline_diff":
        body = [
            f"guideline diff {fields.ticket} for {fields.subject}; version {fields.version}",
            f"  base {fields.metric}: {fields.value} {fields.unit} (record {fields.ticket})",
            *rows,
            f"state {fields.state}; severity {fields.severity}",
        ]
    else:  # lab_notebook_entry
        body = [
            f"lab notebook entry {fields.ticket} for {fields.subject}; version {fields.version}",
            f"  observation {fields.metric}: {fields.value} {fields.unit} (record {fields.ticket})",
            *rows,
            f"state {fields.state}; severity {fields.severity}",
        ]

    return "\n".join([head, *body]) + note


def render_request(fields: ArtifactFields) -> str:
    """The user turn that asks for one artifact.

    Instances of a ``(kind, subject)`` pair share this string exactly, which is
    what makes ordinal selection a real task rather than a naming task.
    """
    return f"please produce the {_kind_label(fields.kind)} for {fields.subject}"


def style_gate_violations(texts: list[str]) -> list[str]:
    """Return banned-register words found in ``texts``; empty means the gate passes."""
    lowered = [(text, text.lower()) for text in texts]
    found: list[str] = []
    for original, lower in lowered:
        for word in BANNED_FORMAT_WORDS:
            if re.search(rf"\b{re.escape(word)}\b", lower):
                found.append(f"{word} in {original[:60]!r}")
    return found


def eval_phrase_violations(texts: list[str]) -> list[str]:
    """Eval phrasings found in ``texts``; empty means our wording is disjoint."""
    found: list[str] = []
    for text in texts:
        lowered = text.lower()
        for phrase in EVAL_PHRASE_DENYLIST:
            if phrase in lowered:
                found.append(f"{phrase} in {text[:60]!r}")
    return found


def template_id(split: str, family: str, version: str = "v1") -> str:
    """The namespaced template id recorded on every sample."""
    if not family:
        raise ValueError("template family is required")
    return f"{TEMPLATE_NAMESPACE_ROOT}.{split}.{family}.{version}"


def assert_namespace(template: str) -> None:
    """Reject a template id that claims the eval namespace or escapes the root."""
    if template.startswith(RESERVED_EVAL_NAMESPACE):
        raise ValueError(f"template id {template!r} claims the reserved eval namespace")
    if not template.startswith(f"{TEMPLATE_NAMESPACE_ROOT}."):
        raise ValueError(f"template id {template!r} is outside {TEMPLATE_NAMESPACE_ROOT}")
