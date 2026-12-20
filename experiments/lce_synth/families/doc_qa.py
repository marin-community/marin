# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Family D: long-document QA with short, cleanly terminated answers.

The context is one long document -- natural excerpts from a cache we hold rights
to where available, generated field-report prose otherwise -- with a single
appendix of measured rows planted inside it. Answers are short spans or integers,
so this family never teaches "keep writing": it teaches locating a small fact
inside a very long document and stopping.

Only the appendix is answerable; ``context_attachment`` text is marked
non-quotable, which is the rule that keeps natural documents from becoming
answer targets.
"""

from __future__ import annotations

import random
from typing import Any

from experiments.lce_synth import vocab
from experiments.lce_synth.families.base import FamilyContext
from experiments.lce_synth.plan import Needle, SamplePlan
from experiments.lce_synth.text import TURN_SEPARATOR, Turn

SUBFAMILIES = ("field_lookup", "max_entry", "count_above")
SUBFAMILY_WEIGHTS = {"field_lookup": 0.44, "max_entry": 0.28, "count_above": 0.28}
APPENDIX_FIELDS = ("mass_t", "hold_days", "inspection_score", "vendor_code", "pallet_count")
APPENDIX_UNITS = {
    "mass_t": "t",
    "hold_days": "days",
    "inspection_score": "pts",
    "vendor_code": "",
    "pallet_count": "pallets",
}
SYNTHETIC_PARAGRAPH_TARGET_TOKENS = 90
POSITION_BANDS = 8


def _synthetic_paragraph(rng: random.Random, subject: str) -> str:
    shard = f"{rng.randrange(10_000):05d}"
    metric = rng.choice(vocab.METRIC_NAMES)
    value = rng.randrange(3, 990)
    unit = rng.choice(vocab.UNIT_STRINGS)
    window = f"{rng.randrange(24):02d}h"
    return (
        f"shard {shard} under {subject} reporting window {window}: {metric} held at {value} {unit} across "
        f"{rng.randrange(2, 61)} intervals; the reviewer noted no drift against the previous window, and the "
        f"on-call rotation for shard {shard} stayed unchanged."
    )


def _appendix_block(entries: list[dict[str, Any]], ticket: str) -> str:
    lines = [f"appendix: measured summary ({ticket})"]
    for entry in entries:
        unit = entry["unit"]
        value = f"{entry['value']} {unit}".strip()
        lines.append(f"  entry {entry['id']}: {entry['field']} {value}")
    return "\n".join(lines)


def _document_chunks(
    ctx: FamilyContext, rng: random.Random, target_tokens: int, doc_subject: str
) -> tuple[list[str], dict[str, Any]]:
    """Chunks that fill the document, plus the provenance of whatever source was used."""
    chunks: list[str] = []
    tokens = 0
    if ctx.natural is not None:
        # Natural text is the preferred haystack: real prose around a planted appendix.
        budget_excerpts = max(2, target_tokens // max(1, ctx.natural.excerpts[0].tokens))
        for excerpt in ctx.natural.pick(rng, budget_excerpts):
            chunks.append(excerpt.text)
            tokens += excerpt.tokens
            if tokens >= target_tokens:
                break
        provenance = {"provider": "natural", "source": ctx.natural.source, "documents": len(chunks)}
    else:
        while tokens < target_tokens:
            count = max(
                1,
                SYNTHETIC_PARAGRAPH_TARGET_TOKENS
                // max(1, ctx.counter.count(_synthetic_paragraph(rng, doc_subject)) // 4),
            )
            paragraphs = [_synthetic_paragraph(rng, doc_subject) for _ in range(count)]
            block = "\n\n".join(paragraphs)
            chunks.append(block)
            tokens += ctx.counter.count(block)
        provenance = {"provider": "generated", "source": "field-report grammar", "documents": len(chunks)}
    return chunks, provenance


def build(
    ctx: FamilyContext,
    rng: random.Random,
    *,
    target_tokens: int,
    knobs: dict[str, Any],
    subfamily: str,
    seed: int,
    hash_value: str,
) -> SamplePlan:
    if subfamily not in SUBFAMILIES:
        raise ValueError(f"unknown doc-qa subfamily {subfamily}")
    doc_subject = rng.choice(ctx.subject_pool)
    # Leave room for the appendix and the question.
    body_budget = int(target_tokens * 0.94)
    chunks, provenance = _document_chunks(ctx, rng, body_budget, doc_subject)

    row_count = rng.randrange(6, 22)
    ids = [f"lot-{rng.randrange(0x10000):04x}" for _ in range(row_count)]
    if subfamily == "field_lookup":
        entries = []
        for entry_id in ids:
            field = rng.choice(APPENDIX_FIELDS)
            entries.append(
                {"id": entry_id, "field": field, "value": rng.randrange(10, 980), "unit": APPENDIX_UNITS[field]}
            )
        target_entry = rng.choice(entries)
    else:
        field = rng.choice([name for name in APPENDIX_FIELDS if APPENDIX_UNITS[name]])
        unit = APPENDIX_UNITS[field]
        entries = [{"id": entry_id, "field": field, "value": rng.randrange(10, 980), "unit": unit} for entry_id in ids]
        target_entry = None

    ticket = vocab.ticket_id(ctx.split, rng.randrange(10_000_000))
    appendix = _appendix_block(entries, ticket)
    band = rng.randrange(POSITION_BANDS)
    position = min(len(chunks), max(1, band * max(1, len(chunks)) // POSITION_BANDS))
    chunks.insert(position, appendix)

    document = f"document {doc_subject}{TURN_SEPARATOR}" + TURN_SEPARATOR.join(chunks)
    derivation: dict[str, Any] = {
        "doc_subject": doc_subject,
        "appendix": entries,
        "subfamily": subfamily,
        "appendix_ticket": ticket,
    }

    if subfamily == "field_lookup":
        assert target_entry is not None
        derivation["target_entry"] = target_entry["id"]
        derivation["target_field"] = target_entry["field"]
        question = (
            f"In the appendix at the end of this document, what {target_entry['field']} does entry "
            f"{target_entry['id']} report? Answer with the value only, then stop."
        )
        answer_kind = "short_span"
    elif subfamily == "max_entry":
        question = (
            f"In the appendix, which entry reports the highest {field}? Name the entry and give the value, then stop."
        )
        answer_kind = "record_ref"
    else:
        threshold = sorted(entry["value"] for entry in entries)[rng.randrange(1, max(2, row_count - 1))]
        derivation["threshold"] = threshold
        question = (
            f"In the appendix, how many entries report {field} above {threshold} {unit}? Answer with the "
            f"integer only, then stop."
        )
        answer_kind = "int"

    answer = derive(derivation)
    turns = [
        Turn("user", document, quotable=False, tag="attachment"),
        Turn("assistant", "I have read the document and the appendix.", tag="ack"),
        Turn("user", question, tag="question"),
    ]
    needle_span = appendix
    needles = (
        Needle(
            ordinal=1,
            kind="appendix",
            subject=doc_subject,
            ticket=ticket,
            version="",
            span=needle_span,
            turn_index=0,
        ),
    )
    return SamplePlan(
        family="doc_qa",
        subfamily=subfamily,
        split=ctx.split,
        seed=seed,
        target_tokens=target_tokens,
        question=question,
        turns=tuple(turns),
        answer=answer,
        answer_kind=answer_kind,
        needles=needles,
        derivation=derivation,
        knobs={"rows": row_count, "appendix_band": band},
        haystack=provenance,
    )


def derive(spec: dict[str, Any]) -> str:
    """Recompute the answer from the planted appendix rows."""
    entries = spec["appendix"]
    if spec["subfamily"] == "field_lookup":
        entry = next(row for row in entries if row["id"] == spec["target_entry"])
        value = f"{entry['value']} {entry['unit']}".strip()
        return value
    if spec["subfamily"] == "max_entry":
        best = max(entries, key=lambda row: (row["value"], row["id"]))
        value = f"{best['value']} {best['unit']}".strip()
        return f"{best['id']}: {value}"
    return str(sum(1 for row in entries if row["value"] > spec["threshold"]))
