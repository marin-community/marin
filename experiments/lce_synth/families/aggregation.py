# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Family C: aggregation and counting across a long document.

Metric records for one subject are planted across the context, interleaved with
records for other subjects *and* with records for the same subject under other
metric names. Questions ask for a count above a threshold, a total, or the
extremum, so the model has to filter on two attributes at once rather than scan
for a keyword.

The answer is recomputed from the planted record list, never read back out of the
rendered text.
"""

from __future__ import annotations

import random
from typing import Any

from experiments.lce_synth import vocab
from experiments.lce_synth.families.base import FamilyContext, compile_turns, place_with_filler
from experiments.lce_synth.plan import Needle, SamplePlan
from experiments.lce_synth.text import Turn, Unit

SUBFAMILIES = ("count_above", "sum_total", "max_record")
SUBFAMILY_WEIGHTS = {"count_above": 0.45, "sum_total": 0.25, "max_record": 0.30}

MAX_PLANTED = 48


def _render_metric_record(*, ticket: str, subject: str, metric: str, value: int, unit: str, pad: int, noise: int) -> str:
    lines = [
        f"metric record {ticket} for {subject}",
        f"  {metric}: {value} {unit} (record {ticket})",
    ]
    for i in range(pad):
        mixed = (noise // (3 ** (i % 9)) + i * 419) % 100_000
        lines.append(f"  window {mixed % 97:02d}: sampled {mixed % 211 + 3} intervals, no alert")
    lines.append("  verdict: recorded")
    return "\n".join(lines)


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
        raise ValueError(f"unknown aggregation subfamily {subfamily}")
    subject = rng.choice(ctx.subject_pool)
    metric, decoy_metric = rng.sample(vocab.METRIC_NAMES, 2)
    unit = rng.choice(vocab.UNIT_STRINGS)
    n_planted = rng.randrange(8, MAX_PLANTED)
    values = [rng.randrange(10, 990) for _ in range(n_planted)]
    planted: list[dict[str, Any]] = []
    blocks: list[str] = []
    tickets: list[str] = []
    for value in values:
        ticket = vocab.ticket_id(ctx.split, rng.randrange(10_000_000))
        tickets.append(ticket)
        block = _render_metric_record(
            ticket=ticket,
            subject=subject,
            metric=metric,
            value=value,
            unit=unit,
            pad=rng.randrange(2, 8),
            noise=rng.randrange(10**9),
        )
        blocks.append(block)
        planted.append({"ticket": ticket, "value": value, "signal_line": f"{metric}: {value} {unit} (record {ticket})"})

    derivation: dict[str, Any] = {
        "subject": subject,
        "metric": metric,
        "unit": unit,
        "records": planted,
        "subfamily": subfamily,
    }

    if subfamily == "count_above":
        threshold = sorted(values)[rng.randrange(1, max(2, n_planted - 1))]
        derivation["threshold"] = threshold
        question = (
            f"How many metric records for {subject} report {metric} strictly above {threshold} {unit}? "
            f"Answer with the integer only, then stop."
        )
        answer_kind = "int"
    elif subfamily == "sum_total":
        question = (
            f"What is the total of {metric} across every metric record for {subject} in this conversation? "
            f"Answer with the integer and the unit only, then stop."
        )
        answer_kind = "number"
    else:
        question = (
            f"Which metric record for {subject} reports the highest {metric}? Name it by its ticket and quote its "
            f"measured-value line, then stop."
        )
        answer_kind = "record_ref"

    answer = derive(derivation)

    records: list[Unit] = [
        ctx.factory.make(
            [
                Turn("user", f"file the metric record whose ticket is {ticket}"),
                Turn("assistant", block),
            ]
        )
        for ticket, block in zip(tickets, blocks, strict=True)
    ]

    def fill(index: int) -> Unit:
        local = random.Random(rng.randrange(2**62))
        roll = local.random()
        if roll < 0.45:
            filler_subject, filler_metric = subject, decoy_metric
        elif roll < 0.85:
            filler_subject, filler_metric = local.choice(ctx.subject_pool), metric
        else:
            filler_subject, filler_metric = local.choice(ctx.subject_pool), local.choice(vocab.METRIC_NAMES)
        ticket = vocab.ticket_id(ctx.split, local.randrange(10_000_000))
        body = _render_metric_record(
            ticket=ticket,
            subject=filler_subject,
            metric=filler_metric,
            value=local.randrange(10, 990),
            unit=local.choice(vocab.UNIT_STRINGS),
            pad=local.randrange(2, 9),
            noise=local.randrange(10**9),
        )
        return ctx.factory.make(
            [Turn("user", f"file the metric record whose ticket is {ticket}"), Turn("assistant", body)]
        )

    slots = place_with_filler(rng, target_tokens, records, fill)
    turns = compile_turns(
        ctx,
        slots=slots,
        fill=fill,
        target_tokens=target_tokens,
        tail=[Turn("user", question, tag="question")],
    )
    index_of = {turn.text: index for index, turn in enumerate(turns)}
    needles = tuple(
        Needle(
            ordinal=i,
            kind="metric_record",
            subject=subject,
            ticket=ticket,
            version="",
            span=block,
            turn_index=index_of[block],
        )
        for i, (ticket, block) in enumerate(zip(tickets, blocks, strict=True), start=1)
    )
    return SamplePlan(
        family="aggregation",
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
        knobs={"n_planted": n_planted},
    )


def derive(spec: dict[str, Any]) -> str:
    """Recompute the answer from the planted record list."""
    records = spec["records"]
    if spec["subfamily"] == "count_above":
        return str(sum(1 for record in records if record["value"] > spec["threshold"]))
    if spec["subfamily"] == "sum_total":
        return f"{sum(record['value'] for record in records)} {spec['unit']}"
    best = max(records, key=lambda record: (record["value"], record["ticket"]))
    return f"{best['ticket']}\n{best['signal_line']}"
