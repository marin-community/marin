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
from dataclasses import asdict, dataclass
from typing import Any

from experiments.lce_synth import vocab
from experiments.lce_synth.families.base import FamilyContext, PlantedRecord, assemble, needle_refs
from experiments.lce_synth.plan import SamplePlan
from experiments.lce_synth.text import Turn, Unit

SUBFAMILY_WEIGHTS = {"count_above": 0.45, "sum_total": 0.25, "max_record": 0.30}

MAX_PLANTED = 48


@dataclass(frozen=True)
class MetricRecord:
    """One planted metric record, as the answer derivation sees it."""

    ticket: str
    value: int
    signal_line: str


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
    subject = rng.choice(ctx.subject_pool)
    metric, decoy_metric = rng.sample(vocab.METRIC_NAMES, 2)
    unit = vocab.unit_for(metric)
    n_planted = rng.randrange(8, MAX_PLANTED)
    planted: list[MetricRecord] = []
    records: list[PlantedRecord] = []
    for ordinal in range(1, n_planted + 1):
        ticket = vocab.ticket_id(ctx.split, vocab.next_ticket_index(rng))
        value = rng.randrange(10, 990)
        body = _render_metric_record(
            ticket=ticket,
            subject=subject,
            metric=metric,
            value=value,
            unit=unit,
            pad=rng.randrange(2, 8),
            noise=rng.randrange(10**9),
        )
        planted.append(
            MetricRecord(ticket=ticket, value=value, signal_line=f"{metric}: {value} {unit} (record {ticket})")
        )
        records.append(
            PlantedRecord(ordinal=ordinal, ticket=ticket, version="", body=body, signal_line=planted[-1].signal_line)
        )

    derivation: dict[str, Any] = {
        "subject": subject,
        "metric": metric,
        "unit": unit,
        "records": [asdict(record) for record in planted],
        "subfamily": subfamily,
    }

    values = [record.value for record in planted]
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

    payload_units: list[Unit] = [
        ctx.factory.make(
            [
                Turn("user", f"file the metric record whose ticket is {record.ticket}"),
                Turn("assistant", record.body),
            ]
        )
        for record in records
    ]

    def fill() -> Unit:
        local = random.Random(rng.randrange(2**62))
        roll = local.random()
        if roll < 0.45:
            filler_subject, filler_metric = subject, decoy_metric
        elif roll < 0.85:
            filler_subject, filler_metric = local.choice(ctx.subject_pool), metric
        else:
            filler_subject, filler_metric = local.choice(ctx.subject_pool), local.choice(vocab.METRIC_NAMES)
        ticket = vocab.ticket_id(ctx.split, vocab.next_ticket_index(local))
        body = _render_metric_record(
            ticket=ticket,
            subject=filler_subject,
            metric=filler_metric,
            value=local.randrange(10, 990),
            unit=vocab.unit_for(filler_metric),
            pad=local.randrange(2, 9),
            noise=local.randrange(10**9),
        )
        return ctx.factory.make(
            [Turn("user", f"file the metric record whose ticket is {ticket}"), Turn("assistant", body)]
        )

    turns = assemble(ctx, rng, target_tokens=target_tokens, placed_units=payload_units, filler=fill, question=question)
    needles = needle_refs(turns, records, kind="metric_record", subject=subject)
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
    records = [MetricRecord(**entry) for entry in spec["records"]]
    if spec["subfamily"] == "count_above":
        return str(sum(1 for record in records if record.value > spec["threshold"]))
    if spec["subfamily"] == "sum_total":
        return f"{sum(record.value for record in records)} {spec['unit']}"
    best = max(records, key=lambda record: (record.value, record.ticket))
    return f"{best.ticket}\n{best.signal_line}"
