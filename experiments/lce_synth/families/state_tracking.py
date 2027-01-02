# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Family B: multi-hop variable and state tracking over a long config ledger.

The conversation is a ledger of configuration changes for a fleet of services.
Some entries set a parameter to a constant; others derive it from another
parameter of the same service, or from a parameter of a *different* service as of
that revision. Questions ask for a value after a named change, so answering
requires following the chain and ignoring the interleaved churn for other keys.

Every entry is rendered from the spec, and the answer is recomputed by simulating
the same ops in revision order.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Any

from experiments.lce_synth import artifacts, vocab
from experiments.lce_synth.families.base import FamilyContext, PlantedRecord, assemble, needle_refs
from experiments.lce_synth.plan import AnswerKind, SamplePlan
from experiments.lce_synth.text import Turn, Unit

SUBFAMILY_WEIGHTS = {
    "final_value": 0.30,
    "value_at_revision": 0.30,
    "derived_at_revision": 0.25,
    "threshold_state": 0.15,
}
PARAMS = vocab.PARAM_NAMES
CONST = "const"
ADD = "add"
CROSS = "cross"


@dataclass(frozen=True)
class OpSpec:
    """The value one ledger op computes, in the form the ledger can replay."""

    kind: str
    value: int = 0
    subject: str = ""
    param: str = ""
    delta: int = 0


@dataclass(frozen=True)
class LedgerOp:
    """One ledger entry: what it changes, when, and the rendered derivation."""

    revision: int
    subject: str
    param: str
    expr: str
    spec: OpSpec


def _render_change(*, ticket: str, subject: str, revision: int, param: str, expr: str, pad: int, noise: int) -> str:
    lines = [f"config change {ticket} for {subject}; revision {revision}", f"  set {param} := {expr}"]
    for i in range(pad):
        mixed = artifacts.padding_value(noise, i, base=5, cycle=10, stride=613)
        lines.append(f"  observed peer {mixed % 97:02d} healthy at {mixed % 59 + 1}s after apply")
    lines.append("  state observed: applied")
    return "\n".join(lines)


def _ops_from(spec: dict[str, Any]) -> list[LedgerOp]:
    return [
        LedgerOp(
            revision=entry["revision"],
            subject=entry["subject"],
            param=entry["param"],
            expr=entry["expr"],
            spec=OpSpec(**entry["spec"]),
        )
        for entry in spec["ops"]
    ]


def _evaluate(ops: list[LedgerOp], revision: int) -> dict[tuple[str, str], int]:
    """Simulate the ledger up to ``revision`` (inclusive) and return the values."""
    state: dict[tuple[str, str], int] = {}
    for op in sorted((entry for entry in ops if entry.revision <= revision), key=lambda entry: entry.revision):
        spec = op.spec
        if spec.kind == CONST:
            value = spec.value
        elif spec.kind == ADD:
            key = (op.subject, op.param)
            if key not in state:
                raise ValueError(f"reference to {key} before it was set")
            value = state[key] + spec.delta
        elif spec.kind == CROSS:
            key = (spec.subject, spec.param)
            if key not in state:
                raise ValueError(f"cross-service reference to {key} before it was set")
            value = state[key] + spec.delta
        else:
            raise ValueError(f"unknown op kind {spec.kind}")
        state[(op.subject, op.param)] = value
    return state


def build(
    ctx: FamilyContext,
    rng: random.Random,
    *,
    target_tokens: int,
    subfamily: str,
    seed: int,
) -> SamplePlan:
    subject = rng.choice(ctx.subject_pool)
    partner = rng.choice([candidate for candidate in ctx.subject_pool if candidate != subject])
    queried_param = rng.choice(PARAMS)
    partner_param = rng.choice([name for name in PARAMS if name != queried_param])
    base = rng.randrange(40, 400)
    revision = 0
    ops: list[LedgerOp] = []
    records: list[PlantedRecord] = []

    def emit(op_spec: OpSpec, *, param: str, owner: str, expr: str) -> None:
        nonlocal revision
        revision += rng.randrange(3, 40)
        ticket = vocab.ticket_id(ctx.split, vocab.next_ticket_index(rng))
        body = _render_change(
            ticket=ticket,
            subject=owner,
            revision=revision,
            param=param,
            expr=expr,
            pad=rng.randrange(3, 12),
            noise=rng.randrange(10**9),
        )
        ops.append(LedgerOp(revision=revision, subject=owner, param=param, expr=expr, spec=op_spec))
        records.append(
            PlantedRecord(
                ordinal=len(records) + 1,
                ticket=ticket,
                version=str(revision),
                body=body,
                signal_line=f"set {param} := {expr}",
            )
        )

    # Dependency chain: the partner's value is set first, then the queried key derives from it.
    emit(OpSpec(kind=CONST, value=base), param=partner_param, owner=partner, expr=str(base))
    derive_delta = rng.randrange(10, 90)
    if subfamily in ("derived_at_revision", "final_value") and rng.random() < 0.5:
        emitter_spec = OpSpec(kind=CROSS, subject=partner, param=partner_param, delta=derive_delta)
        emitter_expr = f"{partner}.{partner_param} + {derive_delta}"
    else:
        emitter_spec = OpSpec(kind=CONST, value=base + derive_delta)
        emitter_expr = str(base + derive_delta)
    emit(emitter_spec, param=queried_param, owner=subject, expr=emitter_expr)

    # A second, later update to the same key: it must win for "final value".
    if subfamily in ("final_value", "derived_at_revision"):
        delta = rng.randrange(5, 60)
        emit(
            OpSpec(kind=ADD, param=queried_param, delta=delta),
            param=queried_param,
            owner=subject,
            expr=f"{queried_param} + {delta}",
        )

    answer_revision = revision
    derivation: dict[str, Any] = {
        "subject": subject,
        "param": queried_param,
        "revision": answer_revision,
        "ops": [asdict(op) for op in ops],
        "subfamily": subfamily,
    }

    if subfamily == "threshold_state":
        threshold = rng.randrange(base - 60, base + 140)
        derivation["threshold"] = threshold
        question = (
            f"After revision {answer_revision}, is {queried_param} for {subject} above {threshold}? "
            f"Answer yes or no, then stop."
        )
        answer_kind = AnswerKind.BOOLEAN
    elif subfamily == "value_at_revision":
        question = (
            f"What is {queried_param} for {subject} immediately after revision {answer_revision}? "
            f"Answer with the integer only, then stop."
        )
        answer_kind = AnswerKind.INT
    elif subfamily == "derived_at_revision":
        question = (
            f"Trace how {queried_param} for {subject} is set. After revision {answer_revision}, what value does "
            f"{queried_param} take? Show the one-line derivation and then the integer, then stop."
        )
        answer_kind = AnswerKind.NUMBER
    else:
        question = (
            f"What is the final value of {queried_param} for {subject} at the end of this conversation? "
            f"Answer with the integer only, then stop."
        )
        answer_kind = AnswerKind.INT

    answer = derive(derivation)

    payload_units: list[Unit] = [
        ctx.factory.make(
            [Turn("user", f"apply the configuration change recorded as {record.ticket}"), Turn("assistant", record.body)]
        )
        for record in records
    ]

    def fill() -> Unit:
        local = random.Random(rng.randrange(2**62))
        other_subject = local.choice(ctx.subject_pool)
        other_param = local.choice(PARAMS)
        # Churn must never touch the queried key, or it would change the answer.
        if other_subject == subject and other_param == queried_param:
            other_subject = partner
        ticket = vocab.ticket_id(ctx.split, vocab.next_ticket_index(local))
        revision_local = rng.randrange(1, 900)
        body = _render_change(
            ticket=ticket,
            subject=other_subject,
            revision=revision_local,
            param=other_param,
            expr=str(local.randrange(20, 700)),
            pad=local.randrange(3, 14),
            noise=local.randrange(10**9),
        )
        return ctx.factory.make(
            [Turn("user", f"apply the configuration change recorded as {ticket}"), Turn("assistant", body)]
        )

    turns = assemble(ctx, rng, target_tokens=target_tokens, placed_units=payload_units, filler=fill, question=question)
    needles = needle_refs(turns, records, kind="config_change", subject=subject)
    return SamplePlan(
        family="state_tracking",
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
        knobs={"ops": len(ops), "chain": subfamily},
    )


def derive(spec: dict[str, Any]) -> str:
    """Recompute the answer by simulating the recorded ops."""
    ops = _ops_from(spec)
    state = _evaluate(ops, spec["revision"])
    value = state[(spec["subject"], spec["param"])]
    if "threshold" in spec:
        return "yes" if value > spec["threshold"] else "no"
    if spec["subfamily"] == "derived_at_revision":
        relevant = [op for op in ops if op.subject == spec["subject"] and op.param == spec["param"]]
        source = max(relevant, key=lambda op: op.revision)
        inner = source.spec
        if inner.kind == CONST:
            return f"{spec['param']} = {value}"
        if inner.kind == ADD:
            return f"{spec['param']} = {value - inner.delta} + {inner.delta} = {value}"
        return f"{spec['param']} = {inner.subject}.{inner.param} + {inner.delta} = {value}"
    return str(value)
