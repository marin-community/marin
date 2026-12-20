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
from typing import Any

from experiments.lce_synth import vocab
from experiments.lce_synth.families.base import FamilyContext, compile_turns, place_with_filler
from experiments.lce_synth.plan import Needle, SamplePlan
from experiments.lce_synth.text import Turn, Unit

SUBFAMILIES = ("final_value", "value_at_revision", "derived_at_revision", "threshold_state")
SUBFAMILY_WEIGHTS = {
    "final_value": 0.30,
    "value_at_revision": 0.30,
    "derived_at_revision": 0.25,
    "threshold_state": 0.15,
}
PARAMS = vocab.PARAM_NAMES


def _render_change(*, ticket: str, subject: str, revision: int, param: str, expr: str, pad: int, noise: int) -> str:
    lines = [f"config change {ticket} for {subject}; revision {revision}", f"  set {param} := {expr}"]
    for i in range(pad):
        mixed = (noise // (5 ** (i % 10)) + i * 613) % 100_000
        lines.append(f"  observed peer {mixed % 97:02d} healthy at {mixed % 59 + 1}s after apply")
    lines.append("  state observed: applied")
    return "\n".join(lines)


def _op(*, revision: int, subject: str, param: str, expr: str, spec: dict[str, Any]) -> dict[str, Any]:
    return {"revision": revision, "subject": subject, "param": param, "expr": expr, "spec": spec}


def _evaluate(ops: list[dict[str, Any]], revision: int) -> dict[tuple[str, str], int]:
    """Simulate the ledger up to ``revision`` (inclusive) and return the values."""
    state: dict[tuple[str, str], int] = {}
    for op in sorted((entry for entry in ops if entry["revision"] <= revision), key=lambda entry: entry["revision"]):
        spec = op["spec"]
        if spec["kind"] == "const":
            value = spec["value"]
        elif spec["kind"] == "add":
            key = (op["subject"], spec["param"])
            if key not in state:
                raise ValueError(f"reference to {key} before it was set")
            value = state[key] + spec["delta"]
        elif spec["kind"] == "cross":
            key = (spec["subject"], spec["param"])
            if key not in state:
                raise ValueError(f"cross-service reference to {key} before it was set")
            value = state[key] + spec["delta"]
        else:
            raise ValueError(f"unknown op kind {spec['kind']}")
        state[(op["subject"], op["param"])] = value
    return state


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
        raise ValueError(f"unknown state-tracking subfamily {subfamily}")
    subject = rng.choice(ctx.subject_pool)
    partner = rng.choice([candidate for candidate in ctx.subject_pool if candidate != subject])
    queried_param = rng.choice(PARAMS)
    partner_param = rng.choice([name for name in PARAMS if name != queried_param])
    base = rng.randrange(40, 400)
    revision = 0
    ops: list[dict[str, Any]] = []
    blocks: list[str] = []
    tickets: list[str] = []

    def emit(op_spec: dict[str, Any], *, param: str, owner: str, expr: str) -> None:
        nonlocal revision
        revision += rng.randrange(3, 40)
        ticket = vocab.ticket_id(ctx.split, rng.randrange(10_000_000))
        tickets.append(ticket)
        ops.append(_op(revision=revision, subject=owner, param=param, expr=expr, spec=op_spec))
        blocks.append(
            _render_change(
                ticket=ticket,
                subject=owner,
                revision=revision,
                param=param,
                expr=expr,
                pad=rng.randrange(3, 12),
                noise=rng.randrange(10**9),
            )
        )

    # Dependency chain: the partner's value is set first, then the queried key derives from it.
    emit({"kind": "const", "value": base}, param=partner_param, owner=partner, expr=str(base))
    derive_delta = rng.randrange(10, 90)
    if subfamily in ("derived_at_revision", "final_value") and rng.random() < 0.5:
        emitter_spec = {"kind": "cross", "subject": partner, "param": partner_param, "delta": derive_delta}
        emitter_expr = f"{partner}.{partner_param} + {derive_delta}"
    else:
        emitter_spec = {"kind": "const", "value": base + derive_delta}
        emitter_expr = str(base + derive_delta)
    emit(emitter_spec, param=queried_param, owner=subject, expr=emitter_expr)

    # A second, later update to the same key: it must win for "final value".
    if subfamily in ("final_value", "derived_at_revision"):
        delta = rng.randrange(5, 60)
        emit(
            {"kind": "add", "param": queried_param, "delta": delta},
            param=queried_param,
            owner=subject,
            expr=f"{queried_param} + {delta}",
        )

    answer_revision = revision
    relevant = list(ops)
    derivation: dict[str, Any] = {
        "subject": subject,
        "param": queried_param,
        "revision": answer_revision,
        "ops": relevant,
        "subfamily": subfamily,
    }

    if subfamily == "threshold_state":
        threshold = rng.randrange(base - 60, base + 140)
        derivation["threshold"] = threshold
        question = (
            f"After revision {answer_revision}, is {queried_param} for {subject} above {threshold}? "
            f"Answer yes or no, then stop."
        )
        answer_kind = "boolean"
    elif subfamily == "value_at_revision":
        question = (
            f"What is {queried_param} for {subject} immediately after revision {answer_revision}? "
            f"Answer with the integer only, then stop."
        )
        answer_kind = "int"
    elif subfamily == "derived_at_revision":
        question = (
            f"Trace how {queried_param} for {subject} is set. After revision {answer_revision}, what value does "
            f"{queried_param} take? Show the one-line derivation and then the integer, then stop."
        )
        answer_kind = "number"
    else:
        question = (
            f"What is the final value of {queried_param} for {subject} at the end of this conversation? "
            f"Answer with the integer only, then stop."
        )
        answer_kind = "int"

    answer = derive(derivation)

    records: list[Unit] = [
        ctx.factory.make(
            [Turn("user", f"apply the configuration change recorded as {ticket}"), Turn("assistant", block)]
        )
        for ticket, block in zip(tickets, blocks, strict=True)
    ]

    def fill(index: int) -> Unit:
        local = random.Random(rng.randrange(2**62))
        other_subject = local.choice(ctx.subject_pool)
        other_param = local.choice(PARAMS)
        # Churn must never touch the queried key, or it would change the answer.
        if other_subject == subject and other_param == queried_param:
            other_subject = partner
        ticket = vocab.ticket_id(ctx.split, local.randrange(10_000_000))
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

    slots = place_with_filler(rng, target_tokens, records, fill)
    turns = compile_turns(
        ctx,
        slots=slots,
        fill=fill,
        target_tokens=target_tokens,
        tail=[Turn("user", question, tag="question")],
    )
    needles = _needle_refs(turns, tickets, blocks, subject)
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


def _needle_refs(turns: list[Turn], tickets: list[str], blocks: list[str], subject: str) -> tuple[Needle, ...]:
    """Ledger entries that carry the dependency chain, with their turn indices."""
    index_of = {turn.text: index for index, turn in enumerate(turns)}
    refs: list[Needle] = []
    for ordinal, (ticket, block) in enumerate(zip(tickets, blocks, strict=True), start=1):
        if block not in index_of:
            raise RuntimeError("ledger entry missing from the rendered conversation")
        refs.append(
            Needle(
                ordinal=ordinal,
                kind="config_change",
                subject=subject,
                ticket=ticket,
                version="",
                span=block,
                turn_index=index_of[block],
            )
        )
    return tuple(refs)


def derive(spec: dict[str, Any]) -> str:
    """Recompute the answer by simulating the recorded ops."""
    state = _evaluate(spec["ops"], spec["revision"])
    value = state[(spec["subject"], spec["param"])]
    if "threshold" in spec:
        return "yes" if value > spec["threshold"] else "no"
    if spec["subfamily"] == "derived_at_revision":
        source = next(op for op in spec["ops"] if op["subject"] == spec["subject"] and op["param"] == spec["param"])
        inner = source["spec"]
        if inner["kind"] == "const":
            return f"{spec['param']} = {value}"
        if inner["kind"] == "add":
            return f"{spec['param']} = {value - inner['delta']} + {inner['delta']} = {value}"
        return f"{spec['param']} = {inner['subject']}.{inner['param']} + {inner['delta']} = {value}"
    return str(value)
