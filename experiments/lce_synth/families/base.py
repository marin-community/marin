# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared machinery for the five generator families."""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from experiments.lce_synth import artifacts, vocab
from experiments.lce_synth.plan import Needle
from experiments.lce_synth.text import (
    TURN_SEPARATOR,
    StreamAssembler,
    TokenCounter,
    Turn,
    Unit,
    UnitFactory,
    planned_slot_count,
)

POSITION_BANDS = 8
# Slot counts come from the mean of a few real filler units; one probe is too noisy
# when filler length varies several-fold, and a noisy count overshoots by 20%.
FILLER_PROBES = 8


@dataclass(frozen=True)
class NaturalExcerpt:
    """A decoded excerpt of a document we hold rights to, with its provenance."""

    doc_id: str
    text: str
    tokens: int


@dataclass(frozen=True)
class PlantedRecord:
    """One payload block the questions can address, with the text it rendered.

    A family keeps one list of these instead of parallel ticket, version and body
    lists, and both the needles and the derivation record are built from it.
    """

    ordinal: int
    ticket: str
    version: str
    body: str
    signal_line: str


class NaturalPool:
    """A fixed pool of natural-document excerpts shared across samples in a shard."""

    def __init__(self, excerpts: Sequence[NaturalExcerpt], source: str):
        if not excerpts:
            raise ValueError("NaturalPool needs at least one excerpt")
        self.excerpts = tuple(excerpts)
        self.source = source

    def pick(self, rng: random.Random, count: int) -> list[NaturalExcerpt]:
        """``count`` excerpts, avoiding duplicates while the pool allows it."""
        if count <= len(self.excerpts):
            return rng.sample(self.excerpts, count)
        by_doc: dict[str, list[NaturalExcerpt]] = {}
        for excerpt in self.excerpts:
            by_doc.setdefault(excerpt.doc_id, []).append(excerpt)
        picked: list[NaturalExcerpt] = []
        docs = list(by_doc.values())
        rng.shuffle(docs)
        while len(picked) < count:
            for group in docs:
                if len(picked) >= count:
                    break
                picked.append(rng.choice(group))
        return picked


@dataclass
class FamilyContext:
    """Everything a family needs to render a sample."""

    factory: UnitFactory
    counter: TokenCounter
    split: str
    subject_pool: tuple[str, ...]
    natural: NaturalPool | None = None

    @property
    def kinds(self) -> tuple[str, ...]:
        return artifacts.SPLIT_ARTIFACT_KINDS[self.split]

    def artifact_unit(self, fields: artifacts.ArtifactFields, *, pad_lines: int, noise: int) -> Unit:
        request = artifacts.render_request(fields)
        body = artifacts.render_artifact(fields, pad_lines=pad_lines, noise=noise)
        return self.factory.make(
            [Turn("user", request, tag=f"request:{fields.kind}"), Turn("assistant", body, tag=f"artifact:{fields.kind}")]
        )

    def filler_record(self, rng: random.Random, subject: str, kind: str | None = None) -> artifacts.ArtifactFields:
        chosen = kind or rng.choice(self.kinds)
        ticket_index = rng.randrange(10_000_000)
        metric = vocab.choose(vocab.METRIC_NAMES, vocab.digest_of(self.split, ticket_index))
        return artifacts.ArtifactFields(
            kind=chosen,
            subject=subject,
            ticket=vocab.ticket_id(self.split, ticket_index),
            version=vocab.version_string(ticket_index),
            metric=metric,
            value=rng.randrange(10, 9999),
            unit=vocab.unit_for(metric),
            severity=vocab.choose(vocab.SEVERITIES, vocab.digest_of("sev", ticket_index)),
            state=vocab.choose(vocab.STATES, vocab.digest_of("state", ticket_index)),
            offset_min=rng.randrange(0, 600),
        )

    def attachment_unit(self, excerpt: NaturalExcerpt) -> Unit:
        """A non-quotable attachment turn: natural text the answer may never target."""
        head = f"here is the excerpt from {excerpt.doc_id} for context"
        return self.factory.make(
            [
                Turn("user", f"{head}{TURN_SEPARATOR}{excerpt.text}", quotable=False, tag="attachment"),
                Turn("assistant", "acknowledged; I have this excerpt in context.", tag="ack"),
            ]
        )


def filler_payload(
    ctx: FamilyContext,
    rng: random.Random,
    *,
    subject_hint: str | None = None,
    forbidden_pairs: frozenset[tuple[str, str]] = frozenset(),
) -> Unit:
    """A distractor payload: same generator, same length sampler, other content.

    ``forbidden_pairs`` keeps a distractor from reproducing the needle's own
    ``(subject, kind)``: that would renumber the instances the question counts.
    """
    roll = rng.random()
    pool = ctx.subject_pool
    if subject_hint is not None and roll < 0.45:
        subject = subject_hint
    else:
        subject = pool[rng.randrange(len(pool))]
    admissible = [kind for kind in ctx.kinds if (subject, kind) not in forbidden_pairs]
    if not admissible:
        subject = pool[rng.randrange(len(pool))]
        admissible = [kind for kind in ctx.kinds if (subject, kind) not in forbidden_pairs]
    kind = admissible[rng.randrange(len(admissible))]
    fields = ctx.filler_record(rng, subject, kind)
    return ctx.artifact_unit(fields, pad_lines=rng.randrange(6, 22), noise=rng.randrange(10**9))


def band_positions(rng: random.Random, n_slots: int, count: int) -> list[int]:
    """``count`` slot indices spread over the position bands, without clustering.

    Bands are drawn as a random multiset, so the caller's unit order carries no
    information about position: the k-th instance is equally likely anywhere in
    the context.
    """
    if count > n_slots:
        raise ValueError("more needles than slots")
    bands: list[int] = []
    while len(bands) < count:
        bands.extend(rng.sample(range(POSITION_BANDS), min(POSITION_BANDS, count - len(bands))))
    bands = bands[:count]
    rng.shuffle(bands)
    used: set[int] = set()
    positions: list[int] = []
    for band in bands:
        low = band * n_slots // POSITION_BANDS
        high = max(low + 1, (band + 1) * n_slots // POSITION_BANDS)
        slot = rng.randrange(low, high)
        for _ in range(64):
            if slot not in used:
                break
            slot = rng.randrange(low, high)
        while slot in used:
            slot = (slot + 1) % n_slots
        used.add(slot)
        positions.append(slot)
    return positions


def place_with_filler(
    rng: random.Random,
    target_tokens: int,
    units: Sequence[Unit],
    filler: Callable[[], Unit],
) -> list[Unit | None]:
    """Slot list sized from the mean filler length, with ``units`` scattered over the bands."""
    probes = [filler() for _ in range(FILLER_PROBES)]
    mean_tokens = max(1, sum(probe.tokens for probe in probes) // len(probes))
    n_slots = planned_slot_count(target_tokens, mean_tokens)
    return place_sized(rng, n_slots, units)


def place_sized(rng: random.Random, n_slots: int, units: Sequence[Unit]) -> list[Unit | None]:
    """Slot list of a known size; ``units`` take the sampled slots in the given order."""
    if len(units) > n_slots:
        raise ValueError(f"{len(units)} payload units do not fit in {n_slots} slots")
    slots: list[Unit | None] = [None] * n_slots
    for slot, unit in zip(band_positions(rng, n_slots, len(units)), units, strict=True):
        slots[slot] = unit
    return slots


def compile_turns(
    ctx: FamilyContext,
    *,
    slots: list[Unit | None],
    fill: Callable[[], Unit],
    target_tokens: int,
    tail: Sequence[Turn],
) -> list[Turn]:
    """Fill ``slots`` to budget and append the question turn(s).

    The tail is reserved out of the budget before filling: charging it afterwards
    pushed several families over the 7% length tolerance by the question's own
    token count.
    """
    reserve = sum(ctx.factory.counter.count(turn.text) for turn in tail) + ctx.factory.counter.count(TURN_SEPARATOR)
    budget = max(1024, target_tokens - reserve)
    assembler = StreamAssembler(budget, slots)
    units = assembler.fill(fill)
    turns: list[Turn] = []
    for unit in units:
        turns.extend(unit.turns)
    turns.extend(tail)
    return turns


def assemble(
    ctx: FamilyContext,
    rng: random.Random,
    *,
    target_tokens: int,
    placed_units: Sequence[Unit],
    filler: Callable[[], Unit],
    question: str,
) -> list[Turn]:
    """Place ``placed_units`` across the bands, fill to budget and append the question."""
    slots = place_with_filler(rng, target_tokens, placed_units, filler)
    return compile_turns(
        ctx,
        slots=slots,
        fill=filler,
        target_tokens=target_tokens,
        tail=[Turn("user", question, tag="question")],
    )


def needle_refs(
    turns: Sequence[Turn],
    records: Sequence[PlantedRecord],
    *,
    kind: str,
    subject: str,
) -> tuple[Needle, ...]:
    """Attach each planted record to the assistant turn that carries its body."""
    index_of = {turn.text: index for index, turn in enumerate(turns)}
    refs: list[Needle] = []
    for record in records:
        if record.body not in index_of:
            raise RuntimeError(f"record block {record.ordinal} missing from the rendered conversation")
        refs.append(
            Needle(
                ordinal=record.ordinal,
                kind=kind,
                subject=subject,
                ticket=record.ticket,
                version=record.version,
                span=record.body,
                turn_index=index_of[record.body],
            )
        )
    return tuple(refs)
