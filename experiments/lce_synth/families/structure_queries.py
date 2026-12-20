# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Family E: latent-structure queries over relations hidden in natural-length text.

Dependency edges, rollout waves and migration logs are planted as ordinary
records among the filler. Questions ask for reachability, closure size, set
intersection and set difference, so the model has to assemble a graph or two sets
across tens of thousands of tokens instead of finding one span.

This is the family closest to Michelangelo's latent-structure queries, and it is
deliberately not MRCR-shaped: answers are short labels, ids and counts.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from experiments.lce_synth import vocab
from experiments.lce_synth.families.base import FamilyContext, PlantedRecord, assemble, needle_refs
from experiments.lce_synth.plan import AnswerKind, SamplePlan
from experiments.lce_synth.text import Turn, Unit

SUBFAMILY_WEIGHTS = {
    "reachability": 0.34,
    "closure_size": 0.28,
    "set_intersection": 0.20,
    "set_difference": 0.18,
}
EDGES_PER_BLOCK = 6


@dataclass(frozen=True)
class Dependency:
    """One planted edge of the dependency graph."""

    source: str
    target: str


@dataclass(frozen=True)
class Reachability:
    """The source, hop budget and target of a reachability or closure question."""

    source: str
    depth: int
    target: str = ""


@dataclass(frozen=True)
class WavePair:
    """The two rollout waves whose intersection is the answer."""

    first: list[str]
    second: list[str]


@dataclass(frozen=True)
class Migration:
    """The component list before and after the cutover."""

    before: list[str]
    after: list[str]


GraphSpec = Reachability | WavePair | Migration


@dataclass(frozen=True)
class GraphQuery:
    """The question, its answer kind, any rendered payloads, and the spec-level facts."""

    question: str
    answer_kind: AnswerKind
    payloads: tuple[tuple[str, str], ...]
    spec: GraphSpec


def _render_edges(*, ticket: str, cluster: str, revision: int, edges: Sequence[Dependency], pad: int) -> str:
    lines = [f"dependency manifest {ticket} for {cluster}; revision {revision}", "  edges:"]
    for edge in edges:
        lines.append(f"    {edge.source} depends on {edge.target}")
    for i in range(pad):
        lines.append(f"    note {i + 1}: verified by import scan, no unresolved symbols")
    return "\n".join(lines)


def _render_wave(*, ticket: str, wave: int, members: list[str]) -> str:
    return f"rollout wave {wave} ({ticket}) components: {', '.join(members)}"


def _render_migration_log(*, ticket: str, phase: str, members: list[str]) -> str:
    return f"migration note log {ticket} — {phase}: {', '.join(members)}"


def _bfs(edges: Sequence[Dependency], source: str, depth: int) -> dict[str, int]:
    adjacency: dict[str, list[str]] = {}
    for edge in edges:
        adjacency.setdefault(edge.source, []).append(edge.target)
    distances = {source: 0}
    frontier = [source]
    for hop in range(1, depth + 1):
        next_frontier: list[str] = []
        for node in frontier:
            for neighbour in adjacency.get(node, ()):
                if neighbour not in distances:
                    distances[neighbour] = hop
                    next_frontier.append(neighbour)
        frontier = next_frontier
        if not frontier:
            break
    return distances


def _plant_graph(rng: random.Random, ctx: FamilyContext) -> tuple[list[str], list[Dependency]]:
    """A random acyclic graph over a sampled subset of the subject pool."""
    nodes = rng.sample(ctx.subject_pool, rng.randrange(12, 34))
    position = {node: index for index, node in enumerate(nodes)}
    edges: list[Dependency] = []
    seen: set[tuple[str, str]] = set()
    for _ in range(rng.randrange(len(nodes), len(nodes) * 2 + 8)):
        source, target = rng.choice(nodes), rng.choice(nodes)
        if source == target or (source, target) in seen:
            continue
        # Acyclic by construction: only forward edges in the sampled node order.
        if position[source] >= position[target]:
            source, target = target, source
        seen.add((source, target))
        edges.append(Dependency(source=source, target=target))
    if not edges:
        edges = [Dependency(source=nodes[0], target=nodes[1])]
    return nodes, edges


def _reachability_query(
    rng: random.Random, subfamily: str, nodes: Sequence[str], edges: Sequence[Dependency]
) -> GraphQuery:
    depth = rng.randrange(1, 5)
    source = rng.choice(nodes)
    reachable = {node: hop for node, hop in _bfs(edges, source, depth).items() if node != source}
    if subfamily == "closure_size":
        return GraphQuery(
            question=(
                f"How many components are reachable from {source} within {depth} hops through the recorded "
                f"dependency edges, not counting {source} itself? Answer with the integer only, then stop."
            ),
            answer_kind=AnswerKind.INT,
            payloads=(),
            spec=Reachability(source=source, depth=depth),
        )
    if reachable and rng.random() < 0.6:
        target = rng.choice(sorted(reachable, key=lambda node: (reachable[node], node)))
        question = (
            f"Using only the dependency edges recorded in this conversation, can {source} reach {target}? "
            f"Answer yes or no, and if yes give the number of hops on the shortest path. Then stop."
        )
    else:
        unreachable = [node for node in nodes if node != source and node not in reachable]
        if not unreachable:
            unreachable = [node for node in nodes if node != source]
        target = rng.choice(unreachable)
        question = (
            f"Using only the dependency edges recorded in this conversation, can {source} reach {target} "
            f"within {depth} hops? Answer yes or no, then stop."
        )
    return GraphQuery(
        question=question,
        answer_kind=AnswerKind.BOOLEAN_HOPS,
        payloads=(),
        spec=Reachability(source=source, depth=depth, target=target),
    )


def _intersection_query(rng: random.Random, split: str, nodes: Sequence[str]) -> GraphQuery:
    shared = rng.sample(nodes, rng.randrange(2, min(6, len(nodes))))
    first_only = [node for node in rng.sample(nodes, min(len(nodes), len(shared) + 4)) if node not in shared]
    second_only = [node for node in rng.sample(nodes, min(len(nodes), len(shared) + 4)) if node not in shared]
    wave_one = shared + first_only
    wave_two = shared + second_only
    rng.shuffle(wave_one)
    rng.shuffle(wave_two)
    payloads = []
    for wave, members in ((1, wave_one), (2, wave_two)):
        ticket = vocab.ticket_id(split, vocab.next_ticket_index(rng))
        payloads.append((ticket, _render_wave(ticket=ticket, wave=wave, members=members)))
    return GraphQuery(
        question=(
            "Which components appear in both rollout waves? List them as comma-separated identifiers, "
            "or answer none. Then stop."
        ),
        answer_kind=AnswerKind.ID_LIST,
        payloads=tuple(payloads),
        spec=WavePair(first=sorted(wave_one), second=sorted(wave_two)),
    )


def _difference_query(rng: random.Random, split: str, nodes: Sequence[str]) -> GraphQuery:
    before = rng.sample(nodes, rng.randrange(3, min(9, len(nodes))))
    dropped = rng.sample(before, rng.randrange(1, len(before)))
    after = [node for node in before if node not in dropped]
    payloads = []
    for phase, members in (("before the cutover", before), ("after the cutover", after)):
        ticket = vocab.ticket_id(split, vocab.next_ticket_index(rng))
        payloads.append((ticket, _render_migration_log(ticket=ticket, phase=phase, members=members)))
    return GraphQuery(
        question=(
            "Which components were listed in the migration note log before the cutover but not after it? "
            "List them as comma-separated identifiers, or answer none. Then stop."
        ),
        answer_kind=AnswerKind.ID_LIST,
        payloads=tuple(payloads),
        spec=Migration(before=sorted(before), after=sorted(after)),
    )


def _planted_blocks(
    rng: random.Random, ctx: FamilyContext, payloads: Sequence[tuple[str, str]], edges: Sequence[Dependency]
) -> list[tuple[str, str]]:
    """The sub-family's own ``(ticket, body)`` payloads, then the manifests carrying the edges."""
    blocks = list(payloads)
    ticket = vocab.ticket_id(ctx.split, vocab.next_ticket_index(rng))
    for start in range(0, len(edges), EDGES_PER_BLOCK):
        blocks.append(
            (
                ticket,
                _render_edges(
                    ticket=ticket,
                    cluster=rng.choice(ctx.subject_pool),
                    revision=start // EDGES_PER_BLOCK + 1,
                    edges=edges[start : start + EDGES_PER_BLOCK],
                    pad=rng.randrange(2, 8),
                ),
            )
        )
    return blocks


def build(
    ctx: FamilyContext,
    rng: random.Random,
    *,
    target_tokens: int,
    subfamily: str,
    seed: int,
) -> SamplePlan:
    nodes, edges = _plant_graph(rng, ctx)
    if subfamily in ("reachability", "closure_size"):
        query = _reachability_query(rng, subfamily, nodes, edges)
    elif subfamily == "set_intersection":
        query = _intersection_query(rng, ctx.split, nodes)
    else:
        query = _difference_query(rng, ctx.split, nodes)
    derivation: dict[str, Any] = {
        "nodes": nodes,
        "edges": [asdict(edge) for edge in edges],
        "subfamily": subfamily,
        "spec": asdict(query.spec),
    }
    answer = derive(derivation)

    blocks = _planted_blocks(rng, ctx, query.payloads, edges)
    records = [
        PlantedRecord(ordinal=ordinal, ticket=ticket, version="", body=body, signal_line=body)
        for ordinal, (ticket, body) in enumerate(blocks, start=1)
    ]

    # Distractors draw from subjects outside the planted graph, so no filler wave,
    # log or manifest can change the reachability or set answers.
    outside = [candidate for candidate in ctx.subject_pool if candidate not in set(nodes)]

    def fill() -> Unit:
        local = random.Random(rng.randrange(2**62))
        filler_ticket = vocab.ticket_id(ctx.split, vocab.next_ticket_index(local))
        kind = local.randrange(3)
        if kind == 0:
            body = _render_wave(
                ticket=filler_ticket,
                wave=local.randrange(3, 40),
                members=local.sample(outside, local.randrange(2, 6)),
            )
        elif kind == 1:
            body = _render_migration_log(
                ticket=filler_ticket,
                phase=local.choice(("before the cutover", "after the cutover")),
                members=local.sample(outside, local.randrange(2, 6)),
            )
        else:
            body = _render_edges(
                ticket=filler_ticket,
                cluster=local.choice(outside),
                revision=local.randrange(1, 40),
                edges=[
                    Dependency(source=local.choice(outside), target=local.choice(outside))
                    for _ in range(local.randrange(2, 6))
                ],
                pad=local.randrange(2, 7),
            )
        return ctx.factory.make(
            [Turn("user", f"record the manifest entry whose ticket is {filler_ticket}"), Turn("assistant", body)]
        )

    payload_units = [
        ctx.factory.make(
            [Turn("user", f"record the manifest entry whose ticket is {record.ticket}"), Turn("assistant", record.body)]
        )
        for record in records
    ]
    turns = assemble(
        ctx, rng, target_tokens=target_tokens, placed_units=payload_units, filler=fill, question=query.question
    )
    needles = needle_refs(turns, records, kind="structure_record", subject="graph")
    return SamplePlan(
        family="structure_queries",
        subfamily=subfamily,
        split=ctx.split,
        seed=seed,
        target_tokens=target_tokens,
        question=query.question,
        turns=tuple(turns),
        answer=answer,
        answer_kind=query.answer_kind,
        needles=needles,
        derivation=derivation,
        knobs={"nodes": len(nodes), "edges": len(edges)},
    )


def derive(spec: dict[str, Any]) -> str:
    """Recompute the answer from the planted graph or lists."""
    subfamily = spec["subfamily"]
    if subfamily in ("reachability", "closure_size"):
        query = Reachability(**spec["spec"])
        edges = [Dependency(**entry) for entry in spec["edges"]]
        reachable = {node: hop for node, hop in _bfs(edges, query.source, query.depth).items() if node != query.source}
        if subfamily == "closure_size":
            return str(len(reachable))
        if query.target in reachable:
            return f"yes, {reachable[query.target]} hops"
        return "no"
    if subfamily == "set_intersection":
        waves = WavePair(**spec["spec"])
        shared = sorted(set(waves.first) & set(waves.second))
    else:
        migration = Migration(**spec["spec"])
        shared = sorted(set(migration.before) - set(migration.after))
    return ", ".join(shared) if shared else "none"
