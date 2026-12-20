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
from typing import Any

from experiments.lce_synth import vocab
from experiments.lce_synth.families.base import FamilyContext, compile_turns, place_with_filler
from experiments.lce_synth.plan import Needle, SamplePlan
from experiments.lce_synth.text import Turn, Unit

SUBFAMILIES = ("reachability", "closure_size", "set_intersection", "set_difference")
SUBFAMILY_WEIGHTS = {
    "reachability": 0.34,
    "closure_size": 0.28,
    "set_intersection": 0.20,
    "set_difference": 0.18,
}
EDGES_PER_BLOCK = 6


def _render_edges(*, ticket: str, cluster: str, revision: int, edges: list[tuple[str, str]], pad: int) -> str:
    lines = [f"dependency manifest {ticket} for {cluster}; revision {revision}", "  edges:"]
    for source, target in edges:
        lines.append(f"    {source} depends on {target}")
    for i in range(pad):
        lines.append(f"    note {i + 1}: verified by import scan, no unresolved symbols")
    return "\n".join(lines)


def _render_wave(*, ticket: str, wave: int, members: list[str]) -> str:
    joined = ", ".join(members)
    return f"rollout wave {wave} ({ticket}) components: {joined}"


def _render_migration_log(*, ticket: str, phase: str, members: list[str]) -> str:
    joined = ", ".join(members)
    return f"migration note log {ticket} — {phase}: {joined}"


def _bfs(edges: list[tuple[str, str]], source: str, depth: int) -> dict[str, int]:
    adjacency: dict[str, list[str]] = {}
    for start, end in edges:
        adjacency.setdefault(start, []).append(end)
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
        raise ValueError(f"unknown structure subfamily {subfamily}")
    nodes = rng.sample(ctx.subject_pool, rng.randrange(12, 34))
    edges: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for _ in range(rng.randrange(len(nodes), len(nodes) * 2 + 8)):
        source, target = rng.choice(nodes), rng.choice(nodes)
        if source == target or (source, target) in seen:
            continue
        # Acyclic by construction: only forward edges in the sampled node order.
        if nodes.index(source) >= nodes.index(target):
            source, target = target, source
        seen.add((source, target))
        edges.append((source, target))
    if not edges:
        edges = [(nodes[0], nodes[1])]

    derivation: dict[str, Any] = {"nodes": nodes, "edges": [list(edge) for edge in edges], "subfamily": subfamily}
    payloads: list[str] = []

    if subfamily in ("reachability", "closure_size"):
        depth = rng.randrange(1, 5)
        source = rng.choice(nodes)
        distances = _bfs(edges, source, depth)
        reachable = {node: hop for node, hop in distances.items() if node != source}
        derivation["source"] = source
        derivation["depth"] = depth
        if subfamily == "reachability":
            if reachable and rng.random() < 0.6:
                target = rng.choice(sorted(reachable, key=lambda node: (reachable[node], node)))
                derivation["target"] = target
                question = (
                    f"Using only the dependency edges recorded in this conversation, can {source} reach {target}? "
                    f"Answer yes or no, and if yes give the number of hops on the shortest path. Then stop."
                )
            else:
                unreachable = [node for node in nodes if node != source and node not in reachable]
                if not unreachable:
                    unreachable = [node for node in nodes if node != source]
                target = rng.choice(unreachable)
                derivation["target"] = target
                question = (
                    f"Using only the dependency edges recorded in this conversation, can {source} reach {target} "
                    f"within {depth} hops? Answer yes or no, then stop."
                )
            answer_kind = "boolean_hops"
        else:
            question = (
                f"How many components are reachable from {source} within {depth} hops through the recorded "
                f"dependency edges, not counting {source} itself? Answer with the integer only, then stop."
            )
            answer_kind = "int"
    elif subfamily == "set_intersection":
        shared = rng.sample(nodes, rng.randrange(2, min(6, len(nodes))))
        first_only = [node for node in rng.sample(nodes, min(len(nodes), len(shared) + 4)) if node not in shared]
        second_only = [node for node in rng.sample(nodes, min(len(nodes), len(shared) + 4)) if node not in shared]
        wave_one = shared + first_only
        wave_two = shared + second_only
        rng.shuffle(wave_one)
        rng.shuffle(wave_two)
        derivation["waves"] = [sorted(wave_one), sorted(wave_two)]
        payloads.extend(
            [
                _render_wave(ticket=vocab.ticket_id(ctx.split, rng.randrange(10_000_000)), wave=1, members=wave_one),
                _render_wave(ticket=vocab.ticket_id(ctx.split, rng.randrange(10_000_000)), wave=2, members=wave_two),
            ]
        )
        question = (
            "Which components appear in both rollout waves? List them as comma-separated identifiers, "
            "or answer none. Then stop."
        )
        answer_kind = "id_list"
    else:
        before = rng.sample(nodes, rng.randrange(3, min(9, len(nodes))))
        dropped = rng.sample(before, rng.randrange(1, len(before)))
        after = [node for node in before if node not in dropped]
        derivation["before"] = sorted(before)
        derivation["after"] = sorted(after)
        payloads.extend(
            [
                _render_migration_log(
                    ticket=vocab.ticket_id(ctx.split, rng.randrange(10_000_000)),
                    phase="before the cutover",
                    members=before,
                ),
                _render_migration_log(
                    ticket=vocab.ticket_id(ctx.split, rng.randrange(10_000_000)),
                    phase="after the cutover",
                    members=after,
                ),
            ]
        )
        question = (
            "Which components were listed in the migration note log before the cutover but not after it? "
            "List them as comma-separated identifiers, or answer none. Then stop."
        )
        answer_kind = "id_list"

    answer = derive(derivation)

    blocks: list[str] = list(payloads)
    ticket = vocab.ticket_id(ctx.split, rng.randrange(10_000_000))
    for start in range(0, len(edges), EDGES_PER_BLOCK):
        chunk = edges[start : start + EDGES_PER_BLOCK]
        blocks.append(
            _render_edges(
                ticket=ticket,
                cluster=rng.choice(ctx.subject_pool),
                revision=start // EDGES_PER_BLOCK + 1,
                edges=chunk,
                pad=rng.randrange(2, 8),
            )
        )

    # Distractors draw from subjects outside the planted graph, so no filler wave,
    # log or manifest can change the reachability or set answers.
    outside = [candidate for candidate in ctx.subject_pool if candidate not in set(nodes)]

    def fill(index: int) -> Unit:
        local = random.Random(rng.randrange(2**62))
        filler_ticket = vocab.ticket_id(ctx.split, local.randrange(10_000_000))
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
                cluster=local.choice(ctx.subject_pool),
                revision=local.randrange(1, 40),
                edges=[
                    (local.choice(ctx.subject_pool), local.choice(ctx.subject_pool))
                    for _ in range(local.randrange(2, 6))
                ],
                pad=local.randrange(2, 7),
            )
        return ctx.factory.make(
            [Turn("user", f"record the manifest entry whose ticket is {filler_ticket}"), Turn("assistant", body)]
        )

    records = [
        ctx.factory.make([Turn("user", f"record the manifest entry whose ticket is {ticket}"), Turn("assistant", block)])
        for block in blocks
    ]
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
            kind="structure_record",
            subject="graph",
            ticket="",
            version="",
            span=block,
            turn_index=index_of[block],
        )
        for i, block in enumerate(blocks, start=1)
    )
    return SamplePlan(
        family="structure_queries",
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
        knobs={"nodes": len(nodes), "edges": len(edges)},
    )


def derive(spec: dict[str, Any]) -> str:
    """Recompute the answer from the planted graph or lists."""
    subfamily = spec["subfamily"]
    if subfamily in ("reachability", "closure_size"):
        distances = _bfs([tuple(edge) for edge in spec["edges"]], spec["source"], spec["depth"])
        reachable = {node: hop for node, hop in distances.items() if node != spec["source"]}
        if subfamily == "closure_size":
            return str(len(reachable))
        target = spec["target"]
        if target in reachable:
            return f"yes, {reachable[target]} hops"
        return "no"
    if subfamily == "set_intersection":
        first, second = (set(wave) for wave in spec["waves"])
        shared = sorted(first & second)
    else:
        shared = sorted(set(spec["before"]) - set(spec["after"]))
    return ", ".join(shared) if shared else "none"
