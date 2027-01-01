# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""BF16 expert communication over ordinary collectives.

The ragged planner has already chosen the surviving assignments and their
expert-major row numbers. Send one input per token for large K, or only the
accepted assignments for small K. Return one row per assignment and reduce in
the original gate order at the token owner. No peer budget can drop a row.

For an overloaded link, gather the return table or stripe the same permutation
over two all-to-alls. All ranks must agree on the branch before a collective.
"""

import dataclasses
from collections.abc import Callable
from enum import StrEnum
from typing import NamedTuple, cast

import jax
import jax.numpy as jnp
from jax import Array

from levanter.grug._moe.common import _reduce_assignments
from levanter.grug._moe.ep_common import ExpertA2aParams
from levanter.grug._moe.sonic import sonic_gather_sum, sonic_gather_sum_available, sonic_pack_two_chunks

_INT32_MAX = (1 << 31) - 1


class Overflow(StrEnum):
    GATHER = "gather"
    STRIPED = "striped"


@dataclasses.dataclass(frozen=True)
class CompactExchange:
    """Static settings shared by the forward and backward of one local expert bank."""

    axis: str
    sync_axes: tuple[str, ...]
    width: int  # Rows per peer. Zero means use a single gather for small transfers.
    sparse: bool
    overflow: Overflow | None


def _stripe_width(rows: int, peers: int) -> int:
    # At most p separate links share a packet. Each contributes ceil(link / p).
    return rows // peers + peers - 1


def plan_exchange(
    *,
    axis: str,
    token_axes: tuple[str, ...],
    tokens: int,
    topk: int,
    capacity: int,
    features: int,
) -> CompactExchange:
    """Choose a packet size for the local token and total receiver capacities."""
    peers = jax.lax.axis_size(axis)
    n = tokens * topk
    # These are row counts. Row * feature offsets can exceed int32.
    if max(n * peers, capacity) > _INT32_MAX:
        raise OverflowError("Expert row counts exceed the ragged planner's int32 range. Split the microbatch.")
    mesh = jax.sharding.get_abstract_mesh()
    manual = (a for a in mesh.axis_names if a in mesh.manual_axes and mesh.shape[a] > 1)
    # Within EP every rank sees the same clipped counts. Other mesh dimensions
    # may have different traffic, including replicas of the token layout.
    axes = tuple(a for a in dict.fromkeys((*manual, *token_axes)) if a != axis and mesh.shape[a] > 1)
    # A single heavy link forces all replica groups onto the fallback.
    # Give replicated traffic more headroom. These budgets never clip routing.
    budget_percent = 125 if axes else 115
    quantum = 128 if n >= 1024 * peers else 1
    denom = 100 * peers * quantum
    width = min(n, capacity, (n * budget_percent + denom - 1) // denom * quantum)
    can_gather = peers * capacity <= _INT32_MAX
    if peers == 1 or (can_gather and (width == capacity or n < 128)):
        return CompactExchange(axis, (), 0, False, None)
    sparse = width < tokens
    if width >= min(n, capacity):
        return CompactExchange(axis, (), width, sparse, None)
    use_stripes = peers >= 8 or peers * capacity * features > _INT32_MAX
    relay_rows = peers * max(_stripe_width(capacity, peers), _stripe_width(n, peers))
    if relay_rows > _INT32_MAX:
        if not can_gather:
            raise OverflowError("Striped and gathered receiver rows exceed int32. Split the microbatch.")
        use_stripes = False

    return CompactExchange(axis, axes, width, sparse, Overflow.STRIPED if use_stripes else Overflow.GATHER)


class Routes(NamedTuple):
    """Integer maps from source gate slots to expert rows and back."""

    arrivals: tuple[Array, ...]  # Gathered token/gate index of each expert row.
    active: tuple[Array, ...]
    return_order: Array | None
    targets: Array | None
    send_order: Array | None
    inputs: Array | None
    dense: Array | None
    edge: Array
    owner: Array
    source: Array
    offset: Array
    loads: Array
    rank: Array
    fits: Array | None


def _prefix(values: Array, axis: int) -> Array:
    return jnp.cumsum(values, axis=axis, dtype=jnp.int32) - values


def _inverse(slot: Array, size: int, live: Array) -> Array:
    """Invert a partial permutation, discarding inactive positions."""
    index = jnp.arange(slot.size, dtype=jnp.int32)
    dest = jnp.where(live.reshape(-1), slot.reshape(-1), size)
    return jnp.zeros(size, jnp.int32).at[dest].set(index, mode="drop", wrap_negative_indices=False)


def _gather(values: Array, policy: CompactExchange) -> Array:
    return jax.lax.all_gather(values, policy.axis, axis=0, tiled=True)


def _exchange(values: Array, policy: CompactExchange) -> Array:
    return jax.lax.all_to_all(values, policy.axis, split_axis=0, concat_axis=0, tiled=True)


def make_routes(
    policy: CompactExchange,
    *,
    rank: Array,
    sorted_indices: Array,
    selected: Array,
    accepted: Array,
    clipped: tuple[Array, ...],
    dispatch_params: tuple[ExpertA2aParams, ...],
    return_params: tuple[ExpertA2aParams, ...],
    chunk_capacity: int,
) -> Routes:
    """Map the native plan at both ends of each source/owner link.

    Counts are indexed by token source, expert owner and expert within owner.
    At either endpoint the ordinal of an accepted row is the number of earlier
    accepted rows on that link plus its position within the expert. Each expert
    belongs to exactly one chunk.
    """
    p, experts = clipped[0].shape
    e = experts // p
    c = chunk_capacity
    chunks = len(clipped)
    chunk_experts = e // chunks
    n, m = accepted.size, chunks * c
    counts = sum(clipped).reshape(p, p, e)
    loads = jnp.sum(counts, axis=2, dtype=jnp.int32)
    before = _prefix(counts, axis=2)
    si = sorted_indices.astype(jnp.int32)
    inverse = jnp.zeros_like(si).at[si].set(jnp.arange(n, dtype=jnp.int32), unique_indices=True)
    ex = jnp.clip(selected, 0, experts - 1)
    live = accepted.reshape(-1)
    delta = jnp.where(live, inverse - dispatch_params[0].input_offsets[ex], 0)
    owner = jnp.where(live, ex // e, 0)
    edge = jnp.where(live, before[rank].reshape(-1)[ex] + delta, 0)
    dense = None
    if not policy.width or policy.overflow == Overflow.GATHER:
        starts = sum(
            jnp.where(params.send_sizes > 0, params.output_offsets + i * c, 0)
            for i, params in enumerate(dispatch_params)
        )
        dense = jnp.where(live, owner * m + cast(Array, starts)[ex] + delta, 0).reshape(accepted.shape)
    indices = _gather(si, policy) if not policy.sparse or dense is not None else None
    slot = jnp.arange(c, dtype=jnp.int32)
    arrivals, active, sources, offsets = [], [], [], []
    for i, params in enumerate(return_params):
        first = i * chunk_experts
        inbound = counts[:, rank, first : first + chunk_experts]
        ends = jnp.cumsum(inbound.T.reshape(-1), dtype=jnp.int32)
        # side="right" skips empty experts and consecutive empty source segments.
        lane = jnp.minimum(jnp.searchsorted(ends, slot, side="right"), ends.size - 1)
        src = lane % p
        local_ex = first + lane // p
        valid = slot < ends[-1]
        within = jnp.where(valid, slot - params.input_offsets[src * e + local_ex], 0)
        active.append(valid)
        sources.append(src)
        offsets.append(before[src, rank, local_ex] + within)
        if indices is not None:
            start = params.output_offsets[src * e + local_ex]
            origin = jnp.where(valid, start + within, 0)
            arrivals.append(src * n + indices[src * n + origin] if n else jnp.zeros_like(origin))
    source = jnp.concatenate(sources)
    offset = jnp.concatenate(offsets)
    fits = order = targets = send_order = inputs = None
    if policy.width:
        width = policy.width
        if policy.overflow is not None:
            worst = jnp.max(loads)
            if policy.sync_axes:
                worst = jax.lax.pmax(worst, policy.sync_axes)
            fits = worst <= width
        # Keep indices in bounds even on the unused side of a conditional.
        direct = source * width + jnp.minimum(offset, width - 1)
        order = _inverse(direct, p * width, jnp.concatenate(active) & (offset < width))
        targets = (owner * width + jnp.minimum(edge, width - 1)).reshape(accepted.shape)
        if policy.sparse:
            send_order = _inverse(targets, p * width, live & (edge < width))
            inputs = direct
    return Routes(
        tuple(arrivals),
        tuple(active),
        order,
        targets,
        send_order,
        inputs,
        dense,
        edge,
        owner,
        source,
        offset,
        loads,
        rank,
        fits,
    )


class _Stripes(NamedTuple):
    """Indices in the expert-to-token direction. Dispatch uses the inverse maps."""

    send: Array  # Expert row to slot in the first packet.
    relay: Array  # Slot in the second packet to row received at the relay.
    receive: Array  # Token assignment to row received from the relay.
    valid: Array  # True for occupied relay slots.
    first_size: int
    second_size: int


def _stripes(routes: Routes) -> _Stripes:
    """Route link row j through relay j % p so a single hot link fits within both packet bounds."""
    p = routes.loads.shape[0]
    w1 = _stripe_width(routes.source.size, p)
    w2 = _stripe_width(routes.edge.size, p)
    h = jnp.arange(p, dtype=jnp.int32)[:, None, None]
    # [relay, token source, expert owner]
    count = routes.loads[None, :, :] // p + (h < (routes.loads[None, :, :] % p)).astype(jnp.int32)
    sources = _prefix(count, axis=1)
    owners = _prefix(count, axis=2)
    hop = routes.offset % p
    send = hop * w1 + sources[hop, routes.source, routes.rank] + routes.offset // p
    hop = routes.edge % p
    recv = hop * w2 + owners[hop, routes.rank, routes.owner] + routes.edge // p
    cols = jnp.arange(w2, dtype=jnp.int32)

    def relay(sizes, starts, ends):
        owner = jnp.minimum(jnp.searchsorted(ends, cols, side="right"), p - 1)
        valid = cols < ends[-1]
        ordinal = cols - (ends - sizes)[owner]
        index = owner * w1 + jnp.where(valid, starts[owner] + ordinal, 0)
        return index, valid

    sizes = count[routes.rank]
    order, valid = jax.vmap(relay)(sizes, sources[routes.rank], owners[routes.rank] + sizes)
    return _Stripes(send, order.reshape(-1), recv, valid.reshape(-1), p * w1, p * w2)


def _take(x: Array, rows: Array) -> Array:
    # Keep row and feature dimensions separate. A D1280 gathered table has
    # 4,404,024 x 640 elements, so row * features does not fit in int32.
    return jax.lax.gather(
        x,
        rows.reshape(-1, 1),
        jax.lax.GatherDimensionNumbers(offset_dims=(1,), collapsed_slice_dims=(0,), start_index_map=(0,)),
        slice_sizes=(1, x.shape[1]),
        mode="promise_in_bounds",
    )


def _weighted(x: Array, rows: Array, topk: int, weights: Array | None) -> Array:
    values = _take(x, rows // topk)
    if weights is None:
        return values
    return (values.astype(jnp.float32) * weights[rows, None]).astype(x.dtype)


def _return_rows(
    values: tuple[Array, ...],
    routes: Routes,
    policy: CompactExchange,
    combine: Callable[[Array, Array], Array],
) -> Array:
    def direct(chunks):
        with jax.named_scope("ep_peer_return"):
            assert routes.return_order is not None and routes.targets is not None
            if len(chunks) == 2 and chunks[0].dtype == jnp.bfloat16 and sonic_gather_sum_available():
                packet = sonic_pack_two_chunks(chunks[0], chunks[1], routes.return_order)
            else:
                packet = _take(jnp.concatenate(chunks), routes.return_order)
            return combine(_exchange(packet, policy), routes.targets)

    def gathered(chunks):
        with jax.named_scope("ep_gather_return"):
            assert routes.dense is not None
            return combine(_gather(jnp.concatenate(chunks), policy), routes.dense)

    def striped(chunks):
        with jax.named_scope("ep_striped_return"):
            assert routes.targets is not None
            stripes = _stripes(routes)
            packed = _inverse(stripes.send, stripes.first_size, jnp.concatenate(routes.active))
            first = _exchange(_take(jnp.concatenate(chunks), packed), policy)
            second = _exchange(_take(first, stripes.relay), policy)
            return combine(second, stripes.receive.reshape(routes.targets.shape))

    if not policy.width:
        return gathered(values)
    if routes.fits is None:
        return direct(values)
    overflow = gathered if policy.overflow == Overflow.GATHER else striped
    return jax.lax.cond(routes.fits, direct, overflow, values)


@dataclasses.dataclass(frozen=True)
class RoutedExchange:
    """Bind the static plan to one batch. Only the array maps are saved for the pullback."""

    routes: Routes
    policy: CompactExchange
    accepted: Array

    def dispatch(self, x: Array, weights: Array | None = None) -> tuple[Array, ...]:
        """Return expert-major inputs, multiplying dy by its original fp32 gate in the backward."""
        routes, policy, accepted = self.routes, self.policy, self.accepted
        chunks, topk = len(routes.active), accepted.shape[1]

        def gathered(data):
            x, weights = data
            table = _gather(x, policy)
            gates = _gather(weights, policy) if weights is not None else None
            return tuple(_weighted(table, row, topk, gates) for row in routes.arrivals)

        def direct(data):
            x, weights = data
            assert routes.send_order is not None and routes.inputs is not None
            packet = _weighted(x, routes.send_order, topk, weights)
            return tuple(jnp.split(_take(_exchange(packet, policy), routes.inputs), chunks))

        def striped(data):
            x, weights = data
            stripes = _stripes(routes)
            # The input route is the inverse of the expert return route.
            src = _inverse(stripes.receive, stripes.second_size, accepted)
            first = _exchange(_weighted(x, src, topk, weights), policy)
            second = _exchange(_take(first, _inverse(stripes.relay, stripes.first_size, stripes.valid)), policy)
            safe = jnp.where(jnp.concatenate(routes.active), stripes.send, 0)
            return tuple(jnp.split(_take(second, safe), chunks))

        if not x.shape[0]:
            return (jnp.zeros((routes.active[0].size, x.shape[1]), x.dtype),) * chunks
        data = x, weights
        if not policy.sparse:
            return gathered(data)
        if routes.fits is None:
            return direct(data)
        overflow = gathered if policy.overflow == Overflow.GATHER else striped
        return jax.lax.cond(routes.fits, direct, overflow, data)

    def combine_rows(self, chunks: tuple[Array, ...], weights: Array | None = None) -> Array:
        """Return y or dx, then reduce on the source in the native gate order."""

        routes, policy, accepted = self.routes, self.policy, self.accepted

        def combine(table, positions):
            if sonic_gather_sum_available() and positions.size:
                gates = weights if weights is not None else accepted.astype(jnp.float32)
                return sonic_gather_sum(table, positions, gates)
            rows = _take(table, positions).reshape(*positions.shape, table.shape[-1])
            return _reduce_assignments(accepted[..., None], rows, weights)

        return _return_rows(chunks, routes, policy, combine)

    def return_dots(self, dots: tuple[Array, ...]) -> Array:
        """Return the per-assignment fp32 inner products needed for gate gradients."""
        routes, policy = self.routes, self.policy
        if routes.dense is not None:
            with jax.named_scope("ep_scalar_return"):
                return _gather(jnp.concatenate(dots), policy)[routes.dense]
        return _return_rows(tuple(a[:, None] for a in dots), routes, policy, lambda table, pos: table[:, 0][pos])
