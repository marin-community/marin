# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""What Mochi predicts where SFT conversations end a turn, before SFT, through SFT, and after it.

Pretraining documents end ``' ', <|end_of_text|>``; SFT turns end ``<|eot_id|>``, often after the template's end
marker ``<|reserved_special_token_3|>``. Mochi's SFT seeds each chat special token's LM-head column from an anchor
(``SPECIAL_TOKEN_ANCHORS`` in ``launch_hero_sft.py``), so ``<|eot_id|>`` starts as a copy of the end-of-text column.

On whole conversations from the top chat components of an SFT release, one per row, this records for each checkpoint
and LM head, at every scored prediction of ``<|eot_id|>``, the end marker, the trailing space and the end of text:
the log probability of the target, of a lone space, of the end-of-text column, of both chat end tokens, and the top
tokens; it records the same at every other scored special-token target, to show what the reseed does to them. At
each conversation's last content token it also scores the pretraining-style stop: the conversation cut there with a
lone space appended. It records the loss over all scored assistant tokens for scale. The base checkpoint
is scored with its raw head and with the reseeded head SFT step 0 sees; SFT checkpoints with their trained heads.

Each checkpoint writes ``<output>/results/<step>.json``; a retried job skips finished checkpoints.
"""

import dataclasses
import functools
import json
import logging
import operator
import time
from dataclasses import dataclass

import click
import jax
import jax.numpy as jnp
import levanter.tracker
import numpy as np
from haliax.partitioning import set_mesh
from jax.experimental import multihost_utils
from jax.sharding import PartitionSpec as P
from levanter.grug.attention import AttentionMask
from levanter.grug.sharding import compact_grug_mesh
from levanter.store.cache import CacheCatalog, TreeCache
from levanter.store.jagged_array import set_jagged_array_read_cache_bytes
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.cli import build_options
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.grug.dispatch import dispatch_grug_training_run
from experiments.grug.moe_hero_ep import model as hero_model
from experiments.grug.moe_hero_ep.hero_recipe import HERO_MODEL_CONFIG, HeroThroughputResult, with_transport_remat_mode
from experiments.grug.moe_hero_ep.launch_hero_sft import EXPECTED_ANCHOR_IDS, SPECIAL_TOKEN_ANCHORS
from experiments.grug.moe_hero_ep.launch_neuron_ablation import (
    MAX_RETRIES,
    NeuronAblationConfig,
    build_neuron_ablation,
    load_checkpoint_params,
)
from experiments.grug.moe_hero_ep.train import _apply_hero_ep_runtime_defaults, _to_dropless_local

logger = logging.getLogger(__name__)

BASE_CHECKPOINT = "s3://marin-us-east-02a/marin/grug/hero-lce-log65536sq-step390k/2026.08.19.2/checkpoints/step-393491"
SFT_ROOT = (
    "s3://marin-us-east-02a/marin/grug/hero-sft-fullab-step393k-v2/2026.11.10/expert-placement-1e80fa529585/checkpoints"
)
# The run's complete checkpoints; step-397242 has no metadata.json and is missing leaves.
SFT_STEPS = (397500, 398000, 398500, 399000, 399500, 400000, 400407)
RELEASE = "s3://marin-us-east-08a/marin/users/benfeuer/exp3-data-mix/2026.11.25-v10-1-balanced-toolconv/release-v10.1"
# Chat components of the release: high-weight chat, reasoning and code, and tool use, which ends turns with the
# end marker more often.
COMPONENTS = (
    "sft/source/nemotron_sft_v3/math_v3/train",
    "sft/source/nemotron_sft_v3/instruction_following_chat_v3/chat",
    "sft/source/nemotron_sft_v3/competitive_programming_v2/competitive_coding_python",
    "sft/source/nemotron_sft_v3/instruction_following_chat_v2/reasoning_on",
    "sft/source/nemotron_sft_v3/instruction_following_chat_v2/reasoning_off",
    "sft/source/open_swe_traces/v1_0/sweagent/minimax_m25/swe_rebench_v2",
    "sft/source/calibforge-relay/terminus2",
    "sft/source/ultrachat-persona-conversations",
)
PER_COMPONENT = 16
ROWS_SCANNED = 800
SEQ_LEN = 32768
BATCH_ROWS = 64
MAX_PICKS = 512
TOP = 5

HEADER_START = 128006
ASSISTANT_PREFIX = (128006, 78191, 128007, 198)
EOT = 128009
END_MARKER = 128011
END_OF_TEXT = 128001
LONE_SPACE = 220
FIRST_SPECIAL = 128000
WATCHED = (LONE_SPACE, END_OF_TEXT, EOT, END_MARKER)
"""Tokens whose log probability is recorded at every pick, after the target's."""

_BATCH_SPEC = P(("replica_dcn", "data", "expert"), None)


@dataclass(frozen=True)
class SftEosConfig:
    base: NeuronAblationConfig
    checkpoints: tuple[tuple[str, str], ...]
    """(label, path) pairs; the label ``base`` also scores the reseeded head."""
    output_path: str


def assistant_scored(ids: np.ndarray) -> np.ndarray:
    """``scored[i]``: the SFT loss scores predicting ``ids[i]`` (assistant bodies through the next header)."""
    n = len(ids)
    k = len(ASSISTANT_PREFIX)
    header_end = np.zeros(n, bool)
    if n >= k:
        windows = np.lib.stride_tricks.sliding_window_view(ids, k)
        header_end[k - 1 :] = np.all(windows == np.asarray(ASSISTANT_PREFIX), axis=1)
    latest_message = np.maximum.accumulate(np.where(ids == HEADER_START, np.arange(n), -1))
    latest_assistant = np.maximum.accumulate(np.where(header_end, np.arange(n), -1))
    return (latest_assistant >= latest_message) & (np.arange(n) > latest_assistant) & (latest_assistant >= 0)


def load_conversations() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Up to ``PER_COMPONENT`` whole conversations per component: padded tokens, lengths and component index."""
    manifest = json.loads((StoragePath(RELEASE) / "data.json").read_text())
    catalog = CacheCatalog.load(manifest["cache_catalog"])
    exemplar = {"input_ids": np.zeros(0, np.int32)}
    docs, sources = [], []
    for index, name in enumerate(COMPONENTS):
        entry = catalog.entry("train", name)
        if entry is None:
            raise ValueError(f"{name} is not in the release catalog")
        cache = TreeCache.load_from_ledger(entry.cache_dir, exemplar, entry.ledger).as_sync_dataset()
        rows = cache.get_batch(list(range(min(len(cache), ROWS_SCANNED))))
        taken = 0
        for row in rows:
            ids = np.asarray(row["input_ids"], np.int64)
            ends = (ids[1:] == EOT) | (ids[1:] == END_MARKER)
            if len(ids) >= SEQ_LEN or not np.any(ends & assistant_scored(ids)[1:] & (ids[:-1] < FIRST_SPECIAL)):
                continue
            docs.append(ids)
            sources.append(index)
            taken += 1
            if taken == PER_COMPONENT:
                break
        logger.info("EOSPROBE %s: %d conversations from %d rows", name, taken, len(rows))
    tokens = np.zeros((len(docs), SEQ_LEN), np.int32)
    for i, d in enumerate(docs):
        tokens[i, : len(d)] = d
    return tokens, np.array([len(d) for d in docs], np.int32), np.array(sources, np.int32)


@dataclass(frozen=True)
class Rows:
    """Rows of one probe pass with the positions it scores."""

    tokens: np.ndarray
    lengths: np.ndarray
    picks: np.ndarray
    """[rows, MAX_PICKS] positions whose next-token distribution is recorded; -1 is unused."""
    targets: np.ndarray
    loss_weight: np.ndarray
    """[rows, SEQ_LEN]: 1 where the SFT loss scores the prediction made at that position."""


def turn_end_rows(tokens: np.ndarray, lengths: np.ndarray) -> tuple[Rows, Rows]:
    """The conversations with their turn-end picks, and each cut after its last content token plus a lone space."""
    n = len(tokens)
    picks = -np.ones((n, MAX_PICKS), np.int32)
    targets = np.zeros((n, MAX_PICKS), np.int32)
    weight = np.zeros((n, SEQ_LEN), np.float32)
    cut = np.zeros_like(tokens)
    cut_lengths = np.zeros(n, np.int32)
    cut_picks = -np.ones((n, MAX_PICKS), np.int32)
    cut_targets = np.zeros((n, MAX_PICKS), np.int32)
    for r in range(n):
        ids = tokens[r, : lengths[r]].astype(np.int64)
        scored = assistant_scored(ids)
        weight[r, : len(ids) - 1] = scored[1:]
        chosen = [
            i - 1
            for i in range(1, len(ids))
            if scored[i] and (ids[i] >= FIRST_SPECIAL or (ids[i] == LONE_SPACE and ids[i - 1] == EOT))
        ]
        if len(chosen) > MAX_PICKS:
            logger.warning("EOSPROBE row %d has %d turn-end picks; keeping the last %d", r, len(chosen), MAX_PICKS)
            chosen = chosen[-MAX_PICKS:]
        picks[r, : len(chosen)] = chosen
        targets[r, : len(chosen)] = ids[np.asarray(chosen, np.int64) + 1]
        last = max(i for i in range(len(ids) - 1) if ids[i] < FIRST_SPECIAL and ids[i + 1] in (EOT, END_MARKER))
        cut[r, : last + 1] = ids[: last + 1]
        cut[r, last + 1] = LONE_SPACE
        cut_lengths[r] = last + 2
        cut_picks[r, :2] = (last, last + 1)
        cut_targets[r, :2] = ids[last + 1]
    return (
        Rows(tokens, lengths, picks, targets, weight),
        Rows(cut, cut_lengths, cut_picks, cut_targets, np.zeros_like(weight)),
    )


def segments_of(lengths: np.ndarray) -> np.ndarray:
    """Segment 0 for each row's conversation, 1 for its padding."""
    return (np.arange(SEQ_LEN)[None, :] >= lengths[:, None]).astype(np.int32)


def reseeded(head: jax.Array) -> jax.Array:
    """``head`` with each chat special token's column copied from its anchor, as SFT step 0 does."""
    ids = jnp.asarray([token for token, _ in SPECIAL_TOKEN_ANCHORS])
    sources = jnp.asarray(EXPECTED_ANCHOR_IDS)
    sharding = jax.typeof(head).sharding
    anchors = head.at[:, sources].get(out_sharding=P(sharding.spec[0], None))
    return head.at[:, ids].set(anchors, out_sharding=sharding)


@jax.jit
def head_stats(hidden, head, ids, picks, targets, loss_weight):
    """Per pick: log probabilities of the target and ``WATCHED`` tokens and the top tokens; per row: scored loss."""
    chosen = jax.vmap(lambda h, p: h[p])(hidden, jnp.maximum(picks, 0)).astype(jnp.float32)
    full = jax.sharding.reshard(head, P()).astype(jnp.float32)
    logits = jnp.einsum("bkd,dv->bkv", chosen, full)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    watched = jnp.zeros_like(targets)[..., None] + jnp.asarray(WATCHED, jnp.int32)
    wanted = jnp.concatenate([targets[..., None], watched], axis=-1)
    top_values, top_ids = jax.lax.top_k(log_probs, TOP)
    losses = hero_model.fused_linear_softmax_cross_entropy_loss(
        hidden,
        head,
        jnp.pad(ids[:, 1:], ((0, 0), (0, 1))).astype(jnp.int32),
        weight=None,
        reduction="none",
        logsumexp_weight=None,
        dtype=jnp.float32,
        implementation="xla_fast_bwd",
        block_sizes=hero_model._CE_BLOCK_SIZES,
    )
    out = {
        "log_probs": jnp.take_along_axis(log_probs, wanted, axis=-1),
        "top_ids": top_ids,
        "top_log_probs": top_values,
        "loss_sum": jnp.sum(losses * loss_weight, axis=1),
        "loss_count": jnp.sum(loss_weight, axis=1),
    }
    return jax.tree.map(lambda x: jax.sharding.reshard(x, P()), out)


def run_probe(config: SftEosConfig) -> None:
    base = config.base
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    to_dropless = functools.partial(_to_dropless_local, implementation=base.dropless_moe_implementation)
    cast = base.trainer.mp.cast_to_compute
    is_main = jax.process_index() == 0

    if is_main:
        tokens, lengths, sources = load_conversations()
        shape = np.array(tokens.shape, np.int32)
    else:
        shape = np.zeros(2, np.int32)
    shape = np.asarray(multihost_utils.broadcast_one_to_all(shape))
    if not is_main:
        tokens = np.zeros(tuple(shape), np.int32)
        lengths = np.zeros(shape[0], np.int32)
        sources = np.zeros(shape[0], np.int32)
    tokens, lengths, sources = (np.asarray(x) for x in multihost_utils.broadcast_one_to_all((tokens, lengths, sources)))
    logger.info("EOSPROBE %d conversations, mean length %.0f, max %d", len(tokens), lengths.mean(), lengths.max())
    whole, cut = turn_end_rows(tokens, lengths)

    @jax.jit
    def hidden_states(params, ids, segment_ids):
        mask = AttentionMask.causal().with_segment_ids(segment_ids)
        hidden, _ = to_dropless(cast(params))(ids, mask=mask)
        return hidden

    sharding = jax.sharding.NamedSharding(mesh, _BATCH_SPEC)

    def on_mesh(x: np.ndarray) -> jax.Array:
        return jax.make_array_from_callback(x.shape, sharding, functools.partial(operator.getitem, x))

    def score(params, heads: dict[str, jax.Array], rows: Rows) -> dict[str, dict[str, np.ndarray]]:
        n = len(rows.tokens)
        padded = -(-n // BATCH_ROWS) * BATCH_ROWS

        def fill(x: np.ndarray, value) -> np.ndarray:
            return np.concatenate([x, np.full((padded - n, *x.shape[1:]), value, x.dtype)])

        lengths = fill(rows.lengths, 1)
        tokens, picks, targets, weight = (
            fill(rows.tokens, 0),
            fill(rows.picks, -1),
            fill(rows.targets, 0),
            fill(rows.loss_weight, 0),
        )
        segments = segments_of(lengths)
        out: dict[str, list[dict[str, np.ndarray]]] = {name: [] for name in heads}
        for b in range(0, padded, BATCH_ROWS):
            batch = slice(b, b + BATCH_ROWS)
            ids = on_mesh(tokens[batch])
            hidden = hidden_states(params, ids, on_mesh(segments[batch]))
            for name, head in heads.items():
                stats = head_stats(
                    hidden, head, ids, on_mesh(picks[batch]), on_mesh(targets[batch]), on_mesh(weight[batch])
                )
                out[name].append(jax.tree.map(np.asarray, stats))
            del hidden
        return {
            name: {key: np.concatenate([p[key] for p in parts])[:n] for key in parts[0]} for name, parts in out.items()
        }

    with set_mesh(mesh):
        for label, path in config.checkpoints:
            result_path = StoragePath(prefix_join(config.output_path, f"results/{label}.json"))
            if bool(multihost_utils.broadcast_one_to_all(np.int32(is_main and result_path.exists()))):
                logger.info("EOSPROBE %s is already done", label)
                continue
            began = time.monotonic()
            params = load_checkpoint_params(base.model, path, mesh=mesh, mp=base.trainer.mp)
            loaded = time.monotonic()
            heads = {"trained": params.output_proj}
            if label == "base":
                heads = {"raw": params.output_proj, "reseeded": jax.jit(reseeded)(params.output_proj)}
            conversations = score(params, heads, whole)
            stop_path = score(params, heads, cut)
            del params, heads
            for name in conversations:
                c = conversations[name]
                logger.info(
                    "EOSPROBE %s/%s scored-token loss %.4f",
                    label,
                    name,
                    c["loss_sum"].sum() / c["loss_count"].sum(),
                )
            if is_main:
                result = {
                    "label": label,
                    "checkpoint": path,
                    "load_seconds": loaded - began,
                    "score_seconds": time.monotonic() - loaded,
                    "components": list(COMPONENTS),
                    "sources": sources.tolist(),
                    "lengths": lengths.tolist(),
                    "watched": list(WATCHED),
                    "conversation_picks": whole.picks.tolist(),
                    "conversation_targets": whole.targets.tolist(),
                    "conversation_inputs": np.take_along_axis(whole.tokens, np.maximum(whole.picks, 0), 1).tolist(),
                    "stop_targets": cut.targets[:, 0].tolist(),
                    "heads": {
                        name: {
                            "conversations": {k: v.tolist() for k, v in conversations[name].items()},
                            "stop_path": {
                                k: v[:, :2].tolist() for k, v in stop_path[name].items() if k.startswith(("log", "top"))
                            },
                        }
                        for name in conversations
                    },
                }
                result_path.write_text(json.dumps(result))
                logger.info(
                    "EOSPROBE wrote %s in %.0fs (load %.0fs)", result_path, time.monotonic() - began, loaded - began
                )


def _run_local(config: SftEosConfig) -> None:
    if config.base.tensorstore_cache_bytes is not None:
        set_jagged_array_read_cache_bytes(config.base.tensorstore_cache_bytes)
    config.base.trainer.initialize()
    run_probe(config)
    levanter.tracker.current_tracker().finish()


def run_sft_eos_probe(config: SftEosConfig) -> None:
    base = config.base
    _apply_hero_ep_runtime_defaults(
        inline_watch_enabled=False,
        processes_per_task=base.processes_per_task,
        moe_implementation=base.model.moe_implementation,
        remat_mode=base.model.remat_mode,
    )
    assert base.trainer.id is not None
    dispatch_grug_training_run(
        run_id=base.trainer.id,
        config=config,
        local_entrypoint=_run_local,
        resources=base.resources,
        processes_per_task=base.processes_per_task,
        max_retries_failure=MAX_RETRIES,
    )


@click.command()
@click.option("--run-id", required=True, help="Run identifier for the artifact name.")
@click.option("--labels", default="base," + ",".join(map(str, SFT_STEPS)), show_default=True)
@build_options
def main(run_id: str, labels: str) -> ArtifactStep[HeroThroughputResult]:
    paths = {"base": BASE_CHECKPOINT} | {str(s): f"{SFT_ROOT}/step-{s}" for s in SFT_STEPS}
    checkpoints = tuple((label, paths[label]) for label in labels.split(","))
    step = build_neuron_ablation(run_id=run_id, checkpoint=BASE_CHECKPOINT, arms=())

    def build_config(ctx: StepContext) -> SftEosConfig:
        base = dataclasses.replace(step.build_config(ctx), model=with_transport_remat_mode(HERO_MODEL_CONFIG))
        return SftEosConfig(base=base, checkpoints=checkpoints, output_path=ctx.output_path)

    return dataclasses.replace(step, run=run_sft_eos_probe, build_config=build_config)


if __name__ == "__main__":
    main()
