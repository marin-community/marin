# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""What a pretrained checkpoint predicts where SFT conversations end a turn, given pretraining's ``' ', EOS`` ends.

Pretraining documents end ``' ', <|end_of_text|>``. Mochi's SFT seeds each chat special token's LM-head column
from an anchor token (``<|eot_id|>`` from ``<|end_of_text|>``, ``<|reserved_special_token_3|>`` from ``' end'``),
so the first SFT step scores turn ends with the pretrained model's prior. On conversations of up to
``max_seq_len`` tokens from the highest-weight chat components of an SFT release, this records, at every scored
prediction of a turn-ending special token, the log probability of the target under the reseeded head, of a lone
space, of the end-of-text column and the top tokens. For the final turn of each conversation it also scores the
pretraining-style stop path: the conversation cut after its last content token, then a lone space, then EOS.
For reference it records the same quantities at training-mixture document ends. Results go to the job log.

    python -m experiments.grug.fast_track.sft_eos_probe --checkpoint <ckpt> --release <dir> --conversations 64
"""

import argparse
import collections
import dataclasses
import json
import logging

import equinox as eqx
import jax
import jax.numpy as jnp
import jmp
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.grug.attention import AttentionMask
from levanter.grug.sharding import compact_grug_mesh
from levanter.store.cache import CacheCatalog, TreeCache
from rigging.filesystem.storage_path import StoragePath
from transformers import AutoTokenizer

from experiments.grug.fast_track.activation_probe import BATCH_AXES, MP_POLICY, packed_sequences, restore
from experiments.grug.fast_track.attn_res_embed_probe import model_config
from experiments.grug.fast_track.model import SharedExpertPlacement, Transformer
from experiments.grug.fast_track.sft_eos_audit import END_OF_TEXT, EOT, LONE_SPACE, assistant_scored
from experiments.grug.fast_track.train import _cast_to_compute
from experiments.marin_tokenizer import marin_tokenizer

logger = logging.getLogger(__name__)

END_SPECIAL = 128011
# Mochi SFT's SPECIAL_TOKEN_ANCHORS (experiments/grug/moe_hero_ep/launch_hero_sft.py).
ANCHORS = {128006: 3560, 128007: 1984, 128002: 1781, 128003: 4320, 128005: 5507, 128011: 842, 128009: 128001}
COMPONENTS = 8
BATCH = 8
TOP = 5


def conversations(release: str, count: int, max_len: int) -> list[np.ndarray]:
    """Up to ``count`` whole conversations no longer than ``max_len``, spread over the top chat components."""
    manifest = json.loads((StoragePath(release) / "data.json").read_text())
    weights = manifest["train_weights"][0][1]
    catalog = CacheCatalog.load(manifest["cache_catalog"])
    chat = sorted((k for k in manifest["components"] if k.startswith("sft/")), key=lambda k: -weights.get(k, 0))
    per = -(-count // COMPONENTS)
    out = []
    exemplar = {"input_ids": np.zeros(0, np.int32)}
    for name in chat:
        entry = catalog.entry("train", name)
        cache = TreeCache.load_from_ledger(entry.cache_dir, exemplar, entry.ledger).as_sync_dataset()
        taken = 0
        for i in range(min(len(cache), 2000)):
            ids = np.asarray(cache[i]["input_ids"], np.int64)
            if len(ids) <= max_len and np.any(ids == EOT):
                out.append(ids)
                taken += 1
                if taken == per:
                    break
        logger.info("%s: %d conversations", name, taken)
        if len(out) >= count:
            break
    return out[:count]


def pad(docs: list[np.ndarray], seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    tokens = np.zeros((len(docs), seq_len), np.int32)
    segments = np.ones((len(docs), seq_len), np.int32)
    for i, d in enumerate(docs):
        tokens[i, : len(d)] = d
        segments[i, : len(d)] = 0
    return tokens, segments


def make_hidden():
    mp = jmp.get_policy(MP_POLICY)

    @eqx.filter_jit
    def hidden(model: Transformer, tokens: jax.Array, segments: jax.Array) -> jax.Array:
        model = _cast_to_compute(mp, model)
        out, _ = model(tokens, mask=AttentionMask.causal().with_segment_ids(segments), return_routing=True)
        return out

    return hidden


@jax.jit
def log_probs(hidden: jax.Array, head: jax.Array) -> jax.Array:
    logits = jnp.einsum("nh,hv->nv", hidden.astype(jnp.float32), head.astype(jnp.float32))
    return jax.nn.log_softmax(logits, axis=-1)


def score(model, head, step, mesh, rows: list[np.ndarray], picks: list[list[int]], seq_len: int) -> list[np.ndarray]:
    """Log-softmax rows at ``picks[i]`` positions of ``rows[i]``."""
    sharding = NamedSharding(mesh, P(BATCH_AXES, None))
    out: list[np.ndarray] = []
    for b in range(0, len(rows), BATCH):
        chunk = rows[b : b + BATCH]
        chunk += [np.zeros(1, np.int64)] * (BATCH - len(chunk))
        tokens, segments = pad(chunk, seq_len)
        h = np.asarray(step(model, jax.device_put(tokens, sharding), jax.device_put(segments, sharding)))
        for i in range(min(BATCH, len(rows) - b)):
            p = picks[b + i]
            out.append(np.asarray(log_probs(jnp.asarray(h[i, p]), head)) if p else np.zeros((0, head.shape[1])))
    return out


def summarize(label: str, rows: list[tuple[int, np.ndarray]], tok) -> None:
    """``rows``: (target id, log-softmax row) pairs."""
    by_target = collections.defaultdict(list)
    for target, lp in rows:
        by_target[target].append(lp)
    for target, lps in sorted(by_target.items()):
        lps = np.stack(lps)
        top = collections.Counter(int(t) for lp in lps for t in np.argsort(-lp)[:1])
        print(
            f"{label} target {target} {tok.decode([target])!r} n={len(lps)}: "
            f"loss {-lps[:, target].mean():.2f} (median {np.median(-lps[:, target]):.2f}) "
            f"P(target) {np.exp(lps[:, target]).mean():.4f} P(' ') {np.exp(lps[:, LONE_SPACE]).mean():.4f} "
            f"P(EOS col) {np.exp(lps[:, END_OF_TEXT]).mean():.4f} "
            f"top-1 {[(tok.decode([t]), round(c / len(lps), 3)) for t, c in top.most_common(TOP)]}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--conversations", type=int, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    tok = AutoTokenizer.from_pretrained(marin_tokenizer)
    cfg = dataclasses.replace(model_config(), moe_shared_placement=SharedExpertPlacement.FUSED)
    seq_len = cfg.max_seq_len
    docs = conversations(args.release, args.conversations, seq_len)
    print(f"{len(docs)} conversations, mean length {np.mean([len(d) for d in docs]):.0f}", flush=True)
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1, model_axis_size=1)
    with jax.set_mesh(mesh):
        model = restore(args.checkpoint, cfg, mesh)
        head = model.output_proj
        if head.shape[0] != cfg.hidden_dim:
            raise ValueError(f"output_proj {head.shape} is not [hidden, vocab]")
        special = np.array(sorted(ANCHORS))
        # Reseed on the host: the sharded head cannot be gathered by column without an explicit out sharding.
        head = np.array(jax.device_get(head), np.float32)  # a writable copy
        head[:, special] = head[:, np.array([ANCHORS[s] for s in special])]
        head = jax.device_put(head, NamedSharding(mesh, P(None, None)))
        step = make_hidden()

        # Turn ends: every scored prediction of a turn-ending special, plus the trailing space and EOS.
        picks, targets, finals, final_targets = [], [], [], []
        for ids in docs:
            scored = assistant_scored(ids)
            p = [
                i - 1 for i in range(1, len(ids)) if scored[i] and ids[i] in (EOT, END_SPECIAL, LONE_SPACE, END_OF_TEXT)
            ]
            p = [i for i in p if ids[i + 1] != LONE_SPACE or ids[i] == EOT]
            picks.append(p)
            targets.append([int(ids[i + 1]) for i in p])
            # The content token before the conversation's last turn-ending special (the trailing space comes after).
            last_content = max(i for i in range(len(ids) - 1) if ids[i] < 128000 and ids[i + 1] in (EOT, END_SPECIAL))
            finals.append(np.concatenate([ids[: last_content + 1], [LONE_SPACE]]))
            final_targets.append(int(ids[last_content + 1]))
        rows = score(model, head, step, mesh, docs, picks, seq_len)
        summarize(
            "SFT", [(t, lp) for ts, lps in zip(targets, rows, strict=True) for t, lp in zip(ts, lps, strict=True)], tok
        )

        # The pretraining-style stop at each conversation's final content token: P(' ') then P(EOS | ' ').
        alt = score(model, head, step, mesh, finals, [[len(f) - 2, len(f) - 1] for f in finals], seq_len)
        direct = np.array([lp[0][t] for lp, t in zip(alt, final_targets, strict=True)])
        space = np.array([lp[0][LONE_SPACE] for lp in alt])
        eos_after_space = np.array([lp[1][END_OF_TEXT] for lp in alt])
        print(
            f"final content token: mean P(actual next special, direct) "
            f"{np.exp(direct).mean():.4f}, P(' ') {np.exp(space).mean():.4f}, "
            f"P(EOS | ' ') {np.exp(eos_after_space).mean():.4f}, "
            f"P(' ' then EOS) {np.exp(space + eos_after_space).mean():.4f}; "
            f"median ratio (space path / direct) {np.median(np.exp(space + eos_after_space - direct)):.1f}",
            flush=True,
        )

        # Reference: training-mixture document ends (... last, ' ', EOS).
        tokens, _ = packed_sequences(8, seq_len)
        pre_rows = [tokens[i] for i in range(len(tokens))]
        pre_picks = [
            [i for i in range(seq_len - 2) if tokens[r, i + 1] == LONE_SPACE and tokens[r, i + 2] == END_OF_TEXT]
            for r in range(len(tokens))
        ]
        pre = score(model, head, step, mesh, pre_rows, pre_picks, seq_len)
        last = np.concatenate([lp for lp in pre if len(lp)])
        after = score(model, head, step, mesh, pre_rows, [[i + 1 for i in p] for p in pre_picks], seq_len)
        after = np.concatenate([lp for lp in after if len(lp)])
        print(
            f"pretraining doc ends n={len(last)}: at last content token P(' ') {np.exp(last[:, LONE_SPACE]).mean():.4f} "
            f"P(EOS direct) {np.exp(last[:, END_OF_TEXT]).mean():.5f}; at the space P(EOS) "
            f"{np.exp(after[:, END_OF_TEXT]).mean():.4f}",
            flush=True,
        )
    print("DONE")


if __name__ == "__main__":
    main()
