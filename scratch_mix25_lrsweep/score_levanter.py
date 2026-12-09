# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score held-out documents' next-token loss for a Mix25 ladder checkpoint at the 65,536-token training context.

Restores the checkpoint's authoritative weights with its pending router bias applied (``restore_weights``, as the
vLLM export does), packs the documents first-fit-decreasing into 65,536-token rows with segment ids (attention never
crosses documents, as in packed SFT training), and runs the training forward pass dropless: the expert axis is
collapsed and the MoE runs the trainer's own local dropless kernel (``_to_dropless_local``), the path its
``dropless_eval`` takes. Writes a per-document CSV: summed negative log-likelihood over every predicted token and over
assistant message bodies.

Usage: python scratch_mix25_lrsweep/score_levanter.py --size d512 --checkpoint s3://.../step-N \
    --docs s3://.../docs_v1.jsonl --label L --out s3://.../dir
"""

import argparse
import csv
import io
import json
import logging
import time

import fsspec
import jax
import numpy as np
from haliax.partitioning import set_mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.data.text.examples import GrugLmExample
from levanter.grug.sharding import compact_grug_mesh
from levanter.tokenizers import load_tokenizer
from marin.execution.lazy import materialized_config
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.grug.moe_hero_ep.launch_h100_ladder_sft import build_h100_ladder_sft_run
from experiments.grug.moe_hero_ep.launch_hero_sft import SFT_TOKENIZER
from experiments.grug.moe_hero_ep.model import Transformer
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest
from experiments.grug.moe_hero_ep.train import _BATCH_AXES, _to_dropless_local
from experiments.grug.moe_hero_ep.weights import restore_weights
from scratch_mix25_lrsweep.build_eval_set import CHECKPOINTS, CONTEXT, PREFIX

logger = logging.getLogger(__name__)

PAD_SEGMENT = -1
# Hopper's local dropless MoE kernel; the trainer's default ``sonic_cute`` is the Blackwell path.
DROPLESS_IMPLEMENTATION = "sonic"
# The SFT stores render one newline after each role header.
ASSISTANT_HEADER_TEXT = "<|start_header_id|>assistant<|end_header_id|>\n"
END_OF_TURN_TEXT = "<|eot_id|>"


def assistant_mask(ids: list[int], header: tuple[int, ...], end_of_turn: int) -> np.ndarray:
    mask, inside = np.zeros(len(ids), dtype=bool), False
    width = len(header)
    for index, token in enumerate(ids):
        if inside:
            mask[index] = True
            if token == end_of_turn:
                inside = False
        elif index >= width - 1 and tuple(ids[index - width + 1 : index + 1]) == header:
            inside = True
    return mask


def pack(lengths: list[int], row_len: int) -> list[list[int]]:
    """First-fit-decreasing bin packing of document indices into rows of at most row_len tokens."""
    rows: list[list[int]] = []
    free: list[int] = []
    for index in sorted(range(len(lengths)), key=lambda i: -lengths[i]):
        if lengths[index] > row_len:
            raise ValueError(f"document {index} has {lengths[index]} tokens, over the {row_len}-token row")
        slot = next((r for r, space in enumerate(free) if space >= lengths[index]), None)
        if slot is None:
            rows.append([])
            free.append(row_len)
            slot = len(rows) - 1
        rows[slot].append(index)
        free[slot] -= lengths[index]
    return rows


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=sorted(CHECKPOINTS), required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--docs", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--context-axis-size", type=int, default=1)
    # Diagnostic: one document per row instead of packing, on the first N documents.
    parser.add_argument("--one-doc-per-row", action="store_true")
    parser.add_argument("--max-docs", type=int, default=None)
    args = parser.parse_args()
    configure_coreweave_s3()

    handle = build_h100_ladder_sft_run(
        run_id=f"score-{args.size}", size=args.size, initialize_from=CHECKPOINTS[args.size], version="score-dev"
    )
    run_config = materialized_config(handle, PREFIX)
    model_config = run_config.model
    mp = run_config.trainer.trainer.mp
    assert model_config.max_seq_len == CONTEXT

    tokenizer = load_tokenizer(SFT_TOKENIZER)
    header = tuple(tokenizer.encode(ASSISTANT_HEADER_TEXT, add_special_tokens=False))
    (end_of_turn,) = tokenizer.encode(END_OF_TURN_TEXT, add_special_tokens=False)
    bos = tokenizer.bos_token_id

    with fsspec.open(args.docs, "r") as handle_:
        docs = [json.loads(line) for line in handle_ if line.strip()][: args.max_docs]
    ids = [list(doc["input_ids"]) for doc in docs]
    ids = [x if x[:1] == [bos] else [bos, *x] for x in ids]

    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1, context_axis_size=args.context_axis_size)
    batch_rows = int(np.prod([mesh.shape[a] for a in _BATCH_AXES if a in mesh.shape]))
    rows = [[i] for i in range(len(ids))] if args.one_doc_per_row else pack([len(x) for x in ids], CONTEXT)
    rows += [[] for _ in range(-len(rows) % batch_rows)]
    logger.info(
        "%d documents, %d tokens, %d rows of %d, %d rows per batch",
        len(ids),
        sum(map(len, ids)),
        len(rows),
        CONTEXT,
        batch_rows,
    )

    # Per document: [nll over all predicted tokens, predicted tokens, nll over assistant tokens, assistant tokens].
    totals = np.zeros((len(ids), 4), dtype=np.float64)
    masks = [assistant_mask(x, header, end_of_turn) for x in ids]
    if not any(mask.any() for mask in masks):
        raise ValueError(f"assistant header {header} matches no document")
    sharding = NamedSharding(mesh, P(_BATCH_AXES, None))
    metadata_digest = digest(json.loads((StoragePath(args.checkpoint) / "metadata.json").read_text()))

    with set_mesh(mesh):
        model = restore_weights(args.checkpoint, metadata_digest, model_config, mesh)

        @jax.jit
        def per_token_loss(model: Transformer, tokens: jax.Array, segments: jax.Array) -> jax.Array:
            batch = jax.vmap(lambda t, s: GrugLmExample.causal(t, segment_ids=s))(tokens, segments)
            compute = _to_dropless_local(mp.cast_to_compute(model), implementation=DROPLESS_IMPLEMENTATION)
            loss = compute.next_token_loss(
                batch.tokens, batch.loss_weight, mask=batch.attn_mask, reduction="none", logsumexp_weight=None
            )
            return jax.sharding.reshard(loss, sharding)

        for start in range(0, len(rows), batch_rows):
            began = time.time()
            tokens = np.zeros((batch_rows, CONTEXT), dtype=np.int32)
            segments = np.full((batch_rows, CONTEXT), PAD_SEGMENT, dtype=np.int32)
            spans: list[tuple[int, int, int, int]] = []  # (row, offset, doc, length)
            for r, row in enumerate(rows[start : start + batch_rows]):
                offset = 0
                for doc in row:
                    n = len(ids[doc])
                    tokens[r, offset : offset + n] = ids[doc]
                    segments[r, offset : offset + n] = doc
                    spans.append((r, offset, doc, n))
                    offset += n
            loss = per_token_loss(model, jax.device_put(tokens, sharding), jax.device_put(segments, sharding))
            loss = np.asarray(jax.device_get(loss), dtype=np.float64)
            for r, offset, doc, n in spans:
                # Position i predicts token i + 1; the last position of a document predicts across the boundary.
                values = loss[r, offset : offset + n - 1]
                assistant = masks[doc][1:]
                totals[doc] = (values.sum(), n - 1, values[assistant].sum(), assistant.sum())
            logger.info("rows %d-%d of %d in %.1fs", start, start + batch_rows - 1, len(rows), time.time() - began)

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["label", "set", "id", "tokens", "nll", "assistant_tokens", "assistant_nll"])
    for doc, (nll, n, assistant_nll, n_assistant) in zip(docs, totals, strict=True):
        writer.writerow([args.label, doc["set"], doc["id"], int(n), nll, int(n_assistant), assistant_nll])
    with fsspec.open(f"{args.out}/{args.label}.csv", "w") as handle_:
        handle_.write(buffer.getvalue())
    logger.info("wrote %s/%s.csv", args.out, args.label)


if __name__ == "__main__":
    main()
