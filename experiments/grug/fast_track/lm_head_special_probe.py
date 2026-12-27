# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""What a checkpoint's embedding and LM-head rows say about whether chat special tokens were ever trained.

A token that never occurs gets no embedding gradient, so its input row and Adam second moment stay at their
initial values, while its LM-head column is only ever pushed down. This prints, for BOS, EOS, the chat special
ids, a few untrained reserved ids and some ordinary anchors: row and column norms, the optimizer second moments,
cosines against the EOS column and the mean reserved column, and nearest tokens by cosine.

    python -m experiments.grug.fast_track.lm_head_special_probe --checkpoint <ckpt>
"""

import argparse
import asyncio

import numpy as np
from levanter.tensorstore_serialization import _list_ocdbt_keys
from transformers import AutoTokenizer

from experiments.grug.fast_track.attn_res_embed_probe import read_array
from experiments.marin_tokenizer import marin_tokenizer

SPECIALS = list(range(128000, 128016))
RESERVED = list(range(128050, 128256))
ORDINARY = [220, 13, 198, 842, 1781, 4320, 5507, 27, 366]
NEIGHBORS = 6
VOCAB = 128256


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-30)


def describe(name: str, table: np.ndarray, tok, nu: np.ndarray | None) -> None:
    """``table``: [V, D] rows (embedding rows or LM-head columns)."""
    norms = np.linalg.norm(table, axis=1)
    u = unit(table)
    reserved_mean = unit(u[RESERVED].mean(axis=0))
    print(
        f"== {name}: median norm {np.median(norms):.4f}; reserved {np.mean(norms[RESERVED]):.4f} "
        f"± {np.std(norms[RESERVED]):.4f}; mean cos among reserved {np.mean(u[RESERVED] @ u[RESERVED].T):.3f}",
        flush=True,
    )
    for i in [*SPECIALS, *RESERVED[:2], RESERVED[-1], *ORDINARY]:
        sims = u @ u[i]
        sims[i] = -2
        near = np.argsort(-sims)[:NEIGHBORS]
        nu_text = "" if nu is None else f" nu {nu[i]:.3e} (median {np.median(nu):.3e})"
        print(
            f"{name} {i} {tok.convert_ids_to_tokens(i)!r}: norm {norms[i]:.4f}{nu_text} "
            f"cos(EOS) {u[i] @ u[128001]:+.3f} cos(reserved mean) {u[i] @ reserved_mean:+.3f} "
            f"near {[(tok.convert_ids_to_tokens(int(j)), round(float(sims[j]), 3)) for j in near]}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(marin_tokenizer)
    keys = sorted(
        k[: -len("/zarr.json")] for k in asyncio.run(_list_ocdbt_keys(args.checkpoint)) if k.endswith("/zarr.json")
    )
    relevant = [k for k in keys if any(s in k for s in ("embed", "output_proj", "lm_head"))]
    print("keys:", relevant, flush=True)
    params = [k for k in relevant if k.startswith("params/")]
    for key in params:
        table = read_array(args.checkpoint, key).astype(np.float32)
        if not any(s >= VOCAB for s in table.shape):
            print(f"{key}: shape {table.shape}, no vocab axis; skipped", flush=True)
            continue
        vocab_axis = next(axis for axis, s in enumerate(table.shape) if s >= VOCAB)
        table = np.moveaxis(table, vocab_axis, 0).reshape(table.shape[vocab_axis], -1)
        leaf = key.split("/")[-1]
        nu_keys = [k for k in relevant if not k.startswith("params/") and k.endswith("/" + leaf) and "nu" in k]
        nu = None
        if nu_keys:
            moment = read_array(args.checkpoint, nu_keys[0]).astype(np.float32)
            moment = np.moveaxis(moment, vocab_axis, 0).reshape(moment.shape[vocab_axis], -1)
            nu = moment.mean(axis=1)
            print(f"{key}: second moment from {nu_keys[0]}", flush=True)
        describe(key, table, tok, nu)
    print("DONE")


if __name__ == "__main__":
    main()
