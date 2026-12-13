# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""In-cluster extraction for the local attention probe: one checkpoint's params, long training documents,
and the tokenizer's per-token strings, uploaded as a wandb artifact (CoreWeave storage is unreachable locally)."""

import dataclasses
import json
import os
import tempfile

import click
import equinox as eqx
import jax
import numpy as np
import wandb
from jax.sharding import AxisType, Mesh
from levanter.checkpoint import load_checkpoint
from levanter.store.cache import TreeCache
from levanter.tokenizers import load_tokenizer
from rigging.secrets import get_secret

from experiments.grug.fast_track.launch import (
    V16384_SEQSHUF_CACHE_DIR,
    V16384_TOKENIZER,
    V16384_VOCAB,
    _apply_settings,
    _h100_ladder_model,
    _h100_ladder_rung,
)
from experiments.grug.fast_track.model import Transformer

DOC_TOKENS = 4096
SCAN_DOCS = 20000
NUM_CANDIDATES = 60


def _json_default(value):
    return str(value)


@click.command()
@click.option("--checkpoint", required=True)
@click.option("--size", required=True)
@click.option("--model-set", multiple=True)
@click.option("--artifact", required=True)
def main(checkpoint: str, size: str, model_set: tuple[str, ...], artifact: str) -> None:
    settings = dict(item.split("=", 1) for item in model_set)
    cfg = dataclasses.replace(_h100_ladder_model(_h100_ladder_rung(size), dense=True), vocab_size=V16384_VOCAB)
    cfg = _apply_settings(cfg, settings)
    mesh = Mesh(
        np.array(jax.devices()[:1], dtype=object).reshape((1, 1, 1, 1)),
        ("replica_dcn", "data", "expert", "model"),
        axis_types=(AxisType.Explicit,) * 4,
    )
    out = tempfile.mkdtemp()
    with jax.set_mesh(mesh):
        template = eqx.filter_eval_shape(Transformer.init, cfg, key=jax.random.PRNGKey(0))
        model = load_checkpoint(template, checkpoint, subpath="params", mesh=mesh)
    leaves = jax.tree_util.tree_flatten_with_path(eqx.filter(model, eqx.is_array))[0]
    params = {jax.tree_util.keystr(path): np.asarray(leaf) for path, leaf in leaves}
    np.savez(os.path.join(out, "params.npz"), **params)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(dataclasses.asdict(cfg), f, default=_json_default, indent=1)
    print({k: v.shape for k, v in params.items()})

    cache = TreeCache.load(V16384_SEQSHUF_CACHE_DIR, {"input_ids": np.zeros((0,), np.int32)})
    num_docs = len(cache)
    rng = np.random.default_rng(0)
    scan = np.sort(rng.choice(num_docs, size=min(SCAN_DOCS, num_docs), replace=False))
    docs = [row["input_ids"] for row in cache.get_batch_sync(list(scan))]
    lengths = np.array([len(d) for d in docs])
    long_idx = [i for i, n in enumerate(lengths) if n >= DOC_TOKENS][:NUM_CANDIDATES]
    candidates = np.stack([np.asarray(docs[i][:DOC_TOKENS], np.int32) for i in long_idx])
    np.savez(
        os.path.join(out, "docs.npz"),
        candidates=candidates,
        candidate_rows=scan[long_idx],
        scanned_lengths=lengths,
        num_docs=num_docs,
    )
    print(f"{num_docs} docs; scanned {len(scan)}; {len(long_idx)} with >= {DOC_TOKENS} tokens")

    tok = load_tokenizer(V16384_TOKENIZER)
    strings = [tok.decode([i]) for i in range(V16384_VOCAB)]
    with open(os.path.join(out, "vocab_strings.json"), "w") as f:
        json.dump(strings, f)

    wandb.login(key=get_secret("WANDB_API_KEY"))
    run = wandb.init(project="marin_moe", entity="marin-community", job_type="probe-extract", name=artifact)
    art = wandb.Artifact(artifact, type="probe-data")
    art.add_dir(out)
    run.log_artifact(art)
    run.finish()


if __name__ == "__main__":
    main()
