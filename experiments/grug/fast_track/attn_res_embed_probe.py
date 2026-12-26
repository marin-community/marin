# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""What the Block AttnRes queries of mvb-d2048-3-belayarch (#13705) read from the token embedding.

The embedding is AttnRes source 0 and is a fixed vector per vocabulary token, ``s0(v) = gated(rmsnorm(E[v]))``, so
each gate's logit on it, ``q_g . rms_norm(s0(v))``, is a static per-token score that needs only the parameters. This
reads the embedding, its norms and every AttnRes query from one checkpoint (no optimizer state, no other weights),
scores all tokens against all gates, and uploads the scores, a token-frequency proxy and the frequent tokens' sources
as a W&B artifact for local analysis.

    python -m experiments.grug.fast_track.attn_res_embed_probe --checkpoint <ckpt dir> --artifact <name>
"""

import argparse
import asyncio
import dataclasses
import json
import logging
import os
import tempfile

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import tensorstore as ts
import wandb
from jax.sharding import AxisType, Mesh
from levanter.tensorstore_serialization import _create_ocdbt_spec, _list_ocdbt_keys
from rigging.filesystem.factory import url_to_fs
from rigging.secrets import require_secret
from transformers import AutoTokenizer

from experiments.grug.fast_track import launch, mvb_d2048
from experiments.grug.fast_track.model import GatedNormImplementation, Transformer, _gated_rms_norm, _stack_layer_indices
from experiments.marin_tokenizer import marin_tokenizer

logger = logging.getLogger(__name__)

QUERY_LEAVES = ("attn_res_query_attn", "attn_res_query_mlp")
MESH_AXES = ("replica_dcn", "data", "expert", "model")
FREQUENT_TOKENS = 32768


def model_config():
    """Run 3's model config, built as its launcher builds it."""
    rung = launch._h100_ladder_rung("gb200-d2048")
    model = dataclasses.replace(launch._h100_ladder_model(rung), vocab_size=launch.MARIN_TOKENIZER_VOCAB)
    return launch._apply_settings(model, launch._parse_settings(mvb_d2048.MODEL_SETTINGS))


def single_device_mesh() -> Mesh:
    devices = np.array(jax.devices()[:1], dtype=object).reshape((1,) * len(MESH_AXES))
    return Mesh(devices, MESH_AXES, axis_types=(AxisType.Explicit,) * len(MESH_AXES))


def read_array(checkpoint: str, key: str) -> np.ndarray:
    return np.asarray(ts.open(_create_ocdbt_spec(checkpoint, key)).result().read().result())


def leaf_key(path) -> str:
    return "params/" + "/".join(str(getattr(p, "name", getattr(p, "key", getattr(p, "idx", p)))) for p in path)


def load_subtree(checkpoint: str, abstract, prefix: tuple):
    """``abstract`` (a subtree of the abstract model at ``prefix``) with every array leaf read from the checkpoint."""
    leaves, treedef = jax.tree_util.tree_flatten_with_path(abstract)
    loaded = []
    for path, leaf in leaves:
        key = leaf_key((*prefix, *path))
        array = read_array(checkpoint, key)
        assert array.shape == tuple(leaf.shape), (key, array.shape, leaf.shape)
        loaded.append(jnp.asarray(array))
    return jax.tree_util.tree_unflatten(treedef, loaded)


@dataclasses.dataclass(frozen=True)
class Attr:
    name: str


def gate_queries(checkpoint: str, cfg, keys: list[str]) -> tuple[np.ndarray, list[str]]:
    """Every AttnRes query in gate order (attn_0, mlp_0, ..., mlp_{L-1}, final) and its label."""
    softmax_layers, kda_layers = _stack_layer_indices(cfg)
    by_layer: dict[int, dict[str, np.ndarray]] = {}
    for stack, indices in (("stacked_blocks", softmax_layers), ("kda_blocks", kda_layers)):
        if not indices:
            continue
        for leaf in QUERY_LEAVES:
            matches = [k for k in keys if k.startswith(f"params/{stack}/") and k.endswith(f"/{leaf}")]
            assert len(matches) == 1, (stack, leaf, matches)
            stacked = read_array(checkpoint, matches[0])
            assert stacked.shape[0] == len(indices), (matches[0], stacked.shape, indices)
            for row, layer in enumerate(indices):
                by_layer.setdefault(layer, {})[leaf] = stacked[row]
    rows, labels = [], []
    for layer in range(cfg.num_layers):
        rows += [by_layer[layer]["attn_res_query_attn"], by_layer[layer]["attn_res_query_mlp"]]
        kind = "kda" if layer in kda_layers else "mla"
        labels += [f"L{layer:02d}.attn({kind})", f"L{layer:02d}.mlp"]
    rows.append(read_array(checkpoint, "params/attn_res_query_final"))
    labels.append("final")
    return np.stack(rows).astype(np.float32), labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--check-metadata", nargs="*", default=[], help="Checkpoint dirs to report metadata.json for.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    for path in [args.checkpoint, *args.check_metadata]:
        fs, root = url_to_fs(path)
        print(f"METADATA {path}: {'present' if fs.exists(root.rstrip('/') + '/metadata.json') else 'MISSING'}")

    with jax.set_mesh(single_device_mesh()):
        probe(args)


def probe(args) -> None:
    cfg = model_config()
    # The kvstore lists every array as its ``<path>/zarr.json`` plus chunk keys: keep the array paths.
    keys = sorted(
        k[: -len("/zarr.json")] for k in asyncio.run(_list_ocdbt_keys(args.checkpoint)) if k.endswith("/zarr.json")
    )
    print("ATTN_RES/EMBED PARAMS", [k for k in keys if k.startswith("params/") and ("attn_res" in k or "embed" in k)])

    abstract = eqx.filter_eval_shape(Transformer.init, cfg, key=jax.random.PRNGKey(0))
    embed_norm = load_subtree(args.checkpoint, abstract.embed_norm, (Attr("embed_norm"),))
    embed_gated = (
        load_subtree(args.checkpoint, abstract.embed_gated_norm, (Attr("embed_gated_norm"),))
        if abstract.embed_gated_norm is not None
        else None
    )
    table = read_array(args.checkpoint, "params/token_embed").astype(np.float32)
    print("token_embed", table.shape)

    queries, labels = gate_queries(args.checkpoint, cfg, keys)
    print("queries", queries.shape)

    eps = cfg.layer_norm_eps
    sources, logits = [], []
    for start in range(0, table.shape[0], 8192):
        rows = jnp.asarray(table[start : start + 8192])
        s0 = _gated_rms_norm(embed_norm, embed_gated, rows, GatedNormImplementation.REFERENCE).astype(jnp.float32)
        normed = s0 * jax.lax.rsqrt(jnp.mean(jnp.square(s0), axis=-1, keepdims=True) + eps)
        sources.append(np.asarray(normed))
        logits.append(np.asarray(normed @ jnp.asarray(queries).T))
    src = np.concatenate(sources)
    logits = np.concatenate(logits)

    # Adam's second moment of an embedding row tracks how often the token occurs: a frequency proxy.
    nu_keys = [k for k in keys if k.endswith("/nu/token_embed")]
    assert len(nu_keys) == 1, nu_keys
    frequency = np.mean(read_array(args.checkpoint, nu_keys[0]).astype(np.float32), axis=-1)
    frequent = np.argsort(frequency)[::-1][:FREQUENT_TOKENS]

    tokenizer = AutoTokenizer.from_pretrained(marin_tokenizer)
    texts = [tokenizer.decode([i]) for i in range(table.shape[0])]
    for g, label in enumerate(labels):
        col = logits[frequent, g]
        order = frequent[np.argsort(col)]
        print(
            f"GATE {label:16s} |q|={np.linalg.norm(queries[g]):.3f} mean={col.mean():+.3f} std={col.std():.3f} "
            f"top={[texts[i] for i in order[::-1][:6]]} bottom={[texts[i] for i in order[:6]]}"
        )

    with tempfile.TemporaryDirectory() as tmp:
        np.savez_compressed(
            os.path.join(tmp, "embed_probe.npz"),
            logits=logits.astype(np.float16),
            frequency=frequency,
            queries=queries,
            labels=np.array(labels),
            frequent=frequent,
            frequent_source=src[frequent].astype(np.float16),
        )
        with open(os.path.join(tmp, "texts.json"), "w") as f:
            json.dump(texts, f)
        wandb.login(key=require_secret("WANDB_API_KEY"))
        run = wandb.init(project=os.environ.get("WANDB_PROJECT", "marin_moe"), job_type="analysis", name=args.artifact)
        artifact = wandb.Artifact(args.artifact, type="analysis")
        artifact.add_dir(tmp)
        run.log_artifact(artifact)
        run.finish()
    print("DONE")


if __name__ == "__main__":
    main()
