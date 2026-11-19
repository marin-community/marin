# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read-only check: per-matrix weight norms and stable ranks in completed final checkpoints.

Compares the batch128 MuonW-lr1 and MuonH-lr1 final checkpoints (step 6930). MuonH preserves each
matrix's initial Frobenius radius (per leading slice), so its norms are the initial radii; the ratio
W/H is the radial growth MuonW achieved. Stable rank ||W||_F^2 / ||W||_2^2 shows whether MuonH
compensated for the locked radius by concentrating the spectrum. No training; writes result.json.
"""

import asyncio
import json
import os
import re
import sys

import numpy as np
import tensorstore as ts

from levanter.checkpoint_manifest import read_manifest
from levanter.tensorstore_serialization import _create_ocdbt_spec, _list_ocdbt_keys
from rigging.filesystem.s3_compat import configure_coreweave_s3

ROOT = "s3://marin-us-east-02a/marin/kaiyuew/kma-d768-h100-b128-20261107"
RUNS = {
    "muonw-lr1": f"{ROOT}/muonw-lr1/589b11c1c00f4a468ee208b518899d27/checkpoints",
    "muonh-lr1": f"{ROOT}/muonh-lr1/4a52a1f616424082a5443ecddc7073a4/checkpoints",
}
MAX_SLICES_SVD = 8  # stable rank on at most this many leading slices per leaf (experts: first 8 of layer 0)


def find_step_dir(base):
    import fsspec

    fs, path = fsspec.core.url_to_fs(base)
    entries = [e for e in fs.glob(path.rstrip("/") + "/**/step-*") if re.search(r"step-(\d+)$", e) and fs.isdir(e)]
    steps = sorted(entries, key=lambda e: int(re.search(r"step-(\d+)$", e).group(1)))
    print(base, "steps:", [e.rsplit("/", 1)[-1] for e in steps], flush=True)
    return "s3://" + steps[-1] if not steps[-1].startswith("s3://") else steps[-1]


def export_botocore_credentials():
    """Give tensorstore the credentials that botocore/s3fs resolve on this host.

    On the loop's CoreWeave pods there are no CW_KEY_*/AWS_* variables, so configure_coreweave_s3
    is a no-op and tensorstore's default chain gets 403, while s3fs (botocore chain) can read.
    Export the resolved key/secret/token so tensorstore's "environment" credentials apply. Logs
    only the botocore method name, never the values.
    """
    if os.environ.get("AWS_ACCESS_KEY_ID") and os.environ.get("AWS_SECRET_ACCESS_KEY"):
        print("credentials: AWS_* already in environment", flush=True)
        return
    import botocore.session

    creds = botocore.session.get_session().get_credentials()
    if creds is None:
        print("credentials: botocore found none", flush=True)
        return
    frozen = creds.get_frozen_credentials()
    os.environ["AWS_ACCESS_KEY_ID"] = frozen.access_key
    os.environ["AWS_SECRET_ACCESS_KEY"] = frozen.secret_key
    if frozen.token:
        os.environ["AWS_SESSION_TOKEN"] = frozen.token
    print("credentials: exported from botocore method", getattr(creds, "method", "?"), flush=True)


async def leaf_stats(store):
    """Stream one leaf by its leading index (layer) so 4-D expert stacks never load whole."""
    shape = tuple(store.shape)
    if len(shape) < 2:  # 1-D gains (final_norm, embed_norm, ...): norm and mean only
        x = np.asarray(await store.read(), dtype=np.float64)
        n = float(np.sqrt((x**2).sum())) if x.size else 0.0
        return {"shape": list(shape), "fro_per_slice_mean": n, "fro_per_slice_min": n, "fro_per_slice_max": n,
                "rms": float(np.sqrt((x**2).mean())) if x.size else 0.0, "mean": float(x.mean()) if x.size else 0.0,
                "stable_rank_mean": 1.0}
    fro, per_expert, srank, sumsq, count = [], [], [], 0.0, 0
    n_lead = shape[0] if len(shape) >= 3 else 1
    for i in range(n_lead):
        x = np.asarray(await (store[i].read() if len(shape) >= 3 else store.read()), dtype=np.float32)
        slices = x.reshape((-1,) + x.shape[-2:])  # 3-D leaf: one matrix; 4-D: experts of this layer
        ss = np.einsum("kij,kij->k", slices, slices, dtype=np.float64)
        sumsq += float(ss.sum())
        count += x.size
        fro.extend(np.sqrt(ss).tolist())
        if len(shape) == 4:
            e = np.sqrt(ss)
            per_expert.append(float(e.std() / max(e.mean(), 1e-30)))
        for m in slices[: max(0, MAX_SLICES_SVD - len(srank))]:
            sv = np.linalg.svd(m.astype(np.float64), compute_uv=False)
            srank.append(float((sv**2).sum() / sv[0] ** 2))
    fro = np.asarray(fro)
    out = {
        "shape": list(shape),
        "fro_per_slice_mean": float(fro.mean()),
        "fro_per_slice_min": float(fro.min()),
        "fro_per_slice_max": float(fro.max()),
        "rms": float(np.sqrt(sumsq / count)),
        "stable_rank_mean": float(np.mean(srank)),
    }
    if per_expert:  # [layer, expert, in, out]: spread of per-expert norms within a layer ball
        out["expert_fro_cv"] = float(np.mean(per_expert))
    return out


async def read_run(step_dir):
    # Checkpoints with a manifest list their arrays there; older ones are enumerated from OCDBT keys.
    # Parameters live under ``.../params/...``; optimizer state (opt_state) is excluded.
    manifest = read_manifest(step_dir)
    if manifest is not None:
        paths = sorted(manifest.array_paths)
    else:
        keys = await _list_ocdbt_keys(step_dir)
        paths = sorted(k[: -len("/zarr.json")] for k in keys if k.endswith("/zarr.json"))
    arrays = [p for p in paths if re.search(r"(^|/)params/", p) and "opt_state" not in p]
    print(step_dir, "sample paths:", paths[:5], flush=True)
    print(step_dir, len(arrays), "model arrays", flush=True)
    stats = {}
    for p in arrays:
        store = await ts.open(_create_ocdbt_spec(step_dir, p), read=True)
        if len(store.shape) == 0:
            continue
        stats[p.split("params/", 1)[1]] = await leaf_stats(store)
    return stats


def main():
    configure_coreweave_s3()
    print("env has AWS key:", bool(os.environ.get("AWS_ACCESS_KEY_ID")), "CW key vars:", sorted(k for k in os.environ if k.startswith("CW_")), "FSSPEC_S3:", bool(os.environ.get("FSSPEC_S3")), "AWS_* names:", sorted(k for k in os.environ if k.startswith("AWS_")), flush=True)
    export_botocore_credentials()
    out_dir = os.environ.get("LOOP_RUN_DIR", ".")
    results = {}
    for name, base in RUNS.items():
        step_dir = find_step_dir(base)
        results[name] = {"step_dir": step_dir, "leaves": asyncio.run(read_run(step_dir))}
    w, h = results["muonw-lr1"]["leaves"], results["muonh-lr1"]["leaves"]
    rows = []
    for p in sorted(set(w) & set(h)):
        rows.append(
            {
                "leaf": p,
                "shape": w[p]["shape"],
                "w_over_h_fro": w[p]["fro_per_slice_mean"] / max(h[p]["fro_per_slice_mean"], 1e-12),
                "h_fro": h[p]["fro_per_slice_mean"],
                "w_fro": w[p]["fro_per_slice_mean"],
                "h_stable_rank": h[p]["stable_rank_mean"],
                "w_stable_rank": w[p]["stable_rank_mean"],
                "h_expert_cv": h[p].get("expert_fro_cv"),
                "w_expert_cv": w[p].get("expert_fro_cv"),
            }
        )
    for r in rows:
        print(json.dumps(r), flush=True)
    json.dump({"runs": results, "comparison": rows}, open(os.path.join(out_dir, "ckpt_norms.json"), "w"))
    commit_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "SOURCE_COMMIT")
    source_commit = open(commit_file).read().strip() if os.path.exists(commit_file) else None
    ratios = [r["w_over_h_fro"] for r in rows]
    summary = {
        "metrics": {
            "n_leaves": len(rows),
            "median_w_over_h_fro": float(np.median(ratios)) if rows else None,
            "min_w_over_h_fro": float(np.min(ratios)) if rows else None,
            "max_w_over_h_fro": float(np.max(ratios)) if rows else None,
        },
        "kind": "read-only checkpoint analysis (no training, so no W&B run)",
        "tracking_url": None,
        "source_commit": source_commit,
        "comparison": rows,
    }
    json.dump(summary, open(os.path.join(out_dir, "result.json"), "w"), indent=1)
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
