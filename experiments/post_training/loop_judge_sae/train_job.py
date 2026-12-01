# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Iris entrypoint for the loop-judge SAE training job (mochi-sae-gemma-train).

Runs inside the job after the default uv sync of the branch workspace. Reads
the extraction output (layer_<n>.npz + meta.json) from regional S3
(marin-rno2a), trains one TopK SAE per layer, runs interpretation for the
post-filter's top features, and writes SAE npz + metrics + span reports back
to S3. All I/O stays in-region per the coordinator ruling; only the small
reports come back to the Mac.
"""

import argparse
import json
import shutil
from pathlib import Path

from rigging.filesystem.buckets import filesystem_for


def _copy_from_s3(url: str, local: Path) -> Path:
    fs, path = filesystem_for(url)
    print(f"downloading {url} -> {local}", flush=True)
    fs.get(path, str(local))
    return local


def _copy_to_s3(local: Path, url: str) -> None:
    fs, path = filesystem_for(url)
    print(f"uploading {local} -> {url}", flush=True)
    fs.put(str(local), path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Loop-judge SAE training (Iris job)")
    parser.add_argument("--layers-prefix", required=True,
                        help="full s3:// URL prefix holding layer_<n>.npz + meta.json")
    parser.add_argument("--layers", type=int, nargs="+", default=[15, 25])
    parser.add_argument("--latents", type=int, default=16384)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--interpret-top", type=int, default=64,
                        help="latents per layer to span-report (top-|w| from a quick probe)")
    parser.add_argument("--local-dir", default="/tmp/sae_train")
    args = parser.parse_args()

    local = Path(args.local_dir)
    if local.exists():
        shutil.rmtree(local)
    local.mkdir(parents=True, exist_ok=True)

    import numpy as np  # noqa: PLC0415  # module is import-safe on CPU

    from experiments.post_training.loop_judge_sae.interpret import (  # noqa: PLC0415  # heavy GPU deps
        spans_for_latent,
    )
    from experiments.post_training.loop_judge_sae.train_sae import (  # noqa: PLC0415  # heavy GPU deps
        TopKSae,
        normalize,
    )

    prefix = args.layers_prefix.rstrip("/")
    summary = {"layers": {}, "args": vars(args)}
    for layer in args.layers:
        layer_dir = local / f"layer_{layer}"
        layer_dir.mkdir(parents=True, exist_ok=True)
        residuals_local = _copy_from_s3(f"{prefix}/layer_{layer}.npz",
                                        layer_dir / f"layer_{layer}.npz")
        _copy_from_s3(f"{prefix}/meta.json", layer_dir / "meta.json")

        data = np.load(residuals_local)
        x = data["residuals"].astype(np.float32)
        z, mean, std = normalize(x)
        sae = TopKSae(d_in=z.shape[1], n_latent=args.latents, k=args.k, seed=0)
        print(f"layer {layer}: training TopK SAE on {sae.device}: {z.shape[0]} samples, "
              f"d={z.shape[1]}, {args.latents} latents, k={args.k}", flush=True)
        metrics = sae.train(z, steps=args.steps, lr=args.lr, batch=args.batch, seed=0)
        print(f"layer {layer}: fvu {metrics['fvu']:.4f}, dead rate {metrics['dead_rate']:.4f}",
              flush=True)

        sae_path = layer_dir / f"sae_layer_{layer}.npz"
        state = sae.state_numpy()
        np.savez_compressed(
            sae_path,
            w_dec=state["w_dec"], w_enc=state["w_enc"], b_pre=state["b_pre"],
            b_latent=state["b_latent"],
            x_mean=mean, x_std=std, k=np.int64(sae.k),
            **{f"metric_{k}": np.float64(v) for k, v in metrics.items()},
        )

        # Interpretation: span-report the most-active latents (by activation
        # frequency at k) — the post-filter's feature selection happens later
        # on the Mac; this report makes the trained SAE readable on its own.
        enc = sae.encode(z[:20000])
        active = np.asarray((enc > 0).sum(axis=0)).ravel()
        top_latents = [int(i) for i in np.argsort(-active)[:args.interpret_top]]
        report = {}
        for lat in top_latents:
            report[f"latent_{lat}"] = spans_for_latent(
                sae_path, residuals_local, lat, top_k=5, context_tokens=128)
        spans_path = layer_dir / f"spans_layer_{layer}.json"
        spans_path.write_text(json.dumps(report, indent=1))

        _copy_to_s3(sae_path, f"{prefix}/sae_layer_{layer}.npz")
        _copy_to_s3(spans_path, f"{prefix}/spans_layer_{layer}.json")
        summary["layers"][str(layer)] = {"metrics": metrics, "n_samples": int(z.shape[0]),
                                        "top_latents": top_latents}

    summary_path = local / "train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=1))
    _copy_to_s3(summary_path, f"{prefix}/train_summary.json")
    print("training job complete", flush=True)


if __name__ == "__main__":
    main()
