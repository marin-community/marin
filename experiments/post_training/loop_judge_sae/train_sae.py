# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""TopK sparse autoencoder on extracted residual streams.

Trained per layer on the UNSUPERVISED corpus (every archived trace's windows
— labels never enter training). ~16k latents over the d-model residual, k=32
active per token (Gemma-Scope-style TopK). Reports fraction of variance
unexplained (FVU) and the dead-latent rate, per the coordinator plan.

CPU-or-GPU; the H100 job is the natural host but nothing here requires one.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def normalize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-feature mean/unit-var standardization; returns (z, mean, std)."""
    mean = x.mean(axis=0)
    std = x.std(axis=0) + 1e-6
    return (x - mean) / std, mean, std


class TopKSae:
    """W_enc z = relu(W_dec^T (x - b_pre)) kept to top-k; x_hat = W_dec z + b_pre."""

    def __init__(self, d_in: int, n_latent: int, k: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.k = k
        self.n_latent = n_latent
        self.b_pre = np.zeros(d_in, dtype=np.float32)
        # decoder init: d_in random unit directions (dec_rows are the atoms)
        w_dec = rng.normal(size=(n_latent, d_in)).astype(np.float32)
        self.w_dec = w_dec / np.linalg.norm(w_dec, axis=1, keepdims=True)
        self.w_enc = self.w_dec.T.copy()  # tied init
        self.b_latent = np.zeros(n_latent, dtype=np.float32)

    def encode(self, x: np.ndarray) -> np.ndarray:
        pre = self.b_latent + (x - self.b_pre) @ self.w_enc
        topk = np.argpartition(pre, -self.k, axis=1)[:, -self.k:]
        z = np.zeros_like(pre)
        np.put_along_axis(z, topk, np.take_along_axis(pre, topk, axis=1), axis=1)
        return np.maximum(z, 0.0)

    def decode(self, z: np.ndarray) -> np.ndarray:
        return z @ self.w_dec + self.b_pre

    def fvu(self, x: np.ndarray, batch: int = 4096) -> float:
        """Fraction of variance unexplained, summed over features."""
        total, resid = 0.0, 0.0
        for i in range(0, len(x), batch):
            xb = x[i : i + batch]
            err = self.decode(self.encode(xb)) - xb
            total += float(((xb - xb.mean(axis=0)) ** 2).sum())
            resid += float((err ** 2).sum())
        return resid / max(total, 1e-12)

    def dead_rate(self, x: np.ndarray, batch: int = 4096) -> float:
        """Fraction of latents never in any token's top-k."""
        seen = np.zeros(self.n_latent, dtype=bool)
        for i in range(0, len(x), batch):
            z = self.encode(x[i : i + batch])
            seen |= (z > 0).any(axis=0)
        return float(1.0 - seen.mean())

    def train(self, x: np.ndarray, steps: int, lr: float, batch: int, seed: int = 0) -> dict:
        rng = np.random.default_rng(seed)
        n = len(x)
        for step in range(steps):
            idx = rng.choice(n, size=batch, replace=False)
            xb = x[idx]
            z = self.encode(xb)
            x_hat = self.decode(z)
            err = x_hat - xb  # dL/dx_hat
            # grads: d b_pre = -sum(err); d w_dec (per latent) = z_j * err;
            # d b_latent(j) = err . w_dec_j for active j; d w_enc = outer(x-b_pre, dpre)
            g_b_pre = -err.sum(axis=0)
            self.b_pre -= lr * g_b_pre / batch
            # decoder rows update through z (treat z as fixed coefficients)
            g_dec = z.T @ err  # [n_latent, d]
            self.w_dec -= lr * g_dec / batch
            self.w_dec /= np.maximum(1e-8, np.linalg.norm(self.w_dec, axis=1, keepdims=True))
            # latent bias through active mask
            act = z > 0
            g_blat = (err @ self.w_dec.T) * act
            self.b_latent -= lr * g_blat.sum(axis=0) / batch
            if (step + 1) % max(1, steps // 10) == 0:
                print(f"  step {step + 1}/{steps}: fvu {self.fvu(x[:8192]):.4f}", flush=True)
        return {"fvu": self.fvu(x), "dead_rate": self.dead_rate(x)}


def main():
    parser = argparse.ArgumentParser(description="TopK SAE training on extracted residuals")
    parser.add_argument("--residuals", type=Path, required=True,
                        help="layer_<n>.npz from extract.py")
    parser.add_argument("--latents", type=int, default=16384)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data = np.load(args.residuals)
    x = data["residuals"].astype(np.float32)
    z, mean, std = normalize(x)
    sae = TopKSae(d_in=z.shape[1], n_latent=args.latents, k=args.k, seed=args.seed)
    print(f"training TopK SAE: {z.shape[0]} samples, d={z.shape[1]}, "
          f"{args.latents} latents, k={args.k}", flush=True)
    metrics = sae.train(z, steps=args.steps, lr=args.lr, batch=args.batch, seed=args.seed)
    print(f"final: fvu {metrics['fvu']:.4f}, dead rate {metrics['dead_rate']:.4f}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        w_dec=sae.w_dec, w_enc=sae.w_enc, b_pre=sae.b_pre, b_latent=sae.b_latent,
        x_mean=mean, x_std=std, k=np.int64(sae.k),
        **{f"metric_{k}": np.float64(v) for k, v in metrics.items()},
    )
    (args.out.with_suffix(".json")).write_text(json.dumps(
        {"latents": args.latents, "k": args.k, "steps": args.steps, **metrics}))


if __name__ == "__main__":
    main()
