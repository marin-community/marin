# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""TopK sparse autoencoder for the loop-judge false-flag ablation.

Torch-backed (the training job runs on an H100; CPU numpy would be ~1000x
slower at 16k latents x 20k steps). The public API is numpy-in/numpy-out so
tests and Mac-side callers work unchanged; tensors live on
cuda when available.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def normalize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-feature mean/unit-var standardization; returns (z, mean, std)."""
    mean = x.mean(axis=0)
    std = x.std(axis=0) + 1e-6
    return (x - mean) / std, mean, std


class TopKSae:
    """W_enc z = relu(W_dec^T (x - b_pre)) kept to top-k; x_hat = W_dec z + b_pre."""

    def __init__(self, d_in: int, n_latent: int, k: int, seed: int = 0):
        self.k = k
        self.n_latent = n_latent
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # generator device must match the parameter device (torch.randn raises
        # on a cpu generator feeding cuda tensors — the r1 train job died here)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        self.b_pre = torch.zeros(d_in, device=self.device)
        # decoder init: d_in random unit directions (dec_rows are the atoms)
        w_dec = torch.randn(n_latent, d_in, generator=generator, device=self.device)
        self.w_dec = w_dec / w_dec.norm(dim=1, keepdim=True)
        self.w_enc = self.w_dec.T.clone()  # tied init
        self.b_latent = torch.zeros(n_latent, device=self.device)

    def _t(self, x: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(x), device=self.device)

    def encode_t(self, x: torch.Tensor) -> torch.Tensor:
        pre = self.b_latent + (x - self.b_pre) @ self.w_enc
        topk = torch.topk(pre, self.k, dim=1).indices
        z = torch.zeros_like(pre)
        z.scatter_(1, topk, pre.gather(1, topk))
        return torch.relu(z)

    def encode(self, x: np.ndarray) -> np.ndarray:
        return self.encode_t(self._t(x)).cpu().numpy()

    def decode(self, z: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
        torch_input = isinstance(z, torch.Tensor)
        zt = z if torch_input else self._t(z)
        out = zt @ self.w_dec + self.b_pre
        return out if torch_input else out.cpu().numpy()

    def fvu(self, x: np.ndarray, batch: int = 4096) -> float:
        """Fraction of variance unexplained, summed over features."""
        xt = self._t(x)
        total, resid = 0.0, 0.0
        for i in range(0, len(xt), batch):
            xb = xt[i : i + batch]
            err = self.decode(self.encode_t(xb)) - xb
            total += float(((xb - xb.mean(axis=0)) ** 2).sum())
            resid += float((err**2).sum())
        return resid / max(total, 1e-12)

    def dead_rate(self, x: np.ndarray, batch: int = 4096) -> float:
        """Fraction of latents never in any token's top-k."""
        xt = self._t(x)
        seen = torch.zeros(self.n_latent, dtype=torch.bool, device=self.device)
        for i in range(0, len(xt), batch):
            z = self.encode_t(xt[i : i + batch])
            seen |= (z > 0).any(axis=0)
        return float(1.0 - seen.float().mean())

    def train(self, x: np.ndarray, steps: int, lr: float, batch: int, seed: int = 0) -> dict:
        generator = torch.Generator(device=self.device).manual_seed(seed)
        xt = self._t(x)
        n = len(xt)
        for step in range(steps):
            idx = torch.randint(0, n, (batch,), generator=generator, device=self.device)
            xb = xt[idx]
            z = self.encode_t(xb)
            x_hat = z @ self.w_dec + self.b_pre
            err = x_hat - xb  # dL/dx_hat
            # grads: d b_pre = -sum(err); d w_dec (per latent) = z_j * err;
            # d b_latent(j) = err . w_dec_j for active j; d w_enc = outer(x-b_pre, dpre)
            self.b_pre -= lr * (-err.sum(axis=0)) / batch
            # decoder rows update through z (treat z as fixed coefficients)
            self.w_dec -= lr * (z.T @ err) / batch
            self.w_dec /= self.w_dec.norm(dim=1, keepdim=True).clamp_min(1e-8)
            # latent bias through active mask
            act = z > 0
            self.b_latent -= lr * ((err @ self.w_dec.T) * act).sum(axis=0) / batch
            if (step + 1) % max(1, steps // 10) == 0:
                print(f"  step {step + 1}/{steps}: fvu {self.fvu(x[:8192]):.4f}", flush=True)
        return {"fvu": self.fvu(x), "dead_rate": self.dead_rate(x)}

    def state_numpy(self) -> dict[str, np.ndarray]:
        return {name: getattr(self, name).cpu().numpy() for name in ("w_dec", "w_enc", "b_pre", "b_latent")}


def main():
    parser = argparse.ArgumentParser(description="TopK SAE training on extracted residuals")
    parser.add_argument("--residuals", type=Path, required=True, help="layer_<n>.npz from extract.py")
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
    print(
        f"training TopK SAE on {sae.device}: {z.shape[0]} samples, d={z.shape[1]}, "
        f"{args.latents} latents, k={args.k}",
        flush=True,
    )
    metrics = sae.train(z, steps=args.steps, lr=args.lr, batch=args.batch, seed=args.seed)
    print(f"final: fvu {metrics['fvu']:.4f}, dead rate {metrics['dead_rate']:.4f}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    state = sae.state_numpy()
    np.savez_compressed(
        args.out,
        w_dec=state["w_dec"],
        w_enc=state["w_enc"],
        b_pre=state["b_pre"],
        b_latent=state["b_latent"],
        x_mean=mean,
        x_std=std,
        k=np.int64(sae.k),
        **{f"metric_{k}": np.float64(v) for k, v in metrics.items()},
    )
    (args.out.with_suffix(".json")).write_text(
        json.dumps({"latents": args.latents, "k": args.k, "steps": args.steps, **metrics})
    )


if __name__ == "__main__":
    main()
