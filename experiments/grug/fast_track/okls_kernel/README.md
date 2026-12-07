# okls_kernel: fast Online KL-Shampoo directions in JAX

Status: work in progress (2026-12-06). Not released. License: TBD (placeholder; the authors will choose).

`okls_kernel` computes the update direction of **Online KL-Shampoo (OKLS)**, from the tilde-research
`online-kl-shampoo-release`. It is written for many small matrices spread over several GPUs, for example the
expert banks of a mixture-of-experts transformer. It depends only on JAX and optax.

## Algorithm

Each weight matrix G (m × n) carries a momentum M, two Kronecker factors S_a (m × m) and S_b (n × n), and their
inverse square roots P_a and P_b. For the release defaults (β1 = 0.9684, β2 = 0.9482, ε = 1e-9), each step does:

```
first nonzero gradient:  S_a = sqrt(m / (n |G|²)) G Gᵀ + (|S_a|_F / sqrt(m) + ε) I    (likewise S_b);  P = S^-1/2
M  <- β1 M + (1 - β1) G;    N = (1 - β1) G + β1 M                                      (Nesterov)
S_a <- β2 S_a + (1 - β2)/n (G P_b)(G P_b)ᵀ + ε I                                       (KL rule: previous roots)
S_b <- β2 S_b + (1 - β2)/m (P_a G)ᵀ(P_a G) + ε I
P_a, P_b <- S_a^-1/2, S_b^-1/2        (10-step scaled CANS coupled Newton-Schulz, fp16 GEMMs, fp32 accumulate)
D = P_a N P_b
```

There is one deliberate change from the release. The release warm-starts every matrix at step 0. A matrix whose
first gradient is exactly zero (an expert that received no tokens) would then start from S = εI and produce
non-finite roots. Here each matrix warm-starts on its first nonzero gradient and returns D = 0 until then.

## What makes it fast

- **Shape buckets.** Every matrix of the same shape, across all leaves, goes into one `(rows, m, n)` batch. Tall
  matrices are transposed to wide first, which is exact: OKLS is symmetric under G → Gᵀ with S_a and S_b swapped.
  Each bucket then needs one set of batched GEMMs, not one per leaf. DASH (arXiv:2602.02016, MIT) batches
  Shampoo's blocks the same way.
- **Work spread over the devices.**
  - Replicated buckets are padded to the device count and split over the mesh. Each device updates only its rows,
    and the directions are all-gathered back. The compact release computes every root on every device.
  - Expert banks stay in their expert sharding. Each device updates its own experts, all same-shape banks in one
    `shard_map`.
- **State in the bucket layout.** Momentum, factors and roots are stored sharded the same way the work is, so no
  state moves between steps.
- **Speed knobs.** Both are off by default.
  - `mm="bf16x3"`: the fp32 GEMMs of the factor update run as three bf16 tensor-core passes, at about fp32 accuracy.
  - `refresh_every=k`: the roots are recomputed on every k-th update only. This changes the algorithm.

## API

```python
from okls_kernel import okls_directions
tx = okls_directions(beta1=0.9684, beta2=0.9482, eps=1e-9, norm="sphere",   # or "matrix": |D|_F = sqrt(n)
                     root="cans", mm="highest", refresh_every=1,
                     expert_axis="expert", exclude_axes=("replica_dcn",))
directions, state = tx.update(grads, tx.init(params))   # inside jax.set_mesh(mesh), or with no mesh
```

`expert_axis` names the mesh axis that shards dim 1 of 4D expert banks `(L, E, m, n)`. Mesh axes listed in
`exclude_axes`, such as a slow cross-node axis, are not used to spread replicated buckets.

## Tests

`test_okls_kernel.py` runs on CPU and covers:
- the bucket plan;
- parity with a float64 transcription of the release over a trajectory: 1e-4 with exact roots, and the fp16
  CANS accuracy with CANS;
- 4-device sharded parity against unsharded;
- a zero first gradient;
- the refresh schedule;
- bf16x3;
- agreement between the benchmark's two modes.

The fp16 CANS root has 1–2% relative error at 6–10 dimensions and 0.15–0.3% at 256–512. With exact GEMMs the
polynomial converges to 2e-5.

## Benchmark

`python -m okls_kernel.bench --shapes d512` times `per_leaf` (the release's structure) against `bucketed` (this
package) on the MuonH matrices of the Belay d512 ladder rung.

| hardware | per_leaf (release structure) | bucketed | + bf16x3 | Muon update (whole optimizer, reference) |
|---|---|---|---|---|
| 8×H100 | pending | pending | pending | 30.0 ms (r14010) |
| 4×GB200 | pending | pending | pending | pending |

The target is OKLS's training step within 5% of the Muon default's.
