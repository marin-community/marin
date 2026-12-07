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
- **Two conds per update, whatever the bucket count.** The warm start (some matrix's first nonzero gradient) and
  the `refresh_every` roots are data-dependent branches. On GPU each `lax.cond` makes the host read its predicate,
  which stalls the launch pipeline, so the transform puts one cond around all buckets rather than one per bucket.
- **No masking passes.** A matrix still waiting for its first gradient (or a padding row) stays exactly zero through
  the update: its ε term is dropped and the CANS scale is floored, so its roots are finite and its direction is 0.
- **Speed knobs.** Both are off by default.
  - `mm="bf16x3"`: the fp32 GEMMs of the factor update run as three bf16 tensor-core passes, at about fp32 accuracy.
  - `refresh_every=k`: the roots are recomputed on every k-th update only. This changes the algorithm.
  - `mm="tf32"`: the factor-update and direction GEMMs in TF32 (fp16's mantissa).
  - `cans_delta=δ`: a CANS schedule for eigenvalue ratios down to δ (`CANS_SCHEDULES`; 5 to 10 steps for δ = 1e-2
    to 1e-6; the release's 10 steps cover 1e-6). Eigenvalues below δ get a floored root. `cans_gemm="tf32"` runs it
    with TF32 GEMMs instead of scaled fp16 copies.
- **Variant.** `post="ns"` applies Muon's Newton–Schulz to each OKLS direction (coefficients passed in).

`balance=True` (off by default) is a stability option, not a speed one. D and the factor updates are exactly
invariant under S_a → S_a / c, S_b → c S_b, and nothing pins that ratio, so one side can drift onto the absolute ε
floor. `balance` rescales each pair to equal mean eigenvalues after every update. At ε = 0 it changes no direction.

## API

```python
from okls_kernel import okls_directions
tx = okls_directions(beta1=0.9684, beta2=0.9482, eps=1e-9, norm="sphere",   # or "matrix": |D|_F = sqrt(n)
                     root="cans", mm="highest", refresh_every=1, balance=False,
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

Two benchmarks:
- `python -m okls_kernel.bench --shapes d512` times `per_leaf` (the release's structure) against `bucketed` (this
  package), on the MuonH matrices of the Belay d512 ladder rung alone.
- The numbers below come from the training harness's `okls_bench`. It times the whole optimizer update (MuonH
  sphere step, Adam side, radial pins), on the real d512 parameter tree with random gradients, after warm-up.
  Medians of 20 calls; the "min" of a refresh cell is a step without roots.

| optimizer update, d512 tree | 8×H100 | 4×GB200 |
|---|---|---|
| Muon (default v1; reference) | 30.9 ms | 30.9 ms |
| OKLS, release port (per leaf, roots on every device) | 107.2 ms | 105.1 ms |
| OKLS kernel (this package) | 63.9 ms | 60.5 ms |
| + bf16x3 | 61.0 ms | 58.8 ms |
| + bf16x3, roots every 4th update | 41.0 ms | 41.9 ms* |
| + bf16x3, one cond per update | pending | 57.3 ms |
| + bf16x3, CANS δ = 1e-4 (7 steps) | pending | 50.4 ms (49.8 in r14224) |
| + TF32 factor/direction GEMMs, CANS δ = 1e-4 | pending | 45.9 ms |

\* measured before the masking passes were removed. H100: r14053; GB200: r14100, r14054, r14141, r14190, r14224.
Each CANS step removed saves about 1.9 ms on GB200. TF32 CANS (no fp16 copies) was slower than fp16 CANS (48.3 vs
45.9 ms).

Where the bf16x3 kernel's time goes on GB200, from timing it with each part skipped (r14100):

| part | ms |
|---|---|
| roots (10 fp16 CANS steps per factor) | 21.6 |
| factor update | 6.7 |
| warm-start conds, one per bucket (now one in total) | 3.7 |
| direction | 1.6 |

About 9.5k of the update's 10.5k kernels belong to the shared optimizer (the Muon cell has 9.7k).

The target is OKLS's training step within 5% of the Muon default's: the update at most about 40 ms.
