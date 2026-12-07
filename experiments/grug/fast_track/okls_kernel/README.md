# okls_kernel: fast Online KL-Shampoo directions in JAX

Status: stage-1 target met on 8×H100 (2026-12-07; see "Recommended settings"). Not released. License: TBD (placeholder;
the authors will choose).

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

## Stability options (all off by default: the release)

These options exist because of a failure mode found in the speedrun (d512, 800-step diagnostics on GB200).

**The failure.** Under the KL rule the factors scale like |G| (S_a ~ G S_b⁻¹ Gᵀ / n). The gradient shrinks 20–100× in
the first few hundred steps. So any isotropic term fixed in absolute units ends up as most of each factor: the absolute
ε (which accumulates to ε/(1−β2)), or the warm start's ridge at a slow β2. The preconditioner then goes to a multiple of
I, and OKLS becomes normalized momentum.

| setting | ε/(1−β2) share of the mean eigenvalue | median condition number | train loss, mean over steps 600–799 |
|---|---|---|---|
| release defaults (ε 1e-9) | 0.025 | 10^3.3 | 2.547 |
| ε 1e-7 | 0.97 | ~1 | 2.722 |
| ε 1e-5 | 1.00 | ~1 | 3.638 |
| β2 .98 | 0.71 | 10^0.6 | 2.868 |
| `eps=0, eps_rel=0.03` | — | 10^2.6 | 2.544 |
| `eps=0, eps_rel=0.03`, β2 .98 | — | 10^2.3 | 2.762 |
| `eps=0, eps_rel=0.03, warm_ridge=0` | — | 10^2.6 | **2.509** |
| `eps=0, eps_rel=0.03, warm_ridge=0`, β2 .98 | — | 10^2.5 | **2.514** |

Both slow modes are gone with `eps=0, eps_rel=0.03, warm_ridge=0`. It also preconditions from the first step (median
condition number 10^3 at step 50 instead of 10^1.2), which helps early training. At full length (speedrun, 3030
steps, H100), the stable settings on the bf16x3 kernel reach Paloma 3.0027, against 3.0193 for the same kernel with
the release's ε and warm ridge: −0.0167 Paloma, and a −0.0079 paired train-loss gap over the last 20% (sd .0012).

The options:
- `eps_rel` takes every inverse root of S + eps_rel·(tr S / d)·I, a ridge relative to the factor's own mean eigenvalue.
  - With `eps=0` the directions are invariant to the gradient scale, and every damped factor's condition number is at most 1 + (λmax/mean)/eps_rel.
  - It turns `balance` on: without an absolute ε nothing pins the S_a/S_b gauge. At β2 .98 the pair drifted 1.5 decades apart per 200 steps.
- `balance=True` rescales each pair to equal mean eigenvalues after every update. D and the factor updates are exactly invariant under S_a → S_a/c, S_b → c·S_b, so at ε = 0 (or with `eps_rel`) it changes no direction.
- `warm_ridge` scales the warm start's isotropic term warm_ridge·|S_0|_F/√d·I. It defaults to 1 (the release); 0 requires `eps_rel`.

## API

```python
from okls_kernel import okls_directions
tx = okls_directions(beta1=0.9684, beta2=0.9482, eps=1e-9, norm="sphere",   # or "matrix": |D|_F = sqrt(n)
                     root="cans", mm="highest", refresh_every=1, balance=False,
                     cans_delta=None, cans_gemm="fp16", post="none",       # speed knobs and the post="ns" variant
                     eps_rel=0.0, warm_ridge=1.0,                          # stability options (above)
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
| + TF32 factor/direction GEMMs, CANS δ = 1e-4 | 47.5 ms (r14238) | 45.9 ms (47.65 in r14233) |
| + TF32, CANS δ = 1e-4, roots every 2nd update (mean) | ≈41 ms (34.1 / 48.1) | ≈40.8 ms (34.5 / ~47) |
| stable + TF32, CANS δ = 1e-4, roots every 3rd update (recommended; cycle median) | ×1.037 full step (r14358) | 38.9 ms (Muon 31.2; r14382) |
| stable + TF32, CANS δ = 1e-4, roots every 2nd update (cycle median) | ×1.058 full step (r14339) | 41.4 ms (r14382) |

\* measured before the masking passes were removed. H100: r14053; GB200: r14100, r14054, r14141, r14190, r14224.
"Cycle median": the median, over every window of k consecutive calls, of their mean (one root refresh per window); it ignores stray slow calls. Each CANS step removed saves about 1.9 ms on GB200. TF32 CANS (no fp16 copies) was slower than fp16 CANS (48.3 vs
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

## Recommended settings

```python
okls_directions(..., eps=0.0, eps_rel=0.03, warm_ridge=0.0,   # stability (see above)
                mm="tf32", cans_delta=1e-4, refresh_every=3)  # speed
```

Full training runs (Belay speedrun: d512, 3030 steps, seed 408, 8×H100). Step time is the whole training step, against
the Muon default's 0.1928 s. The same-recipe check is the difference from the bf16x3 kernel with the stable settings
(every update's roots, 10-step CANS); a speed setting counts as exact enough if it is within 0.002 Paloma.

| kernel settings (all with the stable options) | Paloma | vs bf16x3 stable | step time vs Muon default |
|---|---|---|---|
| bf16x3 | 3.0027 | — | ×1.131 |
| TF32, CANS δ 1e-4 | 3.0058 | +0.0031 | ×1.097 |
| TF32, CANS δ 1e-4, roots every 2nd update | 3.0035 | +0.0008 | ×1.058 |
| TF32, CANS δ 1e-3, roots every 2nd update | 3.0035 | +0.0008 | ×1.050 |
| **TF32, CANS δ 1e-4, roots every 3rd update** | **3.0034** | +0.0007 | **×1.037** |
| Muon default (reference) | 3.0227 | | ×1 |

At equal wall-clock time (2864 steps, roots every 2nd update), OKLS reaches Paloma 3.0120 against the Muon default's
3.0227 (−0.0107). The single-seed run-to-run noise of these Paloma numbers is about ±0.003.
