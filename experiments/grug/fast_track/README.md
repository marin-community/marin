# fast_track — dense vs MoE scaling ladder (H100, 16k BPE)

Self-contained grug variant with 16k vocab size for fast iteration. Dense and MoE baselines shown
below from 9.4e16 to 4.3e19 FLOPs.

## Belay Ckpt 1

[`belay_ckpt1.py`](belay_ckpt1.py) runs the Marin Belay checkpoint-1 H100 ladder (marin#9451,
d512–d1280 at 171 tokens per active parameter). The one-rack GB200 throughput run
(`gb200-d6144`: 14.59 s/step, 28.9% MFU) and the GB200 performance code it needs (scanned layers with offloaded
partials, MXFP8, the shared-expert overlap, XLA autotune caches, shared executables, pinned-host master weights,
PGLE) live on the `marin_belay_v1_ckpt1` and `marin_belay_v1_mfuladder_*` branches. Launch a rung with

```bash
uv run python -m experiments.grug.fast_track.belay_ckpt1 --size d1024 --submit --run-id belay-ckpt1-d1024 \
    --target-cluster cw-us-east-02a --priority production
```

Extra launcher arguments go after the recipe's and override it.

## BF16 expert communication

[Ckpt 1](belay_ckpt1.py) uses top-10 routing. The [S7 ladders](belay_s7.py)
(`s7l`, `s7n`, `s7n-muonc`) use top-8. S7 spans d512 through d1536. The d1536
recipe uses 20 layers and four 8-GPU H100 nodes, with eight-way expert parallelism
and four microbatches per update.

For these recipes the launcher resolves `moe_implementation=auto_ragged` once,
before it records the run configuration. The default H100 plans use native
`ragged_all_to_all` with the one-shot kernel. One JAX process owns all eight
GPUs in each expert group. A group that spans processes uses `compact_all_to_all`.
Selecting `--ragged-transport nccl` also selects compact under the automatic policy.

Print both d1536 plans locally by changing only the process layout.

```sh
uv run python -m experiments.grug.fast_track.belay_s7 --ladder s7n-muonc --size d1536 --run-id inspect-local
uv run python -m experiments.grug.fast_track.belay_s7 --ladder s7n-muonc --size d1536 --run-id inspect-split --process-per-gpu
```

The compact path keeps the ragged planner's accepted assignments, per-chunk capacity and
gate order. It usually sends one copy of each token to every rank in its expert group.
When a peer packet has fewer rows than the local token count, sending only the accepted
assignments is cheaper. Tiny transfers use a gather.

If any link exceeds its packet budget, all ranks switch paths together so the exchange
doesn't drop extra assignments. The fallback normally gathers the rows. For groups of
eight or more ranks or tables with more than 2³¹ − 1 elements, it prefers a two-stage
all-to-all. See [the exchange planner](../../../lib/levanter/src/levanter/grug/_moe/ep_compact.py)
for the packet and index bounds.

Both exchanges can run without Sonic. Non-BF16 inputs or weights and MXFP8 use
native ragged exchange. The separate dropless evaluator keeps its local backend.

To pin the exchange, append `--model-set moe_implementation=compact_all_to_all`
or `--model-set moe_implementation=ragged_all_to_all` after the recipe arguments.
For native ragged across processes, also pass `--ragged-transport nccl`.
If the launcher changes the device layout after building the plan, pin the exchange
for the final layout. To roll back, resume a complete checkpoint with the previous
setting and recompile the step. The model and optimizer state layouts are unchanged.

The dense baseline has no experts. Basic MoE keeps its pooled-wave exchange, routing and capacity rules.

## Belay baseline tracks

[`belay_tracks.py`](belay_tracks.py) defines the two minimal-confounder baselines of the Belay page: **Vanilla**
(barebones Qwen3-style dense transformer, AdamW, 20 tokens per active parameter) and **Basic MoE** (128 experts
top-4, two shared experts, MuonH, 60 tokens per active parameter). Runs of 2026-10-14 on 8×H100 (cw-us-east-02a);
wall clock is the whole run including compile and the final eval, s/step is the median step after warmup, and
active params exclude embeddings and the LM head.

| track | size | active | total | steps | tokens | FLOPs | s/step | wall clock | MFU | Paloma macro bpb | W&B |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Vanilla | d512 | 18.9M | 36M | 720 | 0.38B | 9.03e+16 | 0.071 | 2.0 min | 22.2% | 1.6205 | [belay-vanilla-d512](https://wandb.ai/marin-community/marin_moe/runs/belay-vanilla-d512) |
| Vanilla | d768 | 56.6M | 82M | 2,161 | 1.13B | 6.42e+17 | 0.139 | 6.5 min | 26.9% | 1.4146 | [belay-vanilla-d768](https://wandb.ai/marin-community/marin_moe/runs/belay-vanilla-d768) |
| Vanilla | d1024 | 151.0M | 185M | 2,881 | 3.02B | 3.95e+18 | 0.547 | 28.3 min | 31.5% | 1.3016 | [belay-vanilla-d1024](https://wandb.ai/marin-community/marin_moe/runs/belay-vanilla-d1024) |
| Vanilla | d1280 | 275.3M | 317M | 5,251 | 5.51B | 1.22e+19 | 0.875 | 80.4 min | 33.9% | 1.2326 | [belay-vanilla-d1280](https://wandb.ai/marin-community/marin_moe/runs/belay-vanilla-d1280) |
| Basic MoE | d512 | 17.2M | 180M | 1,971 | 1.03B | 2.24e+17 | 0.131 | 6.9 min | 10.9% | 1.3514 | [belay-moe-d512](https://wandb.ai/marin-community/marin_moe/runs/belay-moe-d512) |
| Basic MoE | d768 | 48.5M | 512M | 5,547 | 2.91B | 1.42e+18 | 0.233 | 26.1 min | 14.0% | 1.2323 | [belay-moe-d768](https://wandb.ai/marin-community/marin_moe/runs/belay-moe-d768) |
| Basic MoE | d1024 | 128.2M | 1332M | 7,334 | 7.69B | 8.57e+18 | 0.852 | 1.88 h | 17.5% | 1.1336 | [belay-moe-d1024](https://wandb.ai/marin-community/marin_moe/runs/belay-moe-d1024) |
| Basic MoE | d1280 | 228.1M | 2403M | 13,053 | 13.69B | 2.54e+19 | 1.293 | 4.91 h | 19.0% | 1.0772 | [belay-moe-d1280](https://wandb.ai/marin-community/marin_moe/runs/belay-moe-d1280) |

## Files

| file | contents |
|------|----------|
| [`launch.py`](launch.py) | ladder rungs, budget resolution (`--match`), Iris/W&B wiring |
| [`model.py`](model.py) | the transformer: attention, GatedNorm, SConv, QB-routed MoE; KMA variant (KDA, MLA + Inkling, Block AttnRes) |
| [`train.py`](train.py) | trainer/eval/loss wiring and runtime (XLA) defaults |
| [`optimizer.py`](optimizer.py) | MuonH optimizer config: LR groups + hyperball step |
| [`grugmuon_stacked.py`](grugmuon_stacked.py) | Newton-Schulz orthogonalization (Muon direction) |
| [`adamh.py`](adamh.py) | AdamH scale transform (the `adamh` LR group) |
| [`heuristic.py`](heuristic.py) | compute-scaling LR / beta2 / epsilon fit |
| [`router_metrics.py`](router_metrics.py) | routing-stats telemetry (logging-only) |
| [`../moe/kda.py`](../moe/kda.py) | chunked Kimi Delta Attention kernels (XLA + fused Pallas) used by the KMA local layers |

## Results

| size | variant | TPP | batch | active | total | steps | tokens | FLOPs | MFU | Paloma loss | Paloma bpb | uncheat bpb | runtime |
|------|---------|----:|------:|-------:|------:|------:|-------:|------:|----:|------------:|-----------:|------------:|--------:|
| d512  | dense | 20 | 128 |  18.1M |  36.8M |    690 | 0.36B | 9.4e16 | 16.6% | 3.676 | 1.520 | 1.243 | 3.7m |
| d768  | dense | 20 | 128 |  53.5M |  82.3M |  2,040 | 1.07B | 6.3e17 | 20.2% | 3.283 | 1.361 | 1.063 | 9.2m |
| d1024 | dense | 20 | 256 | 144.7M | 185.3M |  2,760 | 2.89B | 3.9e18 | 26.7% | 3.006 | 1.248 | 0.945 | 34.8m |
| d1280 | dense | 20 | 256 | 261.5M | 313.6M |  4,988 | 5.23B | 1.2e19 | 28.8% | 2.847 | 1.183 | 0.881 | 1.5 hr |
| d512  | moe   | 60 | 128 |  20.8M |   483M |  2,385 | 1.25B | 3.5e17 |  8.2% | 3.156 | 1.308 | 1.008 | 14.0m |
| d768  | moe   | 60 | 128 |  60.6M |  1.42B |  6,930 | 3.63B | 2.3e18 | 10.3% | 2.872 | 1.193 | 0.888 | 54.4m |
| d1024 | moe   | 60 | 256 | 162.0M |  3.75B |  9,270 | 9.72B | 1.4e19 | 13.9% | 2.633 | 1.096 | 0.793 | 3.8 hr |
| d1280 | moe   | 60 | 256 | 291.3M |  6.81B | 16,669 | 17.5B | 4.3e19 | 15.6% | 2.504 | 1.044 | 0.741 | 10.0 hr |

W&B runs (project `marin-community/marin_moe`) —
dense: [d512](https://wandb.ai/marin-community/marin_moe/runs/fasttrack-dense-d512) ·
[d768](https://wandb.ai/marin-community/marin_moe/runs/fasttrack-dense-d768) ·
[d1024](https://wandb.ai/marin-community/marin_moe/runs/fasttrack-dense-d1024) ·
[d1280](https://wandb.ai/marin-community/marin_moe/runs/fasttrack-dense-d1280) —
moe: [d512](https://wandb.ai/marin-community/marin_moe/runs/fasttrack-moe-d512) ·
[d768](https://wandb.ai/marin-community/marin_moe/runs/fasttrack-moe-d768) ·
[d1024](https://wandb.ai/marin-community/marin_moe/runs/fasttrack-moe-d1024) ·
[d1280](https://wandb.ai/marin-community/marin_moe/runs/fasttrack-moe-d1280)

## Tokenizer impact (16k vs 128k)

Same MoE geometry and token budget, swapping the 16k BPE tokenizer for the 128k Marin (llama3-family)
tokenizer. bpb is byte-normalized so it compares fairly across tokenizers; per-token loss does not
(the 128k tokenizer packs more bytes per token, so higher loss at similar bpb).

| size | tokenizer | Paloma loss | Paloma bpb | uncheat bpb |
|------|-----------|------------:|-----------:|------------:|
| d512 | 16k  | 3.156 | 1.308 | 1.008 |
| d512 | 128k | 3.656 | 1.309 | 0.996 |
| d768 | 16k  | 2.872 | 1.193 | 0.888 |
| d768 | 128k | 3.306 | 1.187 | 0.870 |

Both runs train on the same number of tokens, but the 16k tokenizer compresses ~12% worse than the
128k, so at equal token budget the 16k run covers ~12% fewer bytes of text. Even with that data
disadvantage it lands ~neutral on Paloma bpb (+0.001 at d512, −0.006 at d768) and only slightly behind
on uncheatable bpb (−0.012 / −0.018).

## Scaling law

Fitting `L(C) = L∞ + A·C^(−α)` to Paloma macro loss over the four rungs (C = total training FLOPs), with
the irreducible floor pinned at **L∞ = 1.2**:

| variant | fit | R² | α |
|---------|-----|---:|--:|
| MoE   | `L = 1.2 + 58.67·C^(−0.0842)` | 0.99995 | 0.0842 |
| dense | `L = 1.2 + 66.70·C^(−0.0844)` | 0.99870 | 0.0844 |

![Paloma scaling law](scaling_law.png)

**Compute efficiency:** the MoE recipe (60 TPP) reaches the same Paloma loss as the compute-optimal
dense recipe (20 TPP) with **~4.2× less compute**.

## Launch commands

Set `$WANDB_API_KEY` in your shell.

`fast-track` is the single entry point. Run it locally to print the lowered plan for inspection; add
`--submit` to launch it as an 8×H100 Iris job:

```bash
# inspect the plan locally — nothing is submitted
uv run fast-track --run-id dense-d768 --size d768 --dense --version 2026.09.17

# submit it as an Iris H100 job
uv run fast-track --submit --run-id dense-d768 --size d768 --dense --version 2026.09.17
```

`--submit` wraps the launcher in `iris job run … -- python -m …launch … --run` and forwards
`$WANDB_API_KEY` to the job. Iris selects an H100 cluster by default.
Add `--target-cluster cw-us-east-02a` or `--target-cluster cw-rno2a` to select a specific cluster.

Pick a size and variant; the budget defaults to **data-matching** that variant's baseline (dense at
20 TPP, MoE at 60 TPP) at the rung's baseline batch (128 for d512/d768, 256 for d1024/d1280). Steps
are derived automatically. Use `--match compute` to FLOP-match instead, `--batch-size` to change the
batch (steps rescale to hold the match), or `--num-steps` to set the count explicitly.

Dense (data-match baseline):

```bash
uv run fast-track --submit --run-id dense-d768 --size d768 --dense --version 2026.09.17
```

MoE (data-match baseline; bump the batch — steps halve to hold tokens):

```bash
uv run fast-track --submit --run-id moe-d768 --size d768 --batch-size 256 --version 2026.09.17
```

MoE with the KMA recipe (`--recipe kma`):

```bash
uv run fast-track --submit --run-id kma-d768 --size d768 --recipe kma --version 2026.09.25
```

KMA swaps the architecture on the same ladder rung:

- local layers: Kimi Delta Attention (Kimi K3's layer: L2-normed q/k, q/k/v ShortConv + SiLU,
  low-rank forget gate `g = -5 sigmoid(exp(A_log) (x W_a_down W_a_up + dt_bias))` with `dt_bias`
  initialized over `|g|` in 0.02-0.5, sigmoid write strength `beta`, per-channel output gate, output
  RMSNorm, hard state resets at document boundaries, no window, no branch-output SConv);
- global layers: MLA with a 512-dim normed KV latent and full-rank Q, 128-dim heads, no QK-norm
  (`qk_mult` 1), no K SConv, and the Inkling relative-position bias (extent 1024) in place of RoPE;
- residual stream: Block Attention Residuals with 8 blocks, a parameter-free RMS key norm and a
  static final gate.

Its optimizer groups: the AttnRes pseudo-queries take Adam at 0.1x the Adam LR; the Inkling weights
and the KDA gate / `A_log` / `dt_bias` take Adam; the KDA `beta` projection takes MuonH at 2x the MuonH
LR; every other KDA matrix follows the MuonH catch-all. Memory trade-offs are set per rung (all same
math): d512 keeps the AttnRes layer residuals and the KDA chunk states for backward, d1280
rematerializes each layer's attention branch in backward (`--attn-res-remat-attention` forces it on
other rungs).

MFU probe (any size, quick — explicit short budget):

```bash
uv run fast-track --submit --run-id probe-d1280 --size d1280 --num-steps 20 --no-eval --version 2026.09.17
```

### Useful flags (all on `launch.py`)

| flag | effect |
|------|--------|
| `--run-id` | **required** run identifier for artifact + W&B names |
| `--size` | **required** `d512` / `d768` / `d1024` / `d1280` / `d1536` |
| `--dense` | dense 3×hidden SwiGLU, no MoE (expert=1, normal eval) |
| `--recipe` | `baseline` (default) or `kma` (KDA local + MLA/Inkling global layers + Block AttnRes) |
| `--attn-res-remat-attention` | KMA: recompute the attention branch in backward (always on at d1280) |
| `--match` | `data` (default) tokens-match or `compute` FLOP-match the variant baseline |
| `--batch-size` | override the rung's baseline batch (steps rescale to hold the match) |
| `--num-steps N` | set the step budget explicitly (ignores `--match`) |
| `--no-eval` | skip eval (clean MFU probes) |
| `--save-checkpoints` | save a permanent final checkpoint to S3 (off by default) |
| `--seed` | trainer seed (model init and data key) for run-to-run noise estimates |
| `--profile-start-step N` | capture a JAX profile of steps N to N+4 (uploaded to the run's xprof directory) |
| `--max-retries` | training-job retries after a failure (default 3; 0 for debugging) |
| `--priority` | Iris priority for `--submit` (`interactive` default, `production`, `batch`) |
| `--submit` | Submit as an Iris H100 job. Omit to print the plan locally. |
| `--target-cluster` | Select a specific Iris cluster for submission. Omit to let Iris select an H100 cluster. |

Results land in W&B `marin-community/marin_moe`; eval bpb keys are `eval/paloma/macro_bpb`,
`eval/uncheatable_eval/macro_bpb` (MoE dropless eval logs under the normal `eval/` prefix).
