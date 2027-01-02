# Routed neuron shrinkage in Belay

At D512, 62,268 of 884,736 routed hidden units in M had almost no outgoing weight.
With Sparrow and fixed expert column norms (Pinned M), the count fell to 3.
Across four widths, Pinned M had lower final Paloma and Uncheatable macro losses.
Each comparison uses one seed and changes both optimizer settings together.

Xiaoyuan Wang pointed out two ways routed capacity could shrink. A matrix can retain
its norm while individual neurons shrink, and a small latent RMSNorm gain can attenuate
the input to the whole routed branch. We tested a per-neuron optimizer and measured
both diagnostics in final checkpoints.

## Matched training runs

The baseline (M) uses Balanced AttnRes, X0281 MuonC
with AIR and five quintic Newton–Schulz steps. Within each width we fixed the architecture,
data order, schedule, global batch and seed (0). Pinned M changes two things.

1. At initialization and after every update, rescale each column of both `w_up` and
   `w_down` to M's predicted final column radius for that width. This applies to all
   384 routed experts and both shared experts. With input-by-output matrices the
   reduction axis is −2. Each hidden unit has a fixed incoming column norm in `w_up`.
   Its outgoing **row** in `w_down` can still shrink.
2. Apply Sparrow `up_g` to the update direction. On expanding routed `w_up`, normalize
   each momentum column, apply the quintic transform with Muon's shape scaling, then
   clip each resulting column to norm 1. The KDA output gate `w_g` uses normalized
   momentum columns directly. Down matrices, shared experts and latent projections
   keep their M update directions.

We predicted the target radius from the initial column scale, matrix dimensions
and M's learning rate and decay schedules. The estimate propagates the expected
squared norm over the schedule using an approximation to the covariance of the
quintic updates under Gaussian gradients. It requires no trained baseline weights.
The losses below run from M to Pinned M.

| Width | Steps | Batch | Radius | Paloma | Estimated compute gain | Uncheatable |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| D512 | 10,767 | 128 | 0.90540616 | 2.847262 → 2.842468 | +3.5635% | 2.306030 → 2.305166 |
| D768 | 30,389 | 128 | 0.92309280 | 2.592575 → 2.585874 | +5.7972% | 2.045334 → 2.042213 |
| D1024 | 39,210 | 256 | 0.96697057 | 2.387584 → 2.383805 | +3.6793% | 1.844285 → 1.843233 |
| D1280 | 20,023 | 1,024 | 1.00032234 | 2.257561 → 2.252945 | +4.9568% | 1.717662 → 1.715041 |
| D1536 | 35,568 | 1,024 | 1.02578058 | Pending | Pending | Pending |

For equal training FLOPs, the Belay scaling law estimates the extra compute M would
need to match Pinned M's Paloma loss. Using unrounded final Paloma macro losses,
the percentage is `100 * (((L_M - 0.9) / (L_pinned - 0.9)) ** (1 / 0.0704) - 1)`.
This estimate says nothing about elapsed training time.

## Final routed weights

Following [Larry's analysis in #8435](https://github.com/marin-community/marin/issues/8435#issuecomment-7047630656),
count a neuron when its outgoing row has L2 norm strictly below 0.01. The denominator
is depth × 384 experts × (3 × width / 4) hidden units. For each layer, take the RMS
of the learned latent RMSNorm gain vector and divide by the median layer RMS in
that model. All pairs below run from M to Pinned M.

| Width | Neurons per model | Near-zero rows | Fraction | Layer 0 relative gain |
| --- | ---: | --- | --- | --- |
| D512 | 884,736 | 62,268 → 3 | 7.038% → 0.00034% | 1.365 → 1.408 |
| D768 | 1,769,472 | 117,496 → 633 | 6.640% → 0.0358% | 1.039 → 1.198 |
| D1024 | 3,538,944 | 134,175 → 2,747 | 3.791% → 0.0776% | 1.233 → 1.240 |
| D1280 | 5,898,240 | 109,478 → 2,348 | 1.856% → 0.0398% | 0.708 → 0.758 |

Pinned M had fewer near-zero outgoing rows in all 42 layer pairs. At D1280, the
number of layer–expert pairs with at least one such row fell from 5,435 to 980
out of 6,144. Of the remaining 2,348 near-zero rows, 2,210 were in layers 0–5.

In M, 97.3% to 98.0% of near-zero outgoing rows also had an incoming column
below the same threshold. Pinning excludes such incoming columns by construction.
The latent gain remained trainable. Layer 0's relative gain increased at all four
widths, though only slightly at D1024. Every layer in both arms retained at least
0.60 times its model's median gain RMS.

Near-zero weights are a proxy for dead neurons. They do not measure routing frequency,
activations or functional recovery. This experiment cannot separate the effect of Sparrow
from that of pinning or attribute the loss differences to either diagnostic.

## Training source and checkpoint identity

The [eight run records](checkpoints.json) pair each original OCDBT manifest with
its final Paloma and Uncheatable macro losses. Each width shares one training
budget, layer layout and pair of learning rates. D1024 finished on 32 GB200s
for M and 16 for Pinned M, with 8 and 16 examples per GPU respectively.
Both used a global batch of 256.

The records include the trainer and X0281 source revisions, the resolved optimizer
settings and SHA-256 hashes of the Pinned M changes. The public
[base Muon implementation](https://github.com/marin-community/marin/blob/d4fe68d15e15fd87c5f6aaf52a36e035fcb1435f/experiments/grug/fast_track/grugmuon_stacked.py#L64-L139)
matches the file before the Sparrow patch byte for byte. The full training
checkout, original W&B runs and weights are private. To match a W&B run to
a record, compare the SHA-256 of its final attempt's run ID (UTF-8, no newline)
with `wandb_id_sha256`.

In the training checkout, we used the following command with each numeric
width and step count in the records. Both arms set `ATTN_X0281_DECAY=0.2`. Pinned M also set
`M_FINAL_NORM=1 M_SPARROW_UP_G=1 M_QUINTIC5=1`.
M already used the X0281 defaults of `coefficient_type="quintic"` and
`backend_steps=5`. Pinned M checked those same settings at runtime.

```sh
bash experiments/belay_loop/arm.sh gpu ladder --rung "d${width}" --num-steps "${steps}" \
    --variant x0281-air --seed 0 --grad-accum 1
```

For the Pinned M changes, let `col(x)` be the float32 L2 norm over axis −2 with
dimensions retained. For Nesterov momentum `g`, the gate direction is
`u = g / (col(g) + 1e-8)`. Routed `w_up` uses the same normalization followed by
the shape-scaled quintic transform `v = Muon(u)` and clipping `v / max(1, col(v))`.
The separate weight projection applies `w * (pinned_radius / col(w))` before
optimizer initialization and after applying updates. It leaves optimizer state
unchanged.

## Reproduce the checkpoint diagnostics

The [reader](analyze.py) recomputes weight and gain statistics. The evaluation
losses in the [run records](checkpoints.json) come from the original evaluations.

If you have the original checkpoints, create `pairs.json` mapping each width you
want to analyze to two TensorStore base specifications. The example paths
below stand for byte-preserving local copies of the D512 pair. A re-export can
change the OCDBT manifest even when the tensors are identical.

```json
{
  "512": {
    "M": {"driver": "file", "path": "/checkpoints/m/step-10767/"},
    "Pinned M": {"driver": "file", "path": "/checkpoints/pinned/step-10767/"}
  }
}
```

Run `uv run --no-project --with numpy --with tensorstore python experiments/pinned_m/analyze.py pairs.json output`.
The reader checks the SHA-256 of each `manifest.ocdbt` against the
record for that width and arm, then opens the arrays read-only and checks the
saved step and shapes. The digest identifies the manifest alone.
These layouts use MLA every fourth layer and at the last layer, with KDA elsewhere.
The reader restores this order before pairing incoming columns with outgoing rows.

The three CSV files report counts, fractions and norm percentiles by expert, by
layer and across all neurons. Layer indices start at zero. The layer table also
reports gain RMS and the median, 90th percentile and maximum near-zero fraction
across experts. Expert indices are local to each checkpoint. No cross-run neuron
matching is assumed.
