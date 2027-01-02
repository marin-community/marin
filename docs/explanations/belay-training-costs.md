# Comparing Belay recipes through post-training

**Proposed workflow.** How much pre-training can each recipe afford if the
final post-trained checkpoint must fit within 300,000 GB200-hours?
[Belay](https://public.applets.marina.oa.dev/a/33801d46-e280-46f9-b994-2c78603cdf15/#gates)
currently spends the full budget on pre-training in its projection. Keep
that comparison and its promotion rules. Add a second, advisory projection
at the same budget, with a breakdown of where the hours go.

## Compare two projections at Gate 4

Use the [existing Paloma fit](https://github.com/marin-community/marin/blob/main/infra/marina/apps/belay/web/front.js#L92-L126)
for both views. Its input `C` is the model FLOPs spent on the base
pre-training run. Its output is the base checkpoint's bits per byte (BPB).

| View | Horizontal axis | Where to evaluate the fit |
| --- | --- | --- |
| Current | Hardware FLOPs for pre-training | All 300,000 GB200-hours go to the base run. |
| Proposed | Estimated cumulative GB200-hours through post-training | Find the largest base run whose full recipe fits in 300,000 GB200-hours. |

For each ladder rung, keep the measured BPB and compute its new horizontal
position by summing the stage costs below. For the projected curve, vary
`C` and recalculate **all** stages at each value. A smaller base run changes
both the number of tokens to train on and the cost of finding useful rollouts.
Show the stage hours and assumptions alongside each point. If a stage lacks
a cost estimate, mark the total incomplete and omit it from the ranking.

For example, suppose the full recipe fits with 180,000 hours of base
training and 120,000 hours for the remaining stages. Using the
[S7 projection](https://github.com/marin-community/marin/blob/main/infra/marina/apps/belay/web/scaling.json#L1-L17)
of 34.2% model FLOP utilization (MFU) at 2.5 PFLOP/s per GB200 gives
`180,000 × 3,600 × 2.5e15 × 0.342 ≈ 5.54e23` model FLOPs for the fit.
The current projection uses `9.23e23`. The split is illustrative. Both
scores predict **pre-training BPB**. Neither predicts how much reinforcement
learning (RL) improves reasoning.

## Hold the workload fixed

Record one workload version for the candidate and control. Let `D` be
the base run's token count, computed from `C` and the recipe's training
FLOPs per token. The proposed starting workload combines the
[Mochiko context schedule](https://github.com/marin-community/marin/blob/main/experiments/grug/moe_hero_ep/launch_h100_ladder_lce.py#L59-L82)
with the [Delphi Code+Math study](https://sadhikamalladi.github.io/blog/2026/12/16/end-to-end-scaling/).

| Stage | Work to charge |
| --- | --- |
| Base pre-training | The existing 4K run, once. |
| Context extension | Append 16K, 65K and 262K phases of approximately 29.3%, 4.7% and 0.83% of `D` respectively. Keep tokens per step fixed and recompute FLOPs per token at each length. |
| Supervised fine-tuning | Train on 0.5% of `D`. |
| RL learning | Train on 1% of `D`. Include additional log-probability passes on retained trajectories. |
| Rollout search | Count prefill and decode for all attempts, including rejected groups. Estimate volume as below when traces are unavailable. |
| Other inference | Charge any separate teacher, reference or reward model passes at that model's cost. |

Use Mochiko's schedule shares relative to the full 4K rung. For example,
the 16K phase adds `D × 114,447 / 390,251` tokens before step rounding.

Count each pass once. For example, a reference pass included in RL learning
cannot also count as other inference. Exclude held-out evaluation and serving
after training. Measure cost through the checkpoint being compared.

### Estimate how many rollouts to generate

Use `r(C) = search FLOPs / RL learning FLOPs`. The approximate medians below
come from the search share `s` in [Figure 3](https://sadhikamalladi.github.io/blog/2026/12/16/end-to-end-scaling/images/figure-3.png),
converted with `r = s / (1 − s)`.

| Base model FLOPs | 3e18 | 9e18 | 1.8e19 | 3e19 | 9e19 | 1.8e20 | 3e20 | 1e21 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Search / learning | 11.2 | 3.8 | 2.6 | 2.2 | 1.45 | 0.98 | 0.76 | 0.73 |

Interpolate linearly in log FLOPs and log ratio. Hold the nearest endpoint
outside the measured range and flag the extrapolation. In particular, the
0.73 hero-scale assumption comes from much smaller models. The study filtered
prompt groups by reward variance. This ratio captures wasted attempts as well
as response length. Use the same curve across architectures until matched
rollout traces support a separate estimate.

For a batch of representative prompts and completions, divide
`r(C) × RL learning FLOPs` by the forward FLOPs per batch to estimate
the number of batches. Multiply by the **inference** hours per batch from
Gate 3b. Applying the ratio directly to training hours would assume that
generation and training sustain the same FLOP rate.

## Estimate time at Gates 3 and 3b

**Gate 3.** For each training stage, divide model FLOPs by
`3,600 × 2.5e15 × stage MFU` to obtain GB200-hours. Preserve the existing
11-rack MFU estimate for the base run. Label any reuse of that MFU for
longer contexts or updates as an assumption.

**Gate 3b.** Fix the batch per replica, prompt and response lengths,
prefix reuse, precision and GPU layout across recipes. Report prefill and
decode throughput separately, plus peak cache and recurrent state memory.
Flag layouts that exceed device memory. Prefer measured throughput for the
same workload. Otherwise use a [roofline estimate](https://jax-ml.github.io/scaling-book/inference/)
for each operation on each GPU. The slower of compute and high-bandwidth
memory (HBM) transfers sets the minimum time.

```text
seconds = max(FLOPs / peak FLOPs per second, HBM bytes moved / peak HBM bytes per second)
```

Sum sequential operations and decode steps along the slowest path. Multiply
elapsed seconds by GPUs per replica and divide by 3,600. Peak rates and perfect
overlap give an optimistic estimate that omits communication and queueing.

Count dense and shared weights once per forward pass over a batch under
ideal reuse. With `E` experts and top-`k` routing, `B` independent, uniformly
routed tokens touch `E × (1 − (1 − k/E)^B)` distinct experts on average. Charge those
weights once across the routing group per pass. Account for key/value cache
traffic at each decode position and for recurrent state reads and writes. A change
in cache size can move the cost even when forward FLOPs barely change.

## Assess the comparison at Gate 5

Re-score the existing ladders before changing promotion decisions. Disabling
all added stages should reproduce the current projection. Report any ranking
changes when varying batch size and rollout volume. Compare stage estimates
with measured GPU-hours on matching runs, counting shared allocations only
once. Where measured rollout traces exist, replace the search estimate with
their actual prompt and generated tokens, including discarded attempts.

Once matched post-trained checkpoints exist, plot their downstream scores
against cumulative hours under the same evaluation protocol. Keep that
measurement separate from the base BPB projection.
