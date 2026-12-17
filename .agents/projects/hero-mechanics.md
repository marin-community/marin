# Hero mechanics: understand, then simplify what is fragile

Goal: know what each component of the 535B-A23B hero does, and simplify or redesign the ones that learned fragile
mechanics. All numbers are for the merged 65K checkpoint (step 390251). Loss changes are on 1,024 validation windows
of 4,096 tokens, masked by document, against a baseline of 1.873, unless noted.

A mechanic counts as fragile when any of these holds:

1. One small part (a head, a direction, a dimension) carries a large loss if it is disturbed.
2. Two parts must cancel closely.
3. It breaks on input that training never showed but inference can.

A part that can be removed at no cost is not fragile. It is waste, and is listed apart.

## Fragile

| Mechanic | Evidence | Open question | Candidate change |
|---|---|---|---|
| Layer 46 MLP writes a spike up to ~3,100 that layer 47 head 40 cancels | Hiding it from layer 47: +5.6. Head 40 at its mean: +9.9. Spike and cancellation correlate 0.9999 per token (measured without document masking) | What it is for. It follows uncertainty: median 39 to 3,078 from the easiest to the hardest decile | A scalar times a learned bias, or a temperature, at the output. `hero-spike-probe-65k-2` did not test this fairly: the spike has a large part off its mean direction, which the edits left uncancelled |
| One head carries layer 45, and maybe 46 | At their means: layer 45 head 8 +3.9, layer 46 head 36 +1.8. Whole layers zeroed: 45 +2.9, 46 +0.46, so the head 36 figure is inflated by the mean | Whether heads 45.8 and 46.36 belong to the same circuit as the spike | Depends on the first row |
| Final dimension 1788 | Zeroed +0.125, mean +0.108. About 31% of the final squared norm on the prompt tokens | Whether it only sets the logit scale | Explicit logit scale |
| End-of-text vector: norm ~75 against ~0.1 for other tokens after layer 0 | Harmless under document masking. Without it, one such token at position 0 or 2 takes median loss from 1.83 to 6.50 or 5.20 | Why position 1 is much milder (2.23) | Let training see across some document boundaries, or bound the vector |

## Waste

| Part | Evidence | Open question |
|---|---|---|
| Routed experts, layers 0-2 | All three zeroed: +0.0006 | Where the useful depth starts: first 8 zeroed +0.017, first 12 +0.090 |
| Attention, layers 0-1 | Both zeroed: -0.0002 | None |
| Global attention, layers 3, 7, 11, 15 | All four zeroed: +0.0012 at 4K context | Cost at 65K context |
| Routed neurons with norm below 0.3 | 16.5% of them zeroed: no change in 65K Paloma or Uncheatable loss | None |

## Dead routed neurons: cause

Measured on experts 0, 100, 200 and 300 of layers 0, 1 and 30, from weights and MuonH momentum at steps 108,778,
146,139, 231,464 and 390,251 (`expert_momentum.py`).

- Dead neurons get no update. Newton-Schulz raises their share only about 4x, from ~1e-11 of a live neuron's momentum.
- They shrink only through the hyperball's rescale. Between two checkpoints every dead neuron of a layer shrinks by the
  same factor: 19x, 60x and 6.2x for layer 0 `w_up`.
- The gradient falls as the square of the neuron's size, because each projection's gradient is a product with the other
  two. Below a norm of about 0.01 per projection the rescale always wins.
- No neuron under 0.01 at step 108,778 came back. In layer 30 all neurons are alive.
- Extrapolating back, most dead neurons of layers 0 and 1 stopped learning between steps 10,000 and 40,000.

- The Newton-Schulz coefficients suit the matrix size: five steps map singular values from 0.0018 to 1 into 0.80-1.15,
  and an even 3,072-wide matrix sits at 0.018. Layer 30 has 2,605 of 3,072 directions above that floor, layer 0 has 93.
- About 25 steps would give layer 0's dead neurons full updates, and cut each live neuron's step to about a fifth. The
  count must be a multiple of five, because the per-step coefficients repeat.

Open: why they lose their gradient in the first place, and whether holding each neuron's norm would make early experts
useful. Layers 0-2 can be removed at no cost, so removing them is the simpler fix to test.

## Looks healthy

- Attention in layers 0-16, as a group. Any one layer zeroed costs +0.004 or less, but they back each other up: first 8
  zeroed +0.055, first 12 +0.310, first 17 +0.866. Nearly all of it is the local layers (+0.631 without the global ones).
- Experts per token: 9 and 10 gain 0.001 to 0.002, 12 loses at 65K (+0.003), 16 loses 0.01. Eight is close to the best.
- Copying: loss 0.05 on repeated random tokens, 0.09 from ~3,800 tokens back. Outside layer 0, 45.8 and 47.40, the
  largest single-head cost is +0.26 (35.6, far copies), so copy heads mostly back each other up.
- Single heads: 2,054 of 2,304 change real-text loss by under 0.0005 at their means. Five layer 0 heads cost +1.3 to
  +10.4, but zeroing all of layer 0 attention is free, so that is the mean's doing.
- Rounding of the spike costs nothing measurable in bf16. Lower-precision formats are untested.

## Being measured

- Gated norms and short convolutions: `hero-gate-probe-65k-1`.
- Copy attention against distance and context length: `hero-copy-distance-65k-2`.

## From finding to change

1. Explain the mechanic with an intervention, not a correlation.
2. Check whether small models learn it too. If they do not, a small-scale ablation cannot test the fix.
3. Try the replacement on the finished model first, where a fit is cheap.
4. Train it at small scale at the baseline step count, one change at a time, judged on Paloma macro loss and on the
   fragility measure itself.

## Probe pitfalls

- Mask attention across documents. An unmasked probe gave a false finding here.
- Check a mean ablation against zeroing. Layer 0 attention costs +7.5 at its mean and nothing at zero.
- Single-part ablations miss parts that back each other up. Remove them in groups too.
