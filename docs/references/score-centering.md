# PPO/TIS score centering

Score centering (SC) subtracts an estimate of the expected policy gradient
contribution at each response position in PPO with tokenwise truncated
importance sampling (TIS). A score is the gradient of a token's log probability
under the current policy. See the [paper](https://arxiv.org/html/2609.20807v1)
and [design note](https://marina.oa.dev/echo/wiki/608).

## Enable SC

SC defaults to off. Ordinary PPO needs only the sampled tokens. To enable
candidate capture and the correction, merge these settings into a
[SkyRL launch recipe](rl-launching.md).

```yaml
skyrl:
  trainer:
    strategy: megatron
    batch_builder: driver
    use_sample_packing: true
    algorithm:
      policy_loss_type: regular
      off_policy_correction: tis
      score_centering_enabled: true
      score_centering_top_k: 128
    policy:
      sequence_parallel_size: 1
      megatron_config:
        tensor_model_parallel_size: 1
  generator:
    backend: vllm
    run_engines_locally: true
```

`score_centering_top_k` sets K, the number of candidates per response token.
It defaults to 128. Leave `sampling_params.logprobs` at null or zero. Keep
full-distribution, temperature-only sampling, including sampling `top_k=-1`.
The `tis` preset caps the weight at two. A custom correction needs exactly
one token truncation rule.

Use a separate pre-update policy forward and the unchunked output projection.
The driver collects the candidate scores. Local vLLM transports exact token IDs
and numeric scores over the native client. Remote inference lacks this channel.
Use tensor and sequence parallel size one. Context parallel size one supports
padded and packed batches. Larger context parallel sizes require packing.
SC excludes distillation, auxiliary FTPO and other policy losses.
If a checkpoint contains queued groups without the required K candidates,
the loader regenerates those prompts when you resume with SC enabled.

## What the correction estimates

The behavior policy q generated the response. The student policy o scores
it before optimization. The current student p changes during optimization.
For a token with advantage A, PPO scales its score by
`A × min(o/q, cap) × p/o` until directional clipping turns off its gradient.
SC estimates the expectation of that contribution under q.

At each prefix the sampler saves the K most probable token IDs and their
full-vocabulary log probabilities. Megatron scores those same IDs at the query
that predicts each token. With batch size B and padded response length T,
chosen scores have shape `[B, T]` and candidate scores have shape `[B, T, K]`.
Column zero in T is the first response token. Prompt padding, masked tool
tokens and packing leave these coordinates unchanged.

Each distribution retains the probability mass outside the K candidates.
SC models the two other policies as proportional to p on those omitted tokens.
Their multiplier is then constant there. Since the probability-weighted sum
of all scores under p is zero, subtracting this multiplier leaves only K
terms. The approximation can be inaccurate when the omitted tokens have
different importance weights or clip decisions.

PPO detaches the coefficients and differentiates the correction only through
current student log probabilities. The correction already includes TIS.
PPO weights the sampled loss by TIS once. Both terms share the same mask,
policy data weights and whole-step reduction. The reported policy loss stays
equal to sampled PPO with TIS on the same inputs. Only the gradient changes.

At the start of an update, p equals o. PPO clipping is inactive and the
correction comes from truncating importance weights. If no weight exceeds
the cap, the correction vanishes. Later optimizer steps on the same batch
can also activate PPO clipping.

## Chat and generate

Native exact-token chat and generate return the same K candidates for the
same sampler output. Both order candidates by decreasing probability and
break ties by token ID. Both preserve numeric log probabilities below the
display floor. Chat retries append evidence in response order
and check the exact prompt prefix and token IDs. Public OpenAI logprobs and
echo use vLLM's normal formatting and prompt scoring.

## Estimate the correction during ordinary PPO

A probe estimates how much SC would change the gradient with respect to
the logits at the start of an update. This lets you check the size
of the correction before enabling it. The optimizer still runs ordinary
PPO with TIS. Full SC already scores every eligible position and disables
these probes.

At this snapshot only TIS truncation contributes to the correction.
The probe cannot see PPO clipping on later updates. Its estimate can be
larger or smaller than the correction after an optimizer step.

Set `trainer.algorithm.score_centering_probe.interval` to a positive integer
in the same recipe with `score_centering_enabled: false`. The interval defaults
to zero. With both options off, ordinary PPO requests and scores no
candidates. Probes require the same local vLLM and Megatron configuration as
SC. K defaults to 128.

For example, interval 10 selects one prompt group at the first published
policy step, then one at the first step at least 10 steps later. Starting at
step 1 gives steps 1, 11 and 21 if the sampler sees every step. The worker
keeps up to 32 evenly spaced positions per response among tokens with active
loss masks. A position is a zero-based offset in the full response, so a
masked tool token still occupies one position. The learner drops positions
that later lost their mask. On resume it ignores queued probes if probes
are off. If K changed, it skips only the rows with a different width.
In either case the response still trains ordinary PPO.

For B responses and at most S retained positions, offsets, sampled token
log probabilities and advantages have shape `[B, S]`. The behavior policy q
generated the tokens. The student scores the same candidate IDs before
optimization, when p equals o. Both sets of candidate log probabilities have
shape `[B, S, K]`. An ID of -1 marks padding. The learner discards these
tensors before optimization.

Read `score_centering_probe/coverage` as the fraction of loss tokens sampled.
The reported means describe those positions. Rejected groups, asynchronous
rollouts and the cap per response can change which tokens they represent.
`logit_correction_l1_ratio` divides the sum of the correction's absolute
logit gradients by the corresponding sum for ordinary PPO. The ratio is
absent when the denominator is zero. Unit-advantage metrics use A = 1.
These measurements cannot predict parameter updates or learning benefit.

The sampled `student_behavior_log_ratio_mean` compares scoring engines for
fresh tokens. For stale tokens it also includes policy drift. Tokens without
a policy stamp count as unknown. The learner counts stamps ahead of the
current step in `future_source_tokens` and excludes them from the estimate.

## Evidence

The [packed CP5 qualification](https://wandb.ai/marin-community/score-centering-cp-packing/artifacts/qualification/packed-cp5-qualification-01a16b97/v0)
and [Grug cost study](https://github.com/marin-community/marin-logbooks/issues/13)
describe earlier training revisions and workloads. Their timing results apply
to those versions. The [Snowball experiments](https://github.com/yonromai/marin/blob/14dae4c5e21179fd1b664e97ae6104b21837d6cd/docs/reports/score-centering-tim.md)
measured 8.61% more wall time for full SC on one allocation with fixed
weights and synthetic advantages. This does not establish the cost or
learning effect on a new training run.
