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

## Evidence

The [packed CP5 qualification](https://wandb.ai/marin-community/score-centering-cp-packing/artifacts/qualification/packed-cp5-qualification-01a16b97/v0)
and [Grug cost study](https://github.com/marin-community/marin-logbooks/issues/13)
describe earlier training revisions and workloads. Their timing results apply
to those versions. The [Snowball experiments](https://github.com/yonromai/marin/blob/14dae4c5e21179fd1b664e97ae6104b21837d6cd/docs/reports/score-centering-tim.md)
measured 8.61% more wall time for full SC on one allocation with fixed
weights and synthetic advantages. This does not establish the cost or
learning effect on a new training run.
