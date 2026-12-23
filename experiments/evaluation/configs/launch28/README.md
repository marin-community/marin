# Launch28 final December-policy comparison

Serving configs for the six-checkpoint `marin-2026-12-10` comparison that closes the #105/#115
wrap-up. Each file differs from `experiments/evaluation/serve/models/open-athena/Mochi-SFT-step400407.yaml`
only in `name` and `location`; the tokenizer, chat template, GB200 DP16/EP16 serving layout, and
agent settings are identical.

| Model config | Checkpoint provenance |
| --- | --- |
| `--model mochi-sft-step400407` (catalog) | Big Mochi SFT base, `hero-sft-fullab-step393k-v2` step 400407. Initializer of every run below. |
| `mochi-rl-loop-judge-control-step50.yaml` | #105 control arm, tree `805ebafc4e`, 50 steps, terminal checkpoint (no in-run eval). |
| `mochi-rl-loop-judge-treatment-step50.yaml` | #105 loop-judge treatment arm, same run family. |
| `mochi-rl-closure-compiler-treatment-step50.yaml` | #115 closure-compiler treatment arm, same run family. |
| `mochi-launch27-step50.yaml` | Launch27 (`mochi-combined-105-115-treatment`), step 50. |
| `mochi-launch28-step24.yaml` | Launch28 big Mochi v10, last committed step 24, exported by the run's own exporter. |

The three #105/#115 arms ran with `--checkpoint-every 10` and `--export latest`, had no validation
data or best-checkpoint callback, and the campaign dropped the step-40 mini in favour of step 50, so
their "best" checkpoint is the terminal step 50. Launch27 and Launch28 are likewise terminal or last
committed step; SFT-400407 is the base.
