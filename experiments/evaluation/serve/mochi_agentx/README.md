# Mochi AgentX on one GB200 rack

Run a fixed cohort of 48 synthetic AgentX sessions against Mochi SFT step
400407. The replay admits sessions in source order and keeps each session on
one data-parallel rank. Each turn waits for its predecessor and the recorded
think time. The frozen prompts and generation budgets give every preset the
same 8,765,473 input tokens and 316,139 output tokens across 396 turns.

Prepare the cohort from the [original synthetic AgentX bundle](https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fusers%2Fdlwh%2Fbenchmarks%2Fmochi-agentx%2Fd8ae4609af65d54f6f35a12fdc55089bc328fa0846a9322d724652925937268a%2Fmochi-agentx.tar.gz).
Run these commands from the repository root.

```bash
bundle=s3://marin-us-east-02a/marin/users/dlwh/benchmarks/mochi-agentx/d8ae4609af65d54f6f35a12fdc55089bc328fa0846a9322d724652925937268a/mochi-agentx.tar.gz
work=$(mktemp -d)
uv run --no-sync fsutil cp "$bundle" "$work/mochi-agentx.tar.gz"
tar -xzf "$work/mochi-agentx.tar.gz" -C "$work"
mkdir -p artifacts/mochi-agentx
uv run --no-project --python 3.12 --exclude-newer 2026-11-26 --with agentx-harness==1.0.12 --with transformers==5.20.2 \
  python -m experiments.evaluation.serve.mochi_agentx.prepare \
  "$work/mochi-agentx/synthetic/mixed" artifacts/mochi-agentx/cohort.json.gz
```

The cutoff limits dependency drift in the preparation environment. The cohort
digest checks the generated inputs. Each speculative worker verifies its draft
manifest and stages the pinned files locally before starting vLLM.

Set a fresh job name and an output prefix you can write. Use `ep16` for the one-rack control, `ep8-dspark-cutlass` for the fastest measured
rollout, or `ep8-dspark` for the faster measured cold launch.

```bash
job=mochi-agentx-ep8-cutlass
preset=ep8-dspark-cutlass
username=YOUR_STORAGE_USERNAME
output="s3://marin-us-east-02a/marin/users/$username/benchmarks/$job"

uv run --no-sync iris --cluster=marin job run \
  --target-cluster cw-us-east-08a --job-name "$job" \
  --priority batch --tracking-category evaluation --enable-extra-resources \
  --gpu GB200x4 --replicas 16 --cpu 100 --memory 880g --disk 1t --timeout 14400 \
  --sync-package marin-core --secret-behavior isolate --include artifacts/mochi-agentx/cohort.json.gz \
  --egress-allow pypi.org:443 --egress-allow files.pythonhosted.org:443 \
  --egress-allow github.com:443 --egress-allow '*.githubusercontent.com:443' \
  --egress-allow download.pytorch.org:443 --egress-allow huggingface.co:443 \
  --egress-allow '*.huggingface.co:443' --egress-allow '*.hf.co:443' \
  --egress-allow '*.xethub.hf.co:443' -e HF_HUB_DISABLE_XET 1 \
  -- python -m experiments.evaluation.serve.mochi_agentx.run --preset "$preset" \
  --cohort artifacts/mochi-agentx/cohort.json.gz --output "$output"
```

Set `username` to your storage username. Iris co-schedules the sixteen
four-GPU tasks in one NVLink domain. The driver verifies the pinned cohort
digest before replay. It writes `run.json`, `cohort_result.json`, and available
Prometheus snapshots to the output prefix. The makespan starts at request
admission and ends at the last complete response. Iris task time also includes
weight loading, compilation, and teardown.

Use `ep64` for the initial single-server topology or `ep16-dspark` for the
four-replica speculative configuration. Use `--cohort` to load the same
compressed cohort from another location. Use paths without credentials, query
strings, or fragments. The run records the cohort digest.
