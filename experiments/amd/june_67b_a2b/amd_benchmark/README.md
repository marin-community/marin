# June 67B-A2B training-step benchmark on MI355X

This directory times one training step of Marin's June 67B-A2B mixture-of-experts model on two nodes of 8 AMD Instinct MI355X GPUs, on synthetic tokens. It needs no dataset, no checkpoint and no account with any service.

## What it measures

The full training step of the 67B model at its production shape, with the same model code, optimiser and parallel layout as our MI355X training runs; only the data is synthetic.

| Setting | Value |
|---|---|
| Model | 26 layers, hidden size 2,560, 20 query heads and 5 KV heads of dimension 128, vocabulary 128,256 |
| Attention | sliding window of 2,048 tokens on most layers, full causal on the long layers; Pallas-Triton flash attention (`gpu_pallas_triton_flash`) |
| Mixture of experts | 256 routed experts of width 1,280, 4 per token, plus a shared expert of width 2,560; about 67B parameters, about 2B active per token |
| MoE dispatch | Levanter's `ring_filtered` expert-parallel all-to-all; expert capacity factor 1.0, transport capacity factor 1.1 (on the synthetic tokens 0.14% of assignments are dropped) |
| Sequence length | 8,192 tokens |
| Global batch | 1,024 sequences (8.4M tokens) per step on 2 nodes: 64 sequences per GPU |
| Microbatching | 16 microbatches of 4 sequences per GPU; gradients summed in float32 and reduced once per step |
| Parallelism | expert parallelism over the 8 GPUs of a node (32 experts per GPU), one model replica per node, ZeRO-1: the expert weights' parameters and optimiser state are sharded over the replicas |
| Precision | bfloat16 compute, float32 parameters and optimiser state |
| Optimiser | MuonH (Muon for the weight matrices, Adam for the rest), the production schedule |
| Data | uniform-random token ids, fresh for every sequence |

Each run is 15 steps from a random initialisation. Steps 0–2 include compilation and autotuning, and the last step logs a duration of about 0.1 s rather than a full step, so the reported numbers are over steps 3–13.

## Software stack

The reference numbers used Python 3.12 and AMD's JAX build 642 for ROCm 10.2:

| Package | Version |
|---|---|
| `jax` | 0.12.2.dev20261201+56cc883cd (`jax-0.12.2.dev20261201+56cc883cd-py3-none-any.whl`) |
| `jaxlib` | 0.12.2.dev20261201+56cc883cd (`jaxlib-0.12.2.dev20261201+56cc883cd-cp312-cp312-manylinux_2_27_x86_64.whl`) |
| `jax-rocm10-pjrt` | 0.12.2.dev20261201+56cc883cd (`jax_rocm10_pjrt-0.12.2.dev20261201+56cc883cd-py3-none-manylinux_2_27_x86_64.whl`) |
| `jax-rocm10-plugin` | 0.12.2.dev20261201+56cc883cd (`jax_rocm10_plugin-0.12.2.dev20261201+56cc883cd-cp312-cp312-manylinux_2_27_x86_64.whl`) |
| `rocm[libraries,device-gfx950]` | 10.2.0, from `https://stable.repo.amd.com/rocm/core/whl-next/` |
| `ml-dtypes` | 0.7.0 |
| `triton` | 3.6.0 |
| RCCL | 2.32.3 (from the ROCm 10.2 wheels) |

Build the venv from the repository root with [uv](https://docs.astral.sh/uv/): first the repository's ROCm environment, then the four JAX wheels of build 642 and ROCm 10.2 in place of the pinned ones.

```bash
uv sync --all-packages --extra rocm --no-dev
uv pip install --python .venv/bin/python --no-deps \
  jax-0.12.2.dev20261201+56cc883cd-py3-none-any.whl \
  jaxlib-0.12.2.dev20261201+56cc883cd-cp312-cp312-manylinux_2_27_x86_64.whl \
  jax_rocm10_pjrt-0.12.2.dev20261201+56cc883cd-py3-none-manylinux_2_27_x86_64.whl \
  jax_rocm10_plugin-0.12.2.dev20261201+56cc883cd-cp312-cp312-manylinux_2_27_x86_64.whl
uv pip install --python .venv/bin/python ml-dtypes==0.7.0
uv pip install --python .venv/bin/python --index-url https://stable.repo.amd.com/rocm/core/whl-next/ \
  "rocm[libraries,device-gfx950]==10.2.0"
```

Check it with `.venv/bin/python -c "import jax; print(jax.__version__, jax.devices())"` on a GPU node: it should print the version above and 8 ROCm devices.

## Running it

From the repository root, on a Slurm cluster:

```bash
sbatch -A <account> -p <partition> -N 2 -t 0:45:00 -o <output dir>/%x-%j.out experiments/amd/june_67b_a2b/amd_benchmark/benchmark.sbatch <venv python> <output dir>
```

`<venv python>` is the venv's `bin/python`; `<output dir>` must be on a file system all nodes can reach. A run takes about 10 minutes: about 4 minutes to compile and autotune, then 15 steps of about 20 seconds.

The script sources `env.sh` (RCCL, HIP, JAX and XLA settings, including every XLA flag of the reference runs and `--xla_gpu_deterministic_ops=true`), creates a fresh per-fusion autotune cache in the output directory that both nodes share, and launches one process per node with `srun`. The inter-node network settings are site-specific and sit in one block in `benchmark.sbatch`: the reference runs used the AMD Pensando ANP RCCL network plugin, enabled by setting `RCCL_NET_PLUGIN_LIB` to the plugin library on the nodes. Adjust that block for your fabric. `STEPS` sets the number of steps (default 15).

`benchmark.py` refuses to start on more than one node unless `NCCL_PROTO=Simple`, and always unless XLA command buffers are off (`--xla_gpu_enable_command_buffer=`); `env.sh` sets both. On this stack other RCCL protocols can make a cross-node all-reduce read a peer's input before it is written, and command buffers corrupt device memory during training.

With the ANP plugin, RCCL communicator setup occasionally never completes at startup: some processes log that XLA's "Initialize clique" rendezvous may be stuck and no step is ever logged. Cancel and resubmit the job if no step has been logged 20 minutes after launch.

## Reading the results

Each node's process writes `<output dir>/june67b-mi355x-benchmark-<job id>-<node index>.log`, and the Slurm output file repeats the summary lines from node 0. At the end process 0 logs:

- `median step over steps 3-13: <s> s  <tokens/s> tokens/s  <TFLOP/s> model TFLOP/s  MFU <%>%`
- one line per local device with its peak memory.

Every step's metrics are also in the JSON log under `<output dir>/june67b-mi355x-benchmark-<job id>/`: `throughput/duration` (s/step), `throughput/mfu` and `memory/peak_gib_max`.

How the numbers are computed:

- s/step is `throughput/duration`, the device time of one step as the training loop measures it, and the reported value is its median over steps 3 to the second-to-last.
- Model FLOPs per sequence are computed analytically from the model shape (forward and backward of the active parameters and attention): 1.3766e14 FLOPs per 8,192-token sequence.
- MFU = (model FLOPs per sequence × 1,024 sequences / s/step) / (16 GPUs × 2.5166e15 FLOP/s), the dense bfloat16 peak of one MI355X from AMD's product brief.

## Reference results

Two nodes of 8 MI355X GPUs, the stack above, `NCCL_PROTO=Simple` with the ANP plugin, deterministic ops, 15 steps per run with steps 3–13 timed. The real-data rows are the same model, optimiser and settings on our pretraining data.

| Configuration | Data | Job | s/step | MFU % | Peak memory per GPU, GiB |
|---|---|---|---|---|---|
| This benchmark | synthetic | 12652 | 19.46 | 17.99 | 175.4 |
| Same configuration | real | 12646 | 20.04 | 17.47 | 175.8 |
| Same configuration | real | 12647 | 20.04 | 17.47 | 175.8 |
| Same configuration | real | 12651 | 19.98 | 17.52 | 175.8 |
| Same model without the MI355X ragged-dot tiles and with the attention forward recomputed in the backward | real | 12646 | 23.00 | 15.22 | 166.3 |

Uniform-random tokens route almost evenly: 0.14% of assignments are dropped and every step takes 19.43–19.49 s. On real data the router skews as training proceeds, drops rise to about 2.9% by step 13 and steps slow from about 19.6 s to 20.6 s, so the synthetic step is the faster number, 2.6–2.9% faster than real data over the same steps.
