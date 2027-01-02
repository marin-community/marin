# Installation

If you are using GPUs, please follow the installation steps [here instead](Getting-Started-GPU.md).
If you're using a TPU, more complete documentation for setting that up is available [here](Getting-Started-TPU-VM.md).

## Installing as a library

For the training and evaluation commands and models that use named arrays, install the `named` extra. This includes runs that select
`model.type: llama_native` through the CLI.

```bash
pip install "marin-levanter[named]"
```

For the [Native Llama array APIs](reference/Native-Llama.md), install
`marin-levanter` without extras. This environment runs the model, `LmDataConfig`, array data loader,
`Trainer`, `TaggedEvaluator`, Adam optimizer and checkpoint APIs without Haliax.
Pass the sequence length as an integer to `train_mixture` and `tagged_eval_sets`.
Tagged and labeled evaluation use an integer `batch_size` and a JAX `NamedSharding`
for the leading batch dimension, such as `NamedSharding(mesh, PartitionSpec("data"))`.

`Trainer` defaults to explicit JAX sharding even when the `named` extra is installed.
For models that use named arrays, pass `layout=NamedTrainingLayout.from_config(config)`
from `levanter.named_training`.

Add the appropriate accelerator
extra for your platform. For example, use `marin-levanter[gpu]` for the array
APIs on NVIDIA GPUs or `marin-levanter[gpu,named]` for CLI training.

## Working from source

Clone the Marin workspace and [install uv](https://docs.astral.sh/uv/getting-started/installation/).
The development environment includes Haliax.

```bash
git clone https://github.com/marin-community/marin.git
cd marin
uv sync --package marin-levanter
uv run --package marin-levanter --group test pytest lib/levanter/tests/test_new_loader.py
```

To exercise the array APIs on two CPU devices in a separate environment, run
these commands from the repository root.

```bash
UV_PROJECT_ENVIRONMENT=.venv-array uv sync --package marin-levanter --no-dev --locked
JAX_NUM_CPU_DEVICES=2 .venv-array/bin/python lib/levanter/scripts/check_native_llama.py
```
