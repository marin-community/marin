# Native Llama

`model.type: llama_native` selects the array-backed Llama implementation in
`levanter.main.train_lm` and `levanter.main.eval_lm`. The default `llama` model
continues to use named arrays. Native Llama consumes raw token arrays, loss
weights and attention masks in training and tagged evaluation. It also supports
the named `LmHeadModel` interface. Parameters use output-first Hugging Face layouts.

See [Native model sharding](Native-Model-Sharding.md) for the mesh and parameter layouts.
Native Llama requires scanned layers, a replicated sequence dimension and
compatible head, MLP and vocabulary dimensions. Fresh runs pad the model
vocabulary to a multiple of the tensor-parallel size and preserve tokenizer
IDs. The default attention path uses Grug reference attention. Set
`model.attn_backend: splash` to use TPU Splash.

The initial route supports unquantized training, HF weight initialization,
full-state Levanter checkpoints and tagged held-out evaluation. Quantization,
adapters, HF export and optional entropy/harness callbacks are rejected by
the training entrypoint. Native checkpoints include model architecture and
vocabulary metadata; restore validates those fields before constructing the
explicitly sharded template. Metadata-free weight loading relies on the
caller's complete vocabulary and architecture configuration.

## Training with the array APIs

The [base installation](../Installation.md#installing-as-a-library) supports
`NativeLlamaConfig.build` and `NativeLlamaModel.next_token_loss` directly.
With Haliax absent, `Trainer` uses explicit JAX mesh axes and shards the leading
batch dimension according to `TrainerConfig.mesh`. Use `trainer.data_loader(dataset)`
for training and `trainer.add_eval_hook(dataset)` for validation. To select the
same layout in an environment with the `named` extra, set
`use_explicit_mesh_axes=True` on `TrainerConfig` and pass
`layout=ExplicitTrainingLayout(config.device_mesh, PartitionSpec(config.batch_axes))`
to `Trainer`.

The [two-device example](https://github.com/marin-community/marin/blob/main/lib/levanter/scripts/check_native_llama.py)
compares microbatch gradients with a full batch, runs an Adam update and validation
through `Trainer`, and verifies that checkpoint restore preserves the training
state and its shardings.

Install the `named` extra for the general training and evaluation entry points,
the named model interface, and block RMS clipping. Native Llama does not support
`xla_flash`, even with the `named` extra installed.
