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

Native Llama supports unquantized training, HF weight initialization, full-state
Levanter checkpoints, and tagged held-out evaluation. Set `hf_save_path` to a
local directory and `hf_save_steps` to export full-model HF snapshots. Export
requires an HF-compatible tokenizer, standard weighted RMSNorm, and bias-free
projections. Scratch runs use the data tokenizer and model configuration.
Export uses the staged tokenizer files and rejects tokenizers that require custom code.
HF-initialized runs rebuild the model config and copy `architectures` and `auto_map`
from the same snapshot used for weights. They inherit the snapshot's generation settings
when available. Setting `hf_generation_eos_token_ids` replaces those settings, including
other sampling defaults.

The training entry point rejects quantization, adapters, Hub uploads, and optional
entropy and harness callbacks.

Native checkpoints include model architecture and vocabulary metadata.
Restore validates those fields before constructing the explicitly sharded
template. Metadata-free weight loading relies on the
caller's complete vocabulary and architecture configuration.

## Training with the array APIs

The [base installation](../Installation.md#installing-as-a-library) supports
`NativeLlamaConfig.build` and `NativeLlamaModel.next_token_loss` directly.
Use `ArrayDataLoader` with a JAX `NamedSharding` for the leading batch axis.
The [two-device example](https://github.com/marin-community/marin/blob/main/lib/levanter/scripts/check_native_llama.py)
compares microbatch gradients with a full batch, applies an Adam update through
`TrainerState`, saves a checkpoint and verifies that the restored state preserves
parameter values and shardings.

Install the `named` extra for the general training and evaluation entry points,
the named model interface, and block RMS clipping. Native Llama does not support
`xla_flash`, even with the `named` extra installed.
