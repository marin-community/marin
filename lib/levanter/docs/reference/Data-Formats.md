# Dataset Format Reference

This document outlines the supported dataset formats in Levanter and how each format transforms raw data into model-ready tokens. These formats determine how Levanter tokenizes, structures, and masks training data.
For a more directed, tutorial-like guide, see the [Training Data Guide](../guides/Training-Data-Guide.md).

## Overview

Levanter supports three canonical formats:

| Format       | Intended Use                       | Required Fields                               | YAML Spec Example  |
|--------------|------------------------------------|-----------------------------------------------|--------------------|
| `text`       | Language modeling pretraining      | `"text"` → string                             | `type: text`       |
| `chat`       | Conversational fine-tuning (SFT)   | `"messages"` → list of turns in OpenAI format | `type: chat`       |
| `prebuilt`   | Pre-tokenized cache inputs         | `"input_ids"` → list of ints                  | `type: prebuilt`   |

!!! tip

     Extra fields in the JSON are ignored. All input must be valid JSONL (i.e., one JSON object per line).

---

## `text` Format

This is the default format used for pretraining.

**Expected Input:**
```jsonl
{"text": "The quick brown fox jumps over the lazy dog."}
```

#### Configuration

!!! tip

    For `text`, `format` is optional.

```yaml
format:
  type: text
  text_key: text  # optional, default is "text"
```

#### Processing:
- Tokenizes the value in `text_key`
- Appends EOS token and prepends BOS token if not already present

With `pack: false`, text documents form a continuous stream split into context-length sequences.
Training drops the incomplete final sequence. Validation retains that sequence with right padding,
so a nonempty corpus shorter than the context length still yields an example. Padding has segment
ID `-1` and zero loss weight, including the position predicting the first padding token. Existing
document boundaries remain intact; an empty corpus yields no examples. Direct datasets retain
their caller-provided packing and masks.

---

## `chat` Format

Used for multi-turn conversation datasets (e.g. ShareGPT, OpenChat, Tulu).

**Expected Input:**
```jsonl
{"messages": [
  {"role": "user", "content": "Hello!"},
  {"role": "assistant", "content": "Hi there!"}
]}
```

#### Configuration:

```yaml
format:
  type: chat
  messages_key: messages  # optional (default)
  pack: true  # optional (default)
  mask_user_turns: true  # optional (default). See below for important details!
  chat_template: |
    {{ bos_token }}
    {%- for message in messages -%}
    {%- if message['role'] == 'assistant' -%}
        <|start_header_id|>{{ message['role'] }}<|end_header_id|>
    {% generation %}{{- message['content'] | trim }}<|eot_id|>{% endgeneration %}\n
    {% else %}
    <|start_header_id|>{{ message['role'] }}<|end_header_id|>
    {{ message['content'] | trim }}<|eot_id|>
    {% endif %}
    {%- endfor -%}
    {%- if add_generation_prompt -%}
    <|start_header_id|>assistant<|end_header_id|>\n{% endif -%}
```

The `pack` field controls how documents are batched into fixed-length examples:

* `pack: true` (the default for chat) packs as many conversations as fit into each
  example, up to 64 per example.
* `pack: <n>` packs up to `n` conversations per example.
* `pack: false` produces a single example per conversation, padded to the context
  length. This is simpler but much less efficient than packing. Padding positions are
  excluded from attention across documents and carry zero loss weight, so the pad value
  never influences training. A conversation longer than the context length raises an
  error rather than being silently truncated — increase the context length or
  pre-filter such conversations.

For `supervised` and (raw) `text`, `pack: false` instead selects the continuous-stream
layout: documents are concatenated and chunked to the context length rather than being
kept one per example.

A packed component can also set `pack_lookahead_window` (a component-level field, next to
`pack`, not a format field). When the next in-order document does not fit, the packer takes
the first fitting document among up to `pack_lookahead_window` documents starting at that
one. A window of 1 matches sequential packing when no documents are dropped; lookahead
skips dropped documents without closing a pack. Skipped pending documents keep their
relative order. This trades a bounded, local amount of document reordering for less
padding. It requires a packed text or chat component; setting it on an unpacked or
prebuilt component raises an error. With a lookahead, packs may hold non-contiguous
documents.

#### Processing:
- Requires a `chat_template`:
  - If not supplied in config, will use `tokenizer.chat_template`
  - If neither is available, raises an error
- Uses template to flatten messages into a single token sequence
- Builds `loss_weight` so that only assistant spans are predicted

### Chat Templates

Chat templates are Jinja2 templates that format a list of messages into a single string.
Hugging Face provides mostly sufficient documentation [here](https://huggingface.co/docs/transformers/main/en/chat_templating_writing)
but **misses one important detail**: the template must contain `{%generation%}` to indicate where the assistant message
should be inserted. (See [here](https://github.com/huggingface/transformers/blob/main/src/transformers/tokenization_utils_base.py#L1530).)
We need this tag to construct the `loss_weight` for training, unless `mask_user_turns` is set to `false`.

Unfortunately, almost no tokenizers use this format, so you will need to write your own.

Here is an example we use in the [marin-community/marin-tokenizer](https://huggingface.co/marin-community/marin-tokenizer)
tokenizer:

```
{{ bos_token }}
{%- for message in messages -%}
{%- if message['role'] == 'assistant' -%}
    <|start_header_id|>{{ message['role'] }}<|end_header_id|>
{% generation %}{{- message['content'] | trim }}<|eot_id|>{% endgeneration %}\n
{% else %}
<|start_header_id|>{{ message['role'] }}<|end_header_id|>
{{ message['content'] | trim }}<|eot_id|>
{% endif %}
{%- endfor -%}
{%- if add_generation_prompt -%}
<|start_header_id|>assistant<|end_header_id|>\n{% endif -%}
```

The key points are:
* Wrap the assistant message in `{% generation %}` and `{% endgeneration %}` to indicate what the model is responsible
for predicting. Jinja's handling of white space is confusing to me, so you'll want to be careful there.
* Use `{{ bos_token }}` to prepend the BOS token.
* Ensure that the generation prompt resembles the format of the training data (e.g. the final `\n`).


---

## `prebuilt` Format

Used when your dataset already contains tokenized (pretokenized) sequences and optional loss weights.
The primary use case is when you have some custom logic for creating a dataset consisting of token IDs
and optionally loss weights, and you want to skip tokenization in Levanter.

`prebuilt` supports being created from jsonl/parquet, similarly to other formats, though
it is primarily intended to be used with [Direct Cache Construction](../guides/Direct-Cache-Construction.md).

**Expected Input:**
```jsonl
{"input_ids": [101, 2023, 2003, 1037, 7099], "loss_weights": [1, 1, 1, 1, 1]}
```

`loss_weights` is optional. When provided, it is multiplied by the standard causal mask.

#### Configuration:
```yaml
format:
  type: prebuilt
  input_ids_key: input_ids  # optional, default is "input_ids"
  loss_weights_key: loss_weights  # optional
```

Note that when being used programmatically, `prebuilt` also supports a `loss_weight_transform` `Callable` that
can be used to modify the loss weights on-the-fly. Primarily this is intended for thresholding or scaling loss weights
without needing to rebuild the cache.

#### Processing:
- Reads `input_ids` directly (no tokenization).
- Optional `loss_weights` are applied and multiplied by the causal mask.

---

## Programmatic direct datasets

Used when you construct an `AsyncDataset[LmExample]` directly in code and want to plug it into the
component/mixture plumbing without cache build/load.

```python
from levanter.data.text import DirectDatasetComponent, LmDataConfig

component = DirectDatasetComponent(datasets={"train": train_ds, "validation": val_ds})
config = LmDataConfig(components={"special": component})
```

Direct datasets yield `levanter.data.text.examples.LmExample` with any masking and packing already applied.
Use one-dimensional JAX arrays for tokens and loss weights. The loader adds the leading batch dimension.
Weight `i` scores the prediction of token `i + 1`. The last position has no target.

```python
import jax.numpy as jnp
from levanter.data.text.examples import LmExample

example = LmExample.causal(
    tokens=jnp.array([3, 4, 5, 6]),
    segment_ids=jnp.array([0, 0, 1, 1]),
)
# The two documents contribute one prediction each, with weights [1, 0, 1, 0].
```

---


## Image captions and conversations

- **Captions (`type: caption`)** — `ImageCaptionDatasetSourceConfig` reads one `image` and one `text` caption per row. Use `image_key` and `text_key` for other column names.
- **Conversations (`type: conversation`)** — `ImageTextConversationSourceConfig` reads turns from `messages`. Each `{"type": "image"}` in a turn takes the next image from the row’s `images` list.

Set `id` for a Hugging Face dataset, or list JSON, JSONL, or Parquet files in `train_urls` and `validation_urls`. Do not configure both forms on one source.

Captions work without a chat template. For conversations, wrap assistant replies in `{% generation %}` and `{% endgeneration %}`, or set `mask_prompt: false` to train on all text tokens.

For mixtures, set `shuffle` to `true` for a full shuffle, `false` for source order, or a `BlockShuffleConfig` with `io_block_size` and `window_blocks`.

The cache skips conversations that exceed `max_length` after image tokens are expanded and logs how many rows it drops. Text-only conversations can omit the `images` list.

Set `pixel_cache_dtype` on a single dataset or a mixture. The default, `uint8`, stores RGB pixels as bytes and restores normalized pixel tensors when the dataset is read. A 384×384 RGB image takes about 0.44 MB for byte pixels or 1.77 MB for float32 pixels before compression, excluding padding metadata. Set `pixel_cache_dtype: float32` to keep the processor's native outputs, including layouts that cannot round-trip through uint8. The two formats use separate cache paths.

The cache skips a row if any of its HTTP image downloads fails or returns unreadable image data. The build logs the total number of rows skipped across newly processed shards as `levanter/rows_skipped_failed_image_download`. Errors reading or decoding images from local files, object stores, or embedded bytes fail the build.

# API


## Overall Configs

::: levanter.data.text.datasets.LmDataConfig
::: levanter.data.text.datasets.BlockShuffleConfig
::: levanter.data.text.datasets.DatasetComponent
::: levanter.data.text.datasets.DatasetComponentBase
::: levanter.data.text.datasets.DirectDatasetComponent
::: levanter.data.text.datasets.LmDatasetSourceConfigBase
::: levanter.data.text.datasets.HfDatasetSourceConfig
::: levanter.data.text.datasets.UrlDatasetSourceConfig

## Formats

::: levanter.data.text.formats.LmDatasetFormatBase

::: levanter.data.text.formats.ChatLmDatasetFormat
::: levanter.data.text.formats.PrebuiltLmDatasetFormat
::: levanter.data.text.formats.TextLmDatasetFormat

## Datasets


::: levanter.data.packing.pack_documents

::: levanter.data.text.datasets.TokenSeqDataset
::: levanter.data.text.datasets.CausalLmDataset
::: levanter.data.text.datasets.ChatDataset
