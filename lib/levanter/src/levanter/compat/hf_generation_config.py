# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Generation defaults and stop tokens for Hugging Face checkpoint exports."""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

GENERATION_CONFIG_FILENAME = "generation_config.json"

END_OF_TURN_TOKENS = ("<|eot_id|>", "<|eom_id|>", "<|im_end|>", "<end_of_turn>")
"""Turn-boundary tokens added as stop tokens when emitted by the chat template or present in a base vocab."""


GenerationConfigDict = dict[str, Any]


class ExportTokenizer(Protocol):
    """Tokenizer fields needed to derive generation stop tokens."""

    @property
    def bos_token_id(self) -> int | None: ...

    @property
    def eos_token_id(self) -> int | None: ...

    def get_vocab(self) -> dict[str, int]: ...

    def __len__(self) -> int: ...


def stop_token_ids(tokenizer: ExportTokenizer, chat_template: str | None) -> list[int]:
    """Return the tokenizer EOS id and turn-boundary stop tokens.

    When ``chat_template`` is present, only turn-boundary tokens referenced by
    that template are included. When ``chat_template`` is absent (for example on
    base or merged exports), any turn-boundary tokens present in the tokenizer
    vocabulary are included so inference servers stop at turn boundaries.
    """
    ids = set()
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    vocab = tokenizer.get_vocab()
    if chat_template:
        ids.update(vocab[token] for token in END_OF_TURN_TOKENS if token in chat_template and token in vocab)
    else:
        ids.update(vocab[token] for token in END_OF_TURN_TOKENS if token in vocab)
    return sorted(ids)


def _token_id_list(value: int | list[int] | None) -> list[int]:
    if value is None:
        return []
    if isinstance(value, bool) or not isinstance(value, (int, list)):
        raise ValueError(f"eos_token_id must be an int or non-empty list of ints, got {value!r}")
    return [value] if isinstance(value, int) else list(value)


def validated_eos_token_ids(config: Mapping[str, Any] | None, *, vocab_size: int | None = None) -> list[int]:
    """Return the sorted, deduplicated in-vocab ``eos_token_id`` list from ``config``.

    Raises:
        ValueError: If ``config`` is not a mapping, lacks a non-empty
            ``eos_token_id``, or contains non-int/boolean/out-of-range ids.
    """
    if not isinstance(config, Mapping):
        raise ValueError(f"generation_config must be a mapping with eos_token_id, got {config!r}")
    raw_ids = _token_id_list(config.get("eos_token_id"))
    if not raw_ids:
        raise ValueError(f"generation_config must set a non-empty eos_token_id: {dict(config)}")
    for token_id in raw_ids:
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            raise ValueError(f"eos_token_id contains non-int value: {token_id!r}")
        if token_id < 0 or (vocab_size is not None and token_id >= vocab_size):
            bound = f"[0, {vocab_size})" if vocab_size is not None else ">= 0"
            raise ValueError(f"eos_token_id {token_id!r} is outside the tokenizer vocabulary {bound}")
    return sorted(set(raw_ids))


def _apply_sampling_defaults(
    config: GenerationConfigDict, sampling_defaults: Mapping[str, Any] | None
) -> GenerationConfigDict:
    if config.get("do_sample", True):
        for key, value in (sampling_defaults or {}).items():
            config.setdefault(key, value)
    return config


def generation_config_from_model_config(
    model_config: Mapping[str, Any],
    *,
    vocab_size: int,
    sampling_defaults: Mapping[str, Any] | None = None,
) -> GenerationConfigDict:
    """Build a validated generation config from a model config when no tokenizer is available."""
    if model_config.get("eos_token_id") is None:
        raise ValueError(
            f"Cannot export without {GENERATION_CONFIG_FILENAME}: provide a tokenizer, "
            "explicit generation_config with eos_token_id, or a model config with eos_token_id"
        )
    config: GenerationConfigDict = {
        "eos_token_id": validated_eos_token_ids(model_config, vocab_size=vocab_size),
    }
    if model_config.get("bos_token_id") is not None:
        config["bos_token_id"] = model_config["bos_token_id"]
    return _apply_sampling_defaults(config, sampling_defaults)


def compatible_reference_config(
    config: Mapping[str, Any],
    reference_vocab: Mapping[str, int],
    export_vocab: Mapping[str, int],
    *,
    export_pad_token_id: int | None,
) -> GenerationConfigDict | None:
    """Return compatible generation settings with an unmapped padding ID repaired."""
    if not reference_vocab.items() <= export_vocab.items():
        return None

    reference_ids = set(reference_vocab.values())
    result = dict(config)
    for key, value in config.items():
        if not key.endswith("_token_id") and key not in ("suppress_tokens", "begin_suppress_tokens"):
            continue
        if reference_ids.issuperset(_token_id_list(value)):
            continue
        if key != "pad_token_id":
            return None

        # A new word can occupy an ID that the reference reserved for padding.
        if export_pad_token_id is None:
            del result[key]
        else:
            result[key] = export_pad_token_id
    return result


def export_generation_config(
    tokenizer: ExportTokenizer,
    *,
    chat_template: str | None,
    explicit: Mapping[str, Any] | None = None,
    sampling_defaults: Mapping[str, Any] | None = None,
) -> GenerationConfigDict:
    """Complete preserved generation settings with export defaults and stop tokens.

    Explicit fields win over caller-supplied sampling defaults. ``eos_token_id``
    is the union of the explicit ids, the tokenizer EOS id, and turn-boundary
    tokens emitted by the exported chat template (or present in the vocabulary
    when exporting without a chat template). Greedy configs do not receive
    sampling defaults.

    Raises:
        ValueError: If no valid ``eos_token_id`` can be derived or an id is
            outside the tokenizer vocabulary.
    """
    config: GenerationConfigDict = dict(explicit or {})
    merged_eos = _token_id_list(config.get("eos_token_id")) + stop_token_ids(tokenizer, chat_template)
    config["eos_token_id"] = validated_eos_token_ids({"eos_token_id": merged_eos}, vocab_size=len(tokenizer))
    if "bos_token_id" not in config and tokenizer.bos_token_id is not None:
        config["bos_token_id"] = tokenizer.bos_token_id
    return _apply_sampling_defaults(config, sampling_defaults)


def write_generation_config(directory: str, config: Mapping[str, Any]) -> Path:
    """Write a validated, deterministic ``generation_config.json`` in ``directory``."""
    validated_eos_token_ids(config)
    path = Path(directory) / GENERATION_CONFIG_FILENAME
    path.write_text(json.dumps(dict(config), indent=2, sort_keys=True) + "\n")
    return path
