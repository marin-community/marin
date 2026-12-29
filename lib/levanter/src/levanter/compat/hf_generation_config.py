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
    if isinstance(value, bool):
        raise ValueError(f"eos_token_id must be an int or non-empty list of ints, got {value!r}")
    if isinstance(value, int):
        return [value]
    if isinstance(value, list):
        return list(value)
    raise ValueError(f"eos_token_id must be an int or non-empty list of ints, got {value!r}")


def validate_generation_config_eos(config: Mapping[str, Any] | None, *, vocab_size: int | None = None) -> list[int]:
    """Validate that a generation config carries at least one in-vocab ``eos_token_id``."""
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
    config["eos_token_id"] = validate_generation_config_eos({"eos_token_id": merged_eos}, vocab_size=len(tokenizer))
    if "bos_token_id" not in config and tokenizer.bos_token_id is not None:
        config["bos_token_id"] = tokenizer.bos_token_id
    if config.get("do_sample", True):
        for key, value in (sampling_defaults or {}).items():
            config.setdefault(key, value)
    return config


def write_generation_config(directory: str, config: Mapping[str, Any]) -> Path:
    """Write a validated, deterministic ``generation_config.json`` in ``directory``."""
    validate_generation_config_eos(config)
    path = Path(directory) / GENERATION_CONFIG_FILENAME
    path.write_text(json.dumps(dict(config), indent=2, sort_keys=True) + "\n")
    return path
