# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Model path resolution and automatic inference sharding."""

import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from levanter.compat.hf_checkpoints import load_tokenizer
from levanter.compat.hf_generation_config import GENERATION_CONFIG_FILENAME
from levanter.model_cache import CacheMode, resolve_cached_model_path
from rigging.filesystem.storage_path import StoragePath
from transformers import AutoConfig, PreTrainedTokenizerBase

from marin.inference.vllm_server import _is_object_store_path

MODEL_CACHE_PREFIX = "quick-serve-models"


def _tool_template_probe() -> list[dict[str, object]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "probe",
                "description": "Probe the model's tool-aware chat template.",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]


def _vllm_model_path(path: str) -> str:
    """Return a local filesystem path instead of a ``file://`` storage URI."""

    parsed = urlsplit(path)
    if parsed.scheme != "file":
        return path
    if parsed.netloc not in ("", "localhost"):
        raise ValueError(f"vLLM cannot serve a non-local file URI: {path!r}")
    return unquote(parsed.path)


def select_tensor_parallel_size(
    num_attention_heads: int,
    num_chips: int,
    num_key_value_heads: int | None = None,
) -> int:
    """Pick the largest valid power-of-two tensor-parallel size."""

    if num_chips < 1:
        return 1
    best = 1
    candidate = 1
    while candidate <= num_chips:
        if num_attention_heads % candidate == 0 and _kv_heads_compatible(num_key_value_heads, candidate):
            best = candidate
        candidate *= 2
    return best


def _kv_heads_compatible(num_key_value_heads: int | None, tensor_parallel_size: int) -> bool:
    if not num_key_value_heads:
        return True
    return num_key_value_heads % tensor_parallel_size == 0 or tensor_parallel_size % num_key_value_heads == 0


def read_attention_heads(model: str, revision: str | None = None) -> tuple[int, int | None]:
    """Return attention and KV head counts from an HF or object-store config."""

    config_dict = _read_model_config_dict(model, revision)
    for scope in (config_dict, config_dict.get("text_config"), config_dict.get("llm_config")):
        if not isinstance(scope, dict):
            continue
        heads = scope.get("num_attention_heads")
        if heads:
            kv_heads = scope.get("num_key_value_heads")
            return int(heads), (int(kv_heads) if kv_heads else None)
    raise ValueError(f"Could not find num_attention_heads in the model config for {model!r}.")


def tool_chat_template(tokenizer: PreTrainedTokenizerBase) -> str | None:
    """Return the tokenizer template selected when a request contains tools."""
    if tokenizer.chat_template is None:
        return None
    return tokenizer.get_chat_template(tools=_tool_template_probe())


def read_tool_chat_template(model: str, revision: str | None = None) -> str | None:
    return tool_chat_template(load_tokenizer(model, revision=revision))


def _read_model_config_dict(model: str, revision: str | None = None) -> dict:
    if _is_object_store_path(model):
        return json.loads((StoragePath(model) / "config.json").read_text())
    return AutoConfig.from_pretrained(model, revision=revision, trust_remote_code=True).to_dict()


def read_generation_config(model: str, revision: str | None = None) -> dict:
    """The checkpoint's ``generation_config.json``, or an empty mapping when it ships none."""
    if _is_object_store_path(model):
        path = StoragePath(model) / GENERATION_CONFIG_FILENAME
        return json.loads(path.read_text()) if path.exists() else {}
    if Path(model).is_dir():
        local = Path(model) / GENERATION_CONFIG_FILENAME
        return json.loads(local.read_text()) if local.is_file() else {}
    try:
        return json.loads(Path(hf_hub_download(model, GENERATION_CONFIG_FILENAME, revision=revision)).read_text())
    except EntryNotFoundError:
        return {}


def resolve_model_path(
    model: str, cache_ttl_days: int, revision: str | None = None, *, cache_mode: CacheMode = CacheMode.POPULATE
) -> str:
    """Resolve and optionally mirror an HF model to the region-local cache."""

    if revision is None or _is_object_store_path(model):
        resolved = resolve_cached_model_path(
            model, cache_ttl_days=cache_ttl_days, cache_prefix=MODEL_CACHE_PREFIX, cache_mode=cache_mode
        )
        return _vllm_model_path(resolved)
    pinned_model = f"{model}@{revision}"
    resolved = resolve_cached_model_path(
        pinned_model,
        cache_ttl_days=cache_ttl_days,
        cache_prefix=MODEL_CACHE_PREFIX,
        cache_mode=cache_mode,
    )
    # With caching disabled, vLLM receives the bare model plus its separate revision argument.
    return model if resolved == pinned_model else _vllm_model_path(resolved)
