# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Hugging Face tokenizer loading and Hub downloads for local and fsspec sources."""

import contextlib
import logging
import os
import random
import tempfile
import time
import urllib.parse
from collections.abc import Callable
from typing import TypeVar, cast

import huggingface_hub
import requests
import transformers.utils.hub
from huggingface_hub import ModelInfo
from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.file_download import repo_folder_name
from huggingface_hub.utils import EntryNotFoundError
from rigging.filesystem.atomic import fetch_file_atomic
from rigging.filesystem.storage_path import StoragePath
from transformers import AutoTokenizer, TokenizersBackend
from transformers.models.auto.tokenization_auto import get_tokenizer_config

from levanter.utils.hf_utils import HfTokenizer

logger = logging.getLogger(__name__)
TRANSFORMERS_V5_FAST_TOKENIZER_CLASS = "TokenizersBackend"


def is_url_like(path: str) -> bool:
    return urllib.parse.urlparse(path).scheme != ""


T = TypeVar("T")


def hf_hub_retry(fn: Callable[[], T], *, action: str, max_attempts: int = 8, max_sleep_seconds: float = 60.0) -> T:
    """Retry HuggingFace Hub operations that fail transiently (e.g. 5xx/429/timeouts).

    Args:
        fn: Callable to execute.
        action: Human-readable description of what we're doing (used for logs).
        max_attempts: Maximum number of attempts.
        max_sleep_seconds: Maximum sleep between retries.
    """
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if attempt >= max_attempts or not _is_retryable_hf_exception(exc):
                raise

            base_sleep_seconds = min(max_sleep_seconds, 2.0**attempt)
            sleep_seconds = base_sleep_seconds * (0.5 + random.random())  # [0.5, 1.5) jitter
            logger.warning(
                "HuggingFace Hub request failed while trying to %s. Retrying in %.1fs (%d/%d). Error: %s",
                action,
                sleep_seconds,
                attempt,
                max_attempts,
                exc,
            )
            time.sleep(sleep_seconds)

    raise RuntimeError(f"Unreachable: failed to {action} after {max_attempts} attempts.")


def _is_retryable_hf_exception(exc: Exception) -> bool:
    if isinstance(exc, HfHubHTTPError):
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        return status_code in {408, 429} or (status_code is not None and 500 <= status_code < 600)

    return isinstance(exc, (requests.exceptions.Timeout, requests.exceptions.ConnectionError))


def load_tokenizer(model_name_or_path, revision=None, local_cache_dir=None, trust_remote_code=True) -> HfTokenizer:
    """Load a tokenizer from Hugging Face or an fsspec path."""
    with patch_hf_hub_download():
        tokenizer_config = hf_hub_retry(
            lambda: get_tokenizer_config(model_name_or_path, revision=revision, cache_dir=local_cache_dir),
            action=f"read tokenizer config for {model_name_or_path!r}",
        )
        # AutoTokenizer parses the model config first, which can fail for models with a usable generic tokenizer.
        tokenizer_class = (
            TokenizersBackend
            if tokenizer_config.get("tokenizer_class") == TRANSFORMERS_V5_FAST_TOKENIZER_CLASS
            and "auto_map" not in tokenizer_config
            else AutoTokenizer
        )
        return cast(
            HfTokenizer,
            hf_hub_retry(
                lambda: tokenizer_class.from_pretrained(
                    model_name_or_path,
                    revision=revision,
                    cache_dir=local_cache_dir,
                    trust_remote_code=trust_remote_code,
                ),
                action=f"load tokenizer {model_name_or_path!r}",
            ),
        )


@contextlib.contextmanager
def patch_hf_hub_download():
    """
    Temporarily monkeypatch `hf_hub_download` to handle fsspec URLs, ensuring the temporary directory
    persists for the lifetime of the context manager.
    """
    original_hf_hub_download = transformers.utils.hub.hf_hub_download

    with tempfile.TemporaryDirectory() as tmpdir:

        def custom_hf_hub_download(*args, **kwargs):
            """
            Custom implementation of hf_hub_download to handle fsspec URLs.
            """
            repo_id = kwargs.get("repo_id", args[0] if len(args) > 0 else None)
            filename = kwargs.get("filename", args[1] if len(args) > 1 else None)
            cache_dir = kwargs.get("cache_dir", tmpdir)
            repo_type = kwargs.get("repo_type")
            revision = kwargs.get("revision")
            if repo_type is None:
                repo_type = "model"

            if revision is None:
                revision = "main"

            if repo_id and filename and is_url_like(repo_id):
                remote_path = StoragePath(repo_id) / filename
                local_path = os.path.join(
                    cache_dir, repo_folder_name(repo_id=repo_id, repo_type=repo_type), "snapshots", revision, filename
                )
                os.makedirs(os.path.dirname(local_path), exist_ok=True)

                if not fetch_file_atomic(str(remote_path), local_path):
                    raise EntryNotFoundError(f"File {remote_path} not found")
                return local_path

            # Fallback to the original implementation
            return original_hf_hub_download(*args, **kwargs)

        transformers.utils.hub.hf_hub_download = custom_hf_hub_download

        # we also need to monkeypatch huggingface_hub/utils/_validators.py:106 validate_repo_id
        # to allow fsspec paths
        original_validate_repo_id = huggingface_hub.utils._validators.validate_repo_id

        def custom_validate_repo_id(repo_id):
            if is_url_like(repo_id):
                return
            return original_validate_repo_id(repo_id)

        huggingface_hub.utils._validators.validate_repo_id = custom_validate_repo_id

        # transformers calls  model_info in _patch_mistral_regex to check if model is a base Mistral model
        original_model_info = huggingface_hub.hf_api.model_info

        def custom_model_info(repo_id, *args, **kwargs) -> ModelInfo:
            if is_url_like(repo_id):
                # `tags=None` makes is_base_mistral return False, skipping the problematic code path
                return ModelInfo(id="monkeypatched", tags=None)
            return original_model_info(repo_id, *args, **kwargs)

        huggingface_hub.hf_api.model_info = custom_model_info

        try:
            yield custom_hf_hub_download
        finally:
            transformers.utils.hub.hf_hub_download = original_hf_hub_download
            huggingface_hub.utils._validators.validate_repo_id = original_validate_repo_id
            huggingface_hub.hf_api.model_info = original_model_info
