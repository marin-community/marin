# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Decode one response from the same snapshot as the open conversation."""

import hashlib
from functools import cache
from pathlib import Path

from finestore.reader import ReadView
from finestore.rl.run_records import ATTEMPTS_TABLE, RolloutMetadata
from huggingface_hub import hf_hub_download
from pydantic import ValidationError
from tokenizers import Tokenizer

# Match SkyRL's recorded vocabulary and pin the decoder too. Never use a trace
# field as a download URL, repository name or local path.
_REPO = "marin-community/marin-tokenizer-tools"
_REVISION = "3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09"
_VOCAB = "sha256:9e4b1007ef95a2c7ca9413c979c13e41a54c5fcacd7339083f042c90755b9763"
_FILE_SHA256 = "6a61ca2105a54e9984169b409581f31cc50330d1b47104af13c221b05e462e45"


class DecodeError(Exception):
    """A response is unavailable, but the stored conversation is still readable."""


@cache
def _tokenizer() -> Tokenizer:
    try:
        path = hf_hub_download(_REPO, "tokenizer.json", revision=_REVISION, token=False)
        data = Path(path).read_bytes()
    except (OSError, RuntimeError) as error:
        # The Hub client can raise RuntimeError when it retries after a connection failure.
        raise DecodeError("The matching tokenizer is unavailable.") from error
    if hashlib.sha256(data).hexdigest() != _FILE_SHA256:
        raise DecodeError("The tokenizer file failed verification.")
    return Tokenizer.from_buffer(data)


def decode(view: ReadView, attempt: str, ids: list[int]) -> str:
    row = view.point(ATTEMPTS_TABLE, attempt_id=attempt, field="rollout_metadata")
    if not row:
        raise DecodeError("The archive has no tokenizer metadata for this attempt.")
    try:
        metadata = RolloutMetadata.model_validate_json(row["value_json"])
    except ValidationError as error:
        raise DecodeError("The saved tokenizer metadata is invalid.") from error
    if (metadata.tokenizer_uri, metadata.tokenizer_revision, metadata.tokenizer_fingerprint) != (
        _REPO,
        _REVISION,
        _VOCAB,
    ):
        raise DecodeError("Hublot has no verified tokenizer for this attempt.")

    tokenizer = _tokenizer()
    # Tokenizers silently skips IDs outside its vocabulary.
    if min(ids) < 0 or max(ids) >= tokenizer.get_vocab_size():
        raise DecodeError("The saved output contains an unknown token.")
    return tokenizer.decode(ids, skip_special_tokens=False)
