# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared Hugging Face and parquet helpers for canonical release repair scripts."""

import json
from collections.abc import Callable, Iterator

import pyarrow.parquet as pq
from rigging.secrets import get_secret

ROW_GROUP_ROWS = 5_000


def hugging_face_token() -> str:
    """The write token the hf-write secret ref carries, under either key name."""
    for name in ("HF_RESTRICTED_WRITE_TOKEN", "HF_TOKEN"):
        value = get_secret(name)
        if value:
            return value
    raise RuntimeError("no Hugging Face token among HF_RESTRICTED_WRITE_TOKEN, HF_TOKEN")


def serializer(sample: str) -> Callable[[dict[str, object]], str]:
    """Choose compact JSON settings matching the sample; ASCII-only samples pick UTF-8 first."""
    for ensure_ascii in (False, True):
        options = {"separators": (",", ":"), "ensure_ascii": ensure_ascii}
        if json.dumps(json.loads(sample), **options) == sample:
            return lambda spec: json.dumps(spec, **options)
    raise ValueError("the base release serializes specs in a form this build does not mirror")


def batches(parquet: pq.ParquetFile) -> Iterator[dict[str, list[str]]]:
    """Each parquet row group as a column-name-to-string-values mapping."""
    for batch in parquet.iter_batches(batch_size=ROW_GROUP_ROWS):
        yield {name: batch.column(name).to_pylist() for name in batch.schema.names}
