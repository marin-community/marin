# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare a base HF checkpoint for chat-SFT as a reproducible marin ``ArtifactStep``.

Some base models reserve unnamed vocabulary slots (Llama-3's ``<|reserved_special_token_N|>``)
that a chat protocol later repurposes as control tokens — for Delphi, the think/tool tokens
``<|start_think|>`` … . Two things have to happen before such a checkpoint can be fine-tuned on
that protocol, and this step makes both reproducible instead of a manual out-of-band prerequisite:

  1. **Rename the reserved slots** so the canonical strings tokenize to a single id each. The raw
     tokenizer has no entry for ``<|start_think|>``, so it fragments into ~6 byte pieces; training
     on that is wrong. :func:`inject_special_tokens` rewrites the slot contents in place (no new
     ids, no vocab growth). A base whose tokenizer already names the chat tokens skips this.
  2. **Reinitialize the corresponding rows.** A reserved slot's embedding and LM-head row are
     untrained, so SFT should not start from them. One of:

     - :class:`MeanRowInit` reseeds the listed embedding and LM-head rows from each matrix's
       per-column mean/std (a truncated normal), mirroring
       :func:`levanter.utils.token_init.reinitialize_some_tokens`.
     - :class:`AnchorRowInit` copies each listed LM-head row from an ordinary anchor token (for
       example ``<|end_think|>`` from ``" answer"``) and keeps the input embeddings.

The base can be a Hub repo or an HF directory in object storage or on local disk. The step holds
one target shard in memory at a time and streams files it leaves untouched to the output prefix.

:func:`prepare_checkpoint_step` expresses this as an ``ArtifactStep`` that emits a prepared HF
checkpoint + tokenizer directory. A config can depend on it (via ``PreparedModel``) to build its
inputs from a clean prefix, or point ``model_ref`` at a staged copy of its output; ``override_path``
adopts an already-staged prepared checkpoint instead of regenerating. The reserved-slot map is a
parameter, so the step is not tied to one model; ``configs/delphi_1e22.py`` is the first example.
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from fray.types import ResourceConfig
from fsspec import AbstractFileSystem
from huggingface_hub import HfFileSystem, list_repo_files
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, StepContext
from marin.execution.remote import remote
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.storage_path import StoragePath, prefix_join
from safetensors.numpy import load, save
from scipy.stats import truncnorm
from transformers import AutoTokenizer

from experiments.marin_tokenizer import inject_special_tokens

# Runtime-arg key for where the preparation job runs (excluded from the fingerprint).
_PREPARE_RESOURCES = "prepare_resources"

# Input-embedding and LM-head tensors, the only weights the reinit touches. The LM head must be
# untied: a checkpoint without lm_head.weight is rejected. These are the standard Llama/Qwen HF
# names, which the Delphi (Qwen3) and Snowball exports both use.
_LM_HEAD_TENSOR = "lm_head.weight"
_EMBEDDING_TENSORS = ("model.embed_tokens.weight", _LM_HEAD_TENSOR)
_SAFETENSORS_INDEX = "model.safetensors.index.json"
_SINGLE_SAFETENSORS = "model.safetensors"
# Files that the renamed tokenizer replaces; skipped when copying the base checkpoint through.
_TOKENIZER_PATTERNS = (
    "tokenizer*",
    "special_tokens_map.json",
    "added_tokens.json",
    "*.model",
    "vocab.json",
    "merges.txt",
)
_COPY_CHUNK = 32 * 1024 * 1024

# Delphi's embedding and LM-head tensors share a roughly 5 GB shard.
DEFAULT_PREPARE_RESOURCES = ResourceConfig.with_cpu(cpu=4, ram="32g", disk="20g")
_COMMIT_SHA = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class HubCheckpoint:
    """A Hub repo pinned to a full commit sha, so the artifact fingerprint names fixed weights."""

    repo: str
    revision: str

    def __post_init__(self):
        if not _COMMIT_SHA.fullmatch(self.revision):
            raise ValueError(f"{self.repo} needs a full commit sha, got {self.revision!r}")


@dataclass(frozen=True)
class CheckpointDir:
    """An HF checkpoint directory in object storage or on local disk."""

    path: str


CheckpointSource = HubCheckpoint | CheckpointDir


@dataclass(frozen=True)
class MeanRowInit:
    """Draw the listed embedding and LM-head rows from each matrix's per-column mean/std."""

    token_ids: tuple[int, ...]
    seed: int

    def __post_init__(self):
        if not self.token_ids or len(set(self.token_ids)) != len(self.token_ids):
            raise ValueError("token_ids must be nonempty and unique")
        if min(self.token_ids) < 0:  # numpy would read a negative id as a row from the end
            raise ValueError(f"token_ids must be nonnegative, got {self.token_ids}")


@dataclass(frozen=True)
class AnchorRowInit:
    """Copy each token's LM-head row from its anchor token's row; input embeddings are kept."""

    anchors: Mapping[int, int]  # special-token id -> ordinary anchor-token id

    def __post_init__(self):
        if not self.anchors:
            raise ValueError("anchors must name at least one token")
        if set(self.anchors.values()) & set(self.anchors):
            raise ValueError("an anchor token must not be reseeded itself")
        if min(*self.anchors, *self.anchors.values()) < 0:
            raise ValueError(f"anchor ids must be nonnegative, got {dict(self.anchors)}")


RowInit = MeanRowInit | AnchorRowInit


@dataclass(frozen=True)
class PrepareCheckpointConfig:
    """Identity-bearing inputs for one checkpoint preparation.

    ``token_renames`` maps a reserved vocabulary id to its canonical single-id string; empty keeps
    the base tokenizer. ``resources`` and ``output_path`` are pulled from the step context at run
    time, so they never enter the artifact's identity.
    """

    source: CheckpointSource
    token_renames: Mapping[int, str]  # reserved-slot id -> canonical string
    row_init: RowInit
    output_path: str
    resources: ResourceConfig


def _reinit_rows(matrix: np.ndarray, ids: Sequence[int], rng: np.random.Generator) -> np.ndarray:
    """Reseed rows ``ids`` from the matrix's per-column mean/std (truncated normal in [-3, 3]).

    Mirrors :func:`levanter.utils.token_init.reinitialize_some_tokens`: a reserved slot's untrained
    row starts from the pretrained embedding distribution instead of noise. Statistics are taken
    over the whole matrix (the handful of reserved rows are a negligible fraction).
    """
    mu = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    draw = truncnorm.rvs(-3.0, 3.0, size=(len(ids), matrix.shape[1]), random_state=rng)
    out = matrix.copy()
    out[list(ids)] = (draw * std + mu).astype(matrix.dtype)
    return out


def _reinit_shard_bytes(data: bytes, ids: Sequence[int], seed: int) -> bytes:
    """Reinitialize rows ``ids`` of the embedding/LM-head tensors in one safetensors shard's bytes.

    Every other tensor in the shard is round-tripped unchanged. Each embedding tensor draws from an
    independent, name-keyed PRNG stream so the result does not depend on tensor iteration order.
    """
    header_len = int.from_bytes(data[:8], "little")
    metadata = json.loads(data[8 : 8 + header_len]).get("__metadata__")
    tensors = load(data)
    for name in _EMBEDDING_TENSORS:
        if name in tensors:
            vocab_size = tensors[name].shape[0]
            if max(ids) >= vocab_size:
                raise ValueError(f"token ids {list(ids)} must lie in the {vocab_size}-token vocabulary")
            rng = np.random.default_rng([seed, _EMBEDDING_TENSORS.index(name)])
            tensors[name] = _reinit_rows(tensors[name], ids, rng)
    return save(tensors, metadata=metadata)


def _copy_lm_head_rows(data: bytes, anchors: Mapping[int, int]) -> bytes:
    """Copy LM-head rows from anchors to tokens in one safetensors shard's bytes.

    Edits the raw bytes because ``safetensors.numpy`` cannot load bfloat16.
    """
    header_len = int.from_bytes(data[:8], "little")
    header = json.loads(data[8 : 8 + header_len])
    entry = header[_LM_HEAD_TENSOR]
    vocab_size = entry["shape"][0]
    begin, end = entry["data_offsets"]
    row_bytes = (end - begin) // vocab_size
    base = 8 + header_len + begin
    if any(not 0 <= i < vocab_size for pair in anchors.items() for i in pair):
        raise ValueError(f"anchor ids {dict(anchors)} must lie in the {vocab_size}-token vocabulary")
    out = bytearray(data)
    for token, anchor in anchors.items():
        source = base + anchor * row_bytes
        target = base + token * row_bytes
        out[target : target + row_bytes] = data[source : source + row_bytes]
    return bytes(out)


def _rewrite_shard_bytes(data: bytes, row_init: RowInit) -> bytes:
    match row_init:
        case MeanRowInit(token_ids=token_ids, seed=seed):
            return _reinit_shard_bytes(data, token_ids, seed)
        case AnchorRowInit(anchors=anchors):
            return _copy_lm_head_rows(data, anchors)


def _edited_tensors(row_init: RowInit) -> tuple[str, ...]:
    return _EMBEDDING_TENSORS if isinstance(row_init, MeanRowInit) else (_LM_HEAD_TENSOR,)


@dataclass(frozen=True)
class _Source:
    """A base checkpoint's filesystem, root path and file names relative to that root."""

    fs: AbstractFileSystem
    root: str
    files: tuple[str, ...]

    def path(self, name: str) -> str:
        return prefix_join(self.root, name)


def _resolve_source(source: CheckpointSource) -> _Source:
    match source:
        case HubCheckpoint(repo=repo, revision=revision):
            files = tuple(list_repo_files(repo, revision=revision))
            return _Source(HfFileSystem(), f"{repo}@{revision}", files)
        case CheckpointDir(path=path):
            # Name files relative to the resolved root, in the filesystem's own path namespace, so a
            # relative path or a file:// URL lists the same names as a bare absolute path.
            fs, root = url_to_fs(path)
            base = StoragePath(root)
            files = tuple(sorted(StoragePath(found).relative_to(base) for found in fs.find(root)))
            if not files:
                raise ValueError(f"{path} is not a nonempty checkpoint directory")
            return _Source(fs, root, files)


def _stream_copy(src_fs: AbstractFileSystem, src: str, dst: str) -> None:
    """Stream a source file to the output prefix in chunks, without staging it whole on local disk."""
    with src_fs.open(src, "rb") as fin, StoragePath(dst).open("wb") as fout:
        shutil.copyfileobj(fin, fout, _COPY_CHUNK)


def _prepare_tokenizer(source: _Source, renames: Mapping[int, str], output_path: str) -> set[str]:
    """Download just the tokenizer files, rename the reserved slots, upload; return the files written.

    ``save_pretrained`` regenerates only the files it owns (e.g. ``tokenizer.json`` /
    ``tokenizer_config.json``); the returned set is what the base-checkpoint copy must then skip so
    it does not overwrite the renamed files. Any other tokenizer file the base ships (e.g.
    ``special_tokens_map.json``, which carries bos/eos, unaffected by the rename) is copied through.
    """
    with tempfile.TemporaryDirectory() as raw_dir, tempfile.TemporaryDirectory() as prepared_dir:
        for name in source.files:
            if any(fnmatch.fnmatch(name, pattern) for pattern in _TOKENIZER_PATTERNS):
                local = os.path.join(raw_dir, name)
                os.makedirs(os.path.dirname(local), exist_ok=True)  # e.g. original/tokenizer.model
                source.fs.get(source.path(name), local)
        tokenizer = AutoTokenizer.from_pretrained(raw_dir)
        inject_special_tokens(tokenizer, dict(renames)).save_pretrained(prepared_dir)
        written = [name for name in os.listdir(prepared_dir) if not name.startswith(".")]
        for name in written:
            StoragePath(prefix_join(output_path, name)).upload_from(os.path.join(prepared_dir, name))
        return set(written)


def _weight_map(source: _Source) -> dict[str, str]:
    """Each tensor's shard filename, from the safetensors index or a single file's header.

    Raises before anything is written if the checkpoint is incomplete: a shard the index names is
    missing, or an unindexed checkpoint has no ``model.safetensors``.
    """
    if _SAFETENSORS_INDEX in source.files:
        weight_map = json.loads(source.fs.cat_file(source.path(_SAFETENSORS_INDEX)))["weight_map"]
        missing = sorted(set(weight_map.values()) - set(source.files))
        if missing:
            raise ValueError(f"{_SAFETENSORS_INDEX} names shards missing from the checkpoint: {missing}")
        return weight_map
    if _SINGLE_SAFETENSORS not in source.files:
        raise ValueError(f"checkpoint has neither {_SAFETENSORS_INDEX} nor {_SINGLE_SAFETENSORS}")
    # Ranged reads, so a cross-region guard charges only the header bytes, not the whole file.
    path = source.path(_SINGLE_SAFETENSORS)
    header_len = int.from_bytes(source.fs.cat_file(path, start=0, end=8), "little")
    header = json.loads(source.fs.cat_file(path, start=8, end=8 + header_len))
    return {name: _SINGLE_SAFETENSORS for name in header if name != "__metadata__"}


def _target_shards(source: _Source, tensors: Sequence[str]) -> set[str]:
    """The shard filename(s) holding ``tensors``; every one must be present."""
    weight_map = _weight_map(source)
    missing = [name for name in tensors if name not in weight_map]
    if missing:
        raise ValueError(f"checkpoint has no {missing}; row init needs an untied LM head")
    return {weight_map[name] for name in tensors}


def run_prepare_checkpoint(config: PrepareCheckpointConfig) -> None:
    """Publish a checkpoint with reseeded token rows and optional tokenizer renames.

    Runs on a worker. A Hub source needs ``HF_TOKEN`` in the environment for gated repos
    (propagated the same way as the training job).
    """
    source = _resolve_source(config.source)
    target_shards = _target_shards(source, _edited_tensors(config.row_init))

    renamed = _prepare_tokenizer(source, config.token_renames, config.output_path) if config.token_renames else set()

    for name in source.files:
        if name in renamed:  # already uploaded as the renamed tokenizer
            continue
        src, dst = source.path(name), prefix_join(config.output_path, name)
        if name in target_shards:
            StoragePath(dst).write_bytes(_rewrite_shard_bytes(source.fs.cat_file(src), config.row_init))
        else:
            _stream_copy(source.fs, src, dst)


def _prepare_job(config: PrepareCheckpointConfig) -> None:
    """The step's ``run``: check the source, then dispatch the preparation as its own CPU Fray job.

    The check reads only the file list and the safetensors index or header, so a checkpoint the row
    init cannot edit (e.g. one without ``lm_head.weight``) fails before a CPU worker is requested.
    """
    _target_shards(_resolve_source(config.source), _edited_tensors(config.row_init))
    remote(run_prepare_checkpoint, resources=config.resources)(config)


def prepare_checkpoint_step(
    *,
    name: str,
    version: str,
    source: CheckpointSource,
    token_renames: Mapping[int, str],
    row_init: RowInit,
    override_path: str | None = None,
    resources: ResourceConfig = DEFAULT_PREPARE_RESOURCES,
) -> ArtifactStep[Artifact]:
    """The checkpoint preparation as a lazy ``ArtifactStep``.

    Its output directory is a prepared HF checkpoint + tokenizer, consumed by ``sft_step`` as both
    ``initialize_from_hf`` and the tokenizer. ``override_path`` pins an already-staged prepared
    checkpoint (adopted, not recomputed) so a config can reuse a validated artifact instead of
    regenerating it.
    """
    if override_path is not None:
        return ArtifactStep.adopt(name, version, source=override_path, kind=Artifact)

    def build_config(ctx: StepContext) -> PrepareCheckpointConfig:
        return PrepareCheckpointConfig(
            source=source,
            token_renames=dict(token_renames),
            row_init=row_init,
            output_path=ctx.output_path,
            resources=ctx.runtime_arg(_PREPARE_RESOURCES),
        )

    return ArtifactStep(
        name=name,
        version=version,
        artifact_type=Artifact,
        run=_prepare_job,
        build_config=build_config,
        runtime_args={_PREPARE_RESOURCES: resources},
    )
