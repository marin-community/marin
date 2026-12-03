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
     ids, no vocab growth).
  2. **Reinitialize the corresponding embedding rows.** A reserved slot's embedding (and LM-head
     row) is untrained, so it starts from noise. :func:`_reinit_rows` reseeds those rows from the
     matrix's per-column mean/std (a truncated normal), mirroring
     :func:`levanter.utils.token_init.reinitialize_some_tokens`, so SFT starts from a sensible
     point rather than the reserved slot's noise.

The base can be a Hub repo or an HF directory in object storage or on local disk. The edit only
touches the ``embed_tokens`` and ``lm_head`` rows, so the step holds only the safetensors shard that
contains those tensors in memory and streams every other file byte-for-byte to the output prefix.
The prepared checkpoint is the base checkpoint with those rows reseeded and the tokenizer renamed,
nothing else — so the untouched weights are provably identical to the base.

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

# Input-embedding and (untied) LM-head tensors, the only weights the reinit touches. A tied model
# omits lm_head.weight; only the tensors actually present are reinitialized. These are the standard
# Llama/Qwen HF names — the Delphi checkpoints are Qwen3ForCausalLM.
_EMBEDDING_TENSORS = ("model.embed_tokens.weight", "lm_head.weight")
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
class PrepareCheckpointConfig:
    """Identity-bearing inputs for one checkpoint preparation.

    ``token_renames`` maps a reserved vocabulary id to its canonical single-id string; those ids
    are exactly the embedding rows reinitialized. ``resources`` and ``output_path`` are pulled from
    the step context at run time, so they never enter the artifact's identity.
    """

    source: CheckpointSource
    token_renames: Mapping[int, str]  # reserved-slot id -> canonical string
    seed: int  # PRNG seed for the embedding reinitialization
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
            rng = np.random.default_rng([seed, _EMBEDDING_TENSORS.index(name)])
            tensors[name] = _reinit_rows(tensors[name], ids, rng)
    return save(tensors, metadata=metadata)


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


def _target_shards(source: _Source, tensors: Sequence[str]) -> set[str]:
    """The shard filename(s) holding ``tensors``, from the safetensors index.

    Raises before anything is written if the checkpoint is incomplete: a shard the index names is
    missing, or an unindexed checkpoint has no ``model.safetensors``.
    """
    if _SAFETENSORS_INDEX not in source.files:
        if _SINGLE_SAFETENSORS not in source.files:
            raise ValueError(f"checkpoint has neither {_SAFETENSORS_INDEX} nor {_SINGLE_SAFETENSORS}")
        return {_SINGLE_SAFETENSORS}
    weight_map = json.loads(source.fs.cat_file(source.path(_SAFETENSORS_INDEX)))["weight_map"]
    missing = sorted(set(weight_map.values()) - set(source.files))
    if missing:
        raise ValueError(f"{_SAFETENSORS_INDEX} names shards missing from the checkpoint: {missing}")
    return {weight_map.get(name, _SINGLE_SAFETENSORS) for name in tensors}


def run_prepare_checkpoint(config: PrepareCheckpointConfig) -> None:
    """Rename the reserved slots, reinit their embedding + LM-head rows, and publish the result.

    Runs on a worker. A Hub source needs ``HF_TOKEN`` in the environment for gated repos
    (propagated the same way as the training job).
    """
    source = _resolve_source(config.source)
    target_shards = _target_shards(source, _EMBEDDING_TENSORS)

    # (1) Rename the reserved slots so the canonical strings are single ids.
    renamed = _prepare_tokenizer(source, config.token_renames, config.output_path)

    # (2) Stream every other file to the output; rewrite only the embedding shard, in memory.
    for name in source.files:
        if name in renamed:  # already uploaded as the renamed tokenizer
            continue
        src, dst = source.path(name), prefix_join(config.output_path, name)
        if name in target_shards:
            shard = _reinit_shard_bytes(source.fs.cat_file(src), sorted(config.token_renames), config.seed)
            StoragePath(dst).write_bytes(shard)
        else:
            _stream_copy(source.fs, src, dst)


def _prepare_job(config: PrepareCheckpointConfig) -> None:
    """The step's ``run``: dispatch the preparation as its own CPU Fray job."""
    remote(run_prepare_checkpoint, resources=config.resources)(config)


def prepare_checkpoint_step(
    *,
    name: str,
    version: str,
    source: CheckpointSource,
    token_renames: Mapping[int, str],
    seed: int = 0,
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
            seed=seed,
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
