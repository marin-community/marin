# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import abc
import contextlib
import dataclasses
import fnmatch
import functools
import hashlib
import json
import logging
import os
import posixpath
import random
import shutil
import tempfile
import time
import urllib.parse
import warnings
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Callable, Generic, Optional, Protocol, Self, Tuple, Type, TypeVar, Union, cast

import draccus
import equinox as eqx
import haliax
import huggingface_hub
import humanfriendly
import jax
import jax.numpy as jnp
import mergedeep
import requests
import transformers.utils.hub
from fsspec import AbstractFileSystem
from fsspec.asyn import get_loop
from fsspec.asyn import sync as fsspec_sync
from haliax import Axis
from haliax._src.state_dict import flatten_modules_for_export, to_state_dict
from haliax.jax_utils import is_jax_array_like, sync_global_devices
from haliax.partitioning import ResourceMapping
from haliax.state_dict import StateDict, from_torch_compatible_state_dict
from huggingface_hub import HfApi, ModelInfo, hf_hub_download, repo_exists, snapshot_download
from huggingface_hub.errors import HfHubHTTPError, RemoteEntryNotFoundError
from huggingface_hub.utils import EntryNotFoundError, GatedRepoError, HFValidationError
from jax import ShapeDtypeStruct
from jax._src.mesh import get_concrete_mesh
from jax.random import PRNGKey
from jaxtyping import Array, PRNGKeyArray
from rigging.filesystem.atomic import fetch_file_atomic
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.fsutil.verified_copy import COMPLETION_MANIFEST
from tqdm_loggable.auto import tqdm

from levanter.model_cache import DEFAULT_COMPLETE_MARKER
from levanter.callbacks import StepInfo
from levanter.compat.fsspec_safetensor import DEFAULT_STAGING_BUDGET_BYTES, read_safetensors_fsspec
from levanter.compat.hf_export import run_on_export_writer, save_hf_shards
from levanter.compat.hf_generation_config import (
    GENERATION_CONFIG_FILENAME,
    GenerationConfigDict,
    export_generation_config,
    write_generation_config,
)
from levanter.field_dtype_overrides import FieldDtypes, cast_with_field_dtypes, sorted_field_dtypes
from levanter.models.lm_model import LmConfig, LmHeadModel
from levanter.tokenizers import MarinTokenizer
from levanter.utils.cloud_utils import temp_dir_before_upload
from levanter.utils.byte_budget import HostByteBudget
from levanter.utils.hf_utils import HfTokenizer
from levanter.utils.jax_utils import best_effort_sharding, use_cpu_device
from levanter.utils.logging import silence_transformer_nag
from levanter.utils.py_utils import dataclass_with_default_init

silence_transformer_nag()
from transformers import (  # noqa: E402  # noqa: E402
    AutoConfig,
    AutoProcessor,
    AutoTokenizer,
    BaseImageProcessor,
    FeatureExtractionMixin,
    PreTrainedTokenizerBase,
    PreTrainedTokenizerFast,
    ProcessorMixin,
    TokenizersBackend,
)
from transformers import PretrainedConfig as HfConfig  # noqa: E402
from transformers.dynamic_module_utils import get_class_from_dynamic_module  # noqa: E402
from transformers.models.auto.tokenization_auto import get_tokenizer_config  # noqa: E402

DEFAULT_MAX_SHARD_SIZE = int(5e9)
MAX_CONCURRENT_HF_SHARDS = 16
DEFAULT_EXPORT_HOST_BUDGET_BYTES = DEFAULT_STAGING_BUDGET_BYTES
_PORTABLE_FAST_TOKENIZER_CLASS = "PreTrainedTokenizerFast"
_TRANSFORMERS_V5_FAST_TOKENIZER_CLASS = "TokenizersBackend"

logger = logging.getLogger(__name__)


def _convert_to_hf_url(model_id: str, revision: Optional[str] = None) -> str:
    """Convert a HuggingFace model ID to an hf:// URL for fsspec streaming.

    Args:
        model_id: HuggingFace model ID like "meta-llama/Llama-2-7b"
        revision: Optional git revision (branch, tag, or commit hash)

    Returns:
        An hf:// URL like "hf://meta-llama/Llama-2-7b" or "hf://meta-llama/Llama-2-7b@main"
    """
    if revision:
        return f"hf://{model_id}@{revision}"
    return f"hf://{model_id}"


def is_hf_model_id(path: str) -> bool:
    """Check if a path looks like a HuggingFace model ID (not a URL or local path)."""
    # If it contains "://", it's already a URL
    if "://" in path:
        return False
    # If it starts with "/" or "./" or "../", it's a local path
    if path.startswith("/") or path.startswith("./") or path.startswith("../"):
        return False
    # If it exists as a local directory, it's a local path
    if os.path.isdir(path):
        return False
    # Otherwise, assume it's an HF model ID
    return True


PYTORCH_MODEL = "pytorch_model.bin"
SAFE_TENSORS_MODEL = "model.safetensors"
PYTORCH_WEIGHTS_INDEX_NAME = "pytorch_model.bin.index.json"
SAFE_TENSORS_INDEX_NAME = "model.safetensors.index.json"


def build_generation_config(
    tokenizer: "PreTrainedTokenizerBase",
    eos_token_ids: list[int] | None,
) -> GenerationConfigDict | None:
    """Return a validated generation-config override for explicit EOS token IDs.

    Args:
        tokenizer: The tokenizer that will be saved with the checkpoint.
        eos_token_ids: Explicit list of EOS token IDs, or ``None`` to skip.

    Returns:
        A config override, or ``None`` if *eos_token_ids* is ``None``.

    Raises:
        ValueError: If the list is empty, contains non-ints, or contains
            IDs outside the tokenizer's vocabulary range.
    """
    if eos_token_ids is None:
        return None

    if not eos_token_ids:
        raise ValueError("hf_generation_eos_token_ids must be non-empty when set")

    vocab_size = len(tokenizer)
    for tid in eos_token_ids:
        if not isinstance(tid, int):
            raise ValueError(f"hf_generation_eos_token_ids contains non-int: {tid!r}")
        if not (0 <= tid < vocab_size):
            raise ValueError(f"Token ID {tid} out of range [0, {vocab_size})")

    return {"eos_token_id": sorted(set(eos_token_ids))}


def _coerce_to_hf_tokenizer(tokenizer: PreTrainedTokenizerBase | MarinTokenizer) -> PreTrainedTokenizerBase:
    # pyrefly: ignore[unsafe-overlap]  # MarinTokenizer is a runtime-checkable Protocol that overlaps PreTrainedTokenizerBase via __getattr__
    if isinstance(tokenizer, MarinTokenizer):
        tokenizer = tokenizer.as_hf_tokenizer()
    return tokenizer


def _embed_chat_template_in_tokenizer_config(
    tokenizer: PreTrainedTokenizerBase,
    local_path: str,
    chat_template: str | None = None,
) -> None:
    """Embed the chat template (the explicit ``chat_template`` argument if given, else the
    tokenizer's own) in the ``chat_template`` field of ``tokenizer_config.json``. The
    ``chat_template.jinja`` file that newer ``transformers.save_pretrained`` writes is updated to
    match when present, and created when an override is given. No-op when no template is set.
    """
    template = chat_template if chat_template is not None else getattr(tokenizer, "chat_template", None)
    if template is None:
        return

    # Write chat_template.jinja when overriding; otherwise only refresh an existing file.
    jinja_path = os.path.join(local_path, "chat_template.jinja")
    if chat_template is not None or os.path.exists(jinja_path):
        with open(jinja_path, "w") as f:
            f.write(template)

    config_path = os.path.join(local_path, "tokenizer_config.json")
    if not os.path.exists(config_path):
        logger.warning("Tokenizer config missing at %s; cannot embed chat_template", config_path)
        return

    with open(config_path) as f:
        tokenizer_config = json.load(f)

    if tokenizer_config.get("chat_template") == template:
        return

    tokenizer_config["chat_template"] = template
    with open(config_path, "w") as f:
        json.dump(tokenizer_config, f)


def _normalize_fast_tokenizer_class(tokenizer: PreTrainedTokenizerBase, local_path: str) -> None:
    """Use the cross-version class name for a generic fast-tokenizer export."""
    if tokenizer.__class__ is not PreTrainedTokenizerFast:
        return

    tokenizer_json_path = os.path.join(local_path, "tokenizer.json")
    if not os.path.exists(tokenizer_json_path):
        return

    config_path = os.path.join(local_path, "tokenizer_config.json")
    with open(config_path) as f:
        tokenizer_config = json.load(f)

    # Custom tokenizers own their class resolution through auto_map.
    if "auto_map" in tokenizer_config:
        return
    if tokenizer_config.get("tokenizer_class") != _TRANSFORMERS_V5_FAST_TOKENIZER_CLASS:
        return

    tokenizer_config["tokenizer_class"] = _PORTABLE_FAST_TOKENIZER_CLASS
    with open(config_path, "w") as f:
        json.dump(tokenizer_config, f, indent=2, sort_keys=True, ensure_ascii=False)
        f.write("\n")


def _save_tokenizer_pretrained(
    tokenizer: PreTrainedTokenizerBase | MarinTokenizer,
    local_path: str,
    chat_template: str | None = None,
) -> None:
    hf_tokenizer = _coerce_to_hf_tokenizer(tokenizer)
    if chat_template is not None:
        # Set before save_pretrained so it writes this template to tokenizer_config.json
        # and chat_template.jinja.
        hf_tokenizer.chat_template = chat_template
    hf_tokenizer.save_pretrained(local_path)
    _normalize_fast_tokenizer_class(hf_tokenizer, local_path)
    _embed_chat_template_in_tokenizer_config(hf_tokenizer, local_path, chat_template=chat_template)


@dataclass(frozen=True)
class RepoRef:
    """Represents a reference to a model (or similar) in a remote repository or local file system, and
    optionally a revision. This lets you load particular revisions or branches of a model.

    The string syntax is <model_name_or_path>@<revision>.

    """

    model_name_or_path: str
    revision: Optional[str] = None

    @staticmethod
    def from_string(s: str) -> "RepoRef":
        if "@" not in s:
            return RepoRef(s)
        model_name_or_path, revision = s.split("@")
        return RepoRef(model_name_or_path, revision)

    def __str__(self) -> str:
        if self.revision is None:
            return self.model_name_or_path
        return f"{self.model_name_or_path}@{self.revision}"

    def __repr__(self) -> str:
        return f"RemoteRev({self.model_name_or_path!r}, {self.revision!r})"


# register draccus parsing
draccus.decode.register(RepoRef, RepoRef.from_string)
draccus.encode.register(RepoRef, str)


class HFCompatConfig(LmConfig["LmWithHfSerializationMixin"]):
    @abc.abstractmethod
    def to_hf_config(self, vocab_size: int, config_overrides: Optional[dict] = None) -> HfConfig:
        pass

    @classmethod
    @abc.abstractmethod
    def from_hf_config(cls, hf_config: HfConfig) -> Self:
        pass

    @abc.abstractmethod
    def hf_checkpoint_converter(cls) -> "HfLmCheckpointConverter":
        """The default HfLmCheckpointConverter to use for this config class. We recommend that you
        define this as a @cached_property on your config class."""
        pass

    def hf_checkpoint_converter_for_source(
        self,
        ref: RepoRef | str | None,
        tokenizer: MarinTokenizer | PreTrainedTokenizerBase,
        *,
        check_tokenizer: bool = False,
    ) -> "HfLmCheckpointConverter":
        """Bind the converter to the source and tokenizer chosen by the caller."""
        config = self
        # Bind the data tokenizer before converter construction so scratch runs skip the reference tokenizer.
        if (
            not check_tokenizer
            and dataclasses.is_dataclass(self)
            and any(field.name == "tokenizer" for field in dataclasses.fields(self))
        ):
            config = dataclasses.replace(cast(Any, self), tokenizer=tokenizer)
        converter = config.hf_checkpoint_converter()
        if check_tokenizer:
            converter.warn_if_tokenizer_mismatch(tokenizer)
        return converter.replaced(reference_checkpoint=ref, tokenizer=tokenizer)

    def hf_checkpoint_vocab(self, hf_config: HfConfig, tokenizer_vocab: Axis) -> Axis:
        """Resolve the source vocabulary axis before building a model template."""
        return tokenizer_vocab.resize(hf_config.vocab_size)

    def with_hf_architecture(self, converter: "HfLmCheckpointConverter") -> "HFCompatConfig":
        """Read architecture from the converter's reference checkpoint."""
        return converter.config_from_hf_config(converter.default_hf_config)


class HfSerializableConfig(Protocol):
    """Configuration contract for checkpoint deserialization."""

    @classmethod
    def from_hf_config(cls, hf_config: HfConfig) -> Self: ...


class HfVisionConfig(HfSerializableConfig, Protocol):
    def to_hf_config(self, config_overrides: Optional[dict] = None) -> HfConfig: ...


VisionConfig = TypeVar("VisionConfig", bound=HfVisionConfig)


class VisionModelWithHfSerializationMixin(Generic[VisionConfig]):
    """Vision checkpoint contract with config-only initialization."""

    @property
    @abc.abstractmethod
    def config(self) -> VisionConfig:
        pass

    @classmethod
    @abc.abstractmethod
    def init(cls, config: VisionConfig, *, key: PRNGKeyArray) -> Self:
        pass


MConfig = TypeVar("MConfig", bound=HFCompatConfig)


class ModelWithHfSerializationMixin(Generic[MConfig]):
    @property
    @abc.abstractmethod
    def config(self) -> MConfig:
        pass

    @property
    @abc.abstractmethod
    def Vocab(self) -> Axis:
        pass

    @classmethod
    @abc.abstractmethod
    def init(cls, Vocab: Axis, config: MConfig, *, key: PRNGKeyArray) -> "ModelWithHfSerializationMixin":
        pass


class LmWithHfSerializationMixin(LmHeadModel, ModelWithHfSerializationMixin[MConfig]):
    @classmethod
    @abc.abstractmethod
    def init(cls, Vocab: Axis, config: MConfig, *, key: PRNGKeyArray) -> "LmWithHfSerializationMixin":
        pass


def _coerce_to_rr(s: Union[str, RepoRef]) -> RepoRef:
    if isinstance(s, RepoRef):
        return s
    else:
        return RepoRef.from_string(s)


LevConfig = TypeVar("LevConfig", bound=HfSerializableConfig)

# just for generating unique ids

KEYS_TO_COPY_FROM_BASE_CONFIG = {
    "architectures",
    "auto_map",
}


def _add_legacy_rope_keys(dict_config: dict) -> dict:
    rope_parameters = dict_config.get("rope_parameters")
    if not isinstance(rope_parameters, dict) or "rope_theta" not in rope_parameters:
        return dict_config

    legacy_config = dict(dict_config)
    legacy_config.setdefault("rope_theta", rope_parameters["rope_theta"])

    rope_scaling = {key: value for key, value in rope_parameters.items() if key != "rope_theta"}
    rope_type = rope_scaling.get("rope_type")
    legacy_config.setdefault("rope_scaling", None if rope_type in (None, "default") else rope_scaling)
    return legacy_config


def _causal_lm_architecture_name(hf_config_class: type) -> Optional[str]:
    """Return the HF causal-LM architecture class name for *hf_config_class*, or None.

    Uses the transformers name mapping (model_type -> architecture class name), which is a plain
    string table that does not require torch — unlike ``AutoModelForCausalLM._model_mapping``. This
    lets us record ``architectures`` in a saved config even when the reference checkpoint can't be
    fetched (gated repo or HF outage) and torch isn't installed.
    """
    # Importing modeling_auto pulls torch; defer so hf_checkpoints stays importable without torch
    # (the torch-free guarantee this function exists to provide).
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES  # noqa: PLC0415

    model_type = getattr(hf_config_class, "model_type", None)
    if model_type is None:
        return None
    return MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.get(model_type)


def _load_torch(path, dtype, fs: AbstractFileSystem | None = None) -> dict:
    import torch  # noqa: F401, PLC0415  # optional dep: torch

    device = torch.device("cpu")
    with contextlib.ExitStack() as stack:
        load_path = path
        if fs is not None:
            protocol = getattr(fs, "protocol", None)
            if isinstance(protocol, (list, tuple, set)):
                protocols = protocol
            else:
                protocols = (protocol,)
            if not any(p in ("file", "", None) for p in protocols):
                tmp = stack.enter_context(tempfile.NamedTemporaryFile())
                fs.get(path, tmp.name)
                load_path = tmp.name
                if not getattr(_load_torch, "_warned_download", False):
                    warnings.warn("Torch checkpoint loading requires downloading shards locally")
                    _load_torch._warned_download = True  # type: ignore[attr-defined]
            else:
                try:
                    load_path = fs._strip_protocol(path)  # type: ignore[attr-defined]
                except AttributeError:
                    load_path = path

        state_dict = torch.load(load_path, map_location=device)
    d = {}

    for k, v in tqdm(state_dict.items(), total=len(state_dict), desc="Loading weights"):
        v = _convert_to_jnp(v, dtype)
        if v is not None:
            v = _shard_best_effort(v, dtype)
        d[k] = v

    return d


def _load_safe_tensors(
    path,
    dtype,
    fs: AbstractFileSystem | None = None,
    staging_budget: HostByteBudget | None = None,
    mesh: jax.sharding.Mesh | None = None,
) -> dict:
    """Stream a safetensors shard from remote storage and return JAX arrays."""
    if fs is None:
        fs, stripped = url_to_fs(path, asynchronous=True)
        path = stripped
    else:
        try:
            path = fs._strip_protocol(path)  # type: ignore[attr-defined]
        except AttributeError:
            pass

    if mesh is None:
        mesh = get_concrete_mesh()

    loop = get_loop()
    bes = functools.partial(best_effort_sharding, mesh=mesh)

    # fsspec.asyn.sync erases the coroutine's Dict[str, jax.Array] return into a broad type.
    return cast(
        dict,
        fsspec_sync(
            loop,
            read_safetensors_fsspec,
            path,
            dtype_override=dtype,
            sharding_fn=bes,
            fs=fs,
            staging_budget=staging_budget,
        ),
    )


def _load_safetensor_shards(
    paths: list[str], dtype: Optional[jnp.dtype], fs: AbstractFileSystem | None = None
) -> dict:
    budget = HostByteBudget(DEFAULT_STAGING_BUDGET_BYTES)
    mesh = get_concrete_mesh()  # Mesh contexts are thread-local.

    def load(path: str) -> dict:
        return _load_safe_tensors(path, dtype, fs=fs, staging_budget=budget, mesh=mesh)

    with ThreadPoolExecutor(
        max_workers=min(MAX_CONCURRENT_HF_SHARDS, len(paths)), thread_name_prefix="hf_shard"
    ) as pool:
        shards = pool.map(load, paths)
        state_dict = {}
        for shard in shards:
            state_dict.update(shard)
    return state_dict


# NB: for large models this will be jitted several times (once for each unique subset of keys at least)
# but it means we get to benefit from dead code elimination and other goodness
@eqx.filter_jit
def _to_state_dict_with_dtype(
    model: ModelWithHfSerializationMixin | VisionModelWithHfSerializationMixin,
    dtype,
    subset: tuple[str, ...] | None,
    field_dtypes: FieldDtypes = (),
) -> StateDict:
    """
    Convert a model to a torch-compatible state dict, optionally converting floating-point arrays to a given dtype
    and optionally subsetting to a given set of keys. Fields in ``field_dtypes`` are exported in their own dtype.
    """
    if field_dtypes:
        model = cast_with_field_dtypes(model, dtype, field_dtypes)
        dtype = None
    # We don't want to directly use to_torch_compatible_state_dict because it will convert everything to numpy.
    # we don't want to do that here because we want to keep things as jax arrays so we can eval_shape and control
    # sharding

    # state_dict = to_torch_compatible_state_dict(model)
    # to_torch_compatible_state_dict is mostly these three steps (except it also converts to numpy)
    model = eqx.filter(model, is_jax_array_like)
    model = flatten_modules_for_export(model)
    state_dict = to_state_dict(model)

    if subset is not None:
        out = {}
        for k in subset:
            out[k] = state_dict[k]
        state_dict = out

    if dtype is not None:
        logger.info(f"Converting floating-point arrays in state_dict to {dtype}")
        for k, v in state_dict.items():
            if jnp.issubdtype(v.dtype, jnp.floating):
                state_dict[k] = v.astype(dtype)
            else:
                logger.debug(f"Skipping dtype conversion for non-floating point array {k} with dtype {v.dtype}")

    return state_dict


@dataclass(frozen=True)
class HfCheckpointIO(Generic[LevConfig]):
    """Shared checkpoint configuration, state-dict I/O, and shard export."""

    LevConfigClass: Type[LevConfig]
    reference_checkpoint: Optional[RepoRef]
    """Default checkpoint for weights and configuration, and source of bundled model code."""

    HfConfigClass: Type
    """Hugging Face config class, inferred from the reference checkpoint when omitted."""

    config_overrides: Optional[dict] = None
    """Values to override in the exported Hugging Face config, such as auto_map."""

    trust_remote_code: bool = False
    """Whether to allow Hugging Face to execute custom code from the checkpoint repository."""

    ignore_prefix: Optional[str] = None
    """Prefix to strip when checkpoints differ between a pretrained base model and its task-specific head."""

    @staticmethod
    def _infer_config_class(hf_config_class, ref, trust_remote_code):
        if hf_config_class is None:
            if ref is None:
                raise ValueError("Must provide either config class or reference_checkpoint")
            path, rev = ref.model_name_or_path, ref.revision
            config = _load_hf_config(path, revision=rev, trust_remote_code=trust_remote_code)
            clss = type(config)
        elif isinstance(hf_config_class, str):
            if ref is None:
                raise ValueError("Must provide either config class or reference_checkpoint")
            path, rev = ref.model_name_or_path, ref.revision
            HFConfig = get_class_from_dynamic_module(
                hf_config_class,
                path,
                revision=rev,
                local_files_only=not trust_remote_code,
            )
            clss = HFConfig
        else:
            clss = hf_config_class
        return clss

    @cached_property
    def default_hf_config(self) -> HfConfig:
        return self.hf_config_from_hf_checkpoint(None)

    @cached_property
    def default_config(self) -> LevConfig:
        return self.config_from_hf_config(self.default_hf_config)

    def config_from_hf_config(self, hf_config, overrides: Optional[dict] = None) -> LevConfig:
        config = self.LevConfigClass.from_hf_config(hf_config)
        if overrides is not None:
            config = dataclasses.replace(config, **overrides)  # type: ignore
        return config

    def config_from_hf_checkpoint(self, ref: Optional[Union[str, RepoRef]] = None) -> LevConfig:
        config = self.hf_config_from_hf_checkpoint(ref)
        return self.config_from_hf_config(config)

    def hf_config_from_hf_checkpoint(self, ref: Optional[Union[str, RepoRef]] = None) -> HfConfig:
        path, rev = self._get_ref(ref)
        return _load_hf_config(
            path,
            revision=rev,
            trust_remote_code=self.trust_remote_code,
            config_class=self.HfConfigClass,
        )

    def _get_ref(self, ref) -> Tuple[str, Optional[str]]:
        if ref is None:
            if self.reference_checkpoint is None:
                raise ValueError("Must provide a reference checkpoint to load HFConfig from")
            ref = self.reference_checkpoint
        ref = _coerce_to_rr(ref)
        return ref.model_name_or_path, ref.revision

    def load_state_dict(self, ref: Optional[Union[str, RepoRef]] = None, dtype: Optional[jnp.dtype] = None) -> dict:
        """Load a state dict from either HF Hub or a GCS path.

        HuggingFace model IDs are converted to hf:// URLs and streamed directly
        without caching to local disk.
        """
        if ref is None:
            ref = self.reference_checkpoint
        if ref is None:
            raise ValueError("Must provide a checkpoint to load from")

        id, rev = self._get_ref(ref)

        if "://" in id:
            if rev is not None:
                raise ValueError("Revisions not supported for explicit URLs")
            return self._load_from_remote(id, dtype)

        # Convert HF model IDs to hf:// URLs and stream directly
        if is_hf_model_id(id):
            hf_url = _convert_to_hf_url(id, rev)
            logger.info(f"Loading from HuggingFace Hub: {hf_url}")
            return self._load_from_remote(hf_url, dtype)

        for index_file in [SAFE_TENSORS_INDEX_NAME, PYTORCH_WEIGHTS_INDEX_NAME]:
            try:
                return self._load_shards(id, index_file, rev, dtype)
            except EntryNotFoundError:
                pass
            except HFValidationError:
                pass

        with _patch_hf_hub_download() as hf_hub_download:
            # TODO: load models from gcs etc.
            if os.path.exists(os.path.join(id, SAFE_TENSORS_MODEL)):
                state_dict = _load_safe_tensors(os.path.join(id, SAFE_TENSORS_MODEL), dtype)
            elif os.path.exists(os.path.join(id, PYTORCH_MODEL)):
                state_dict = _load_torch(os.path.join(id, PYTORCH_MODEL), dtype)
            else:
                try:
                    model_path = hf_hub_download(id, SAFE_TENSORS_MODEL, revision=rev)
                    state_dict = _load_safe_tensors(model_path, dtype)
                except (EntryNotFoundError, HFValidationError):
                    model_path = hf_hub_download(id, PYTORCH_MODEL, revision=rev)
                    state_dict = _load_torch(model_path, dtype)

            return state_dict

    def _load_shards(self, id: str, index_file: str, rev: Optional[str], dtype) -> dict:
        """Load model from sharded files based on the provided index."""
        with _patch_hf_hub_download() as hf_hub_download:
            index_path = os.path.join(id, index_file)
            if not os.path.exists(index_path):
                # Download the index file if not found locally
                index_path = hf_hub_download(id, index_file, revision=rev)

            with open(index_path, "r", encoding="utf-8") as f:
                index = json.load(f)

            # Keep shard order deterministic across hosts.
            shard_files = list(dict.fromkeys(index["weight_map"].values()))
            if "safetensors" in index_file:
                loader = _load_safe_tensors
            else:
                loader = _load_torch

            shard_paths = []
            for shard_file in shard_files:
                shard_path = os.path.join(id, shard_file)
                if not os.path.exists(shard_path):
                    # Download the shard if not found locally
                    shard_path = hf_hub_download(id, shard_file, revision=rev)

                shard_paths.append(shard_path)

            if loader is _load_safe_tensors:
                return _load_safetensor_shards(shard_paths, dtype)

            final_state_dict = {}
            for shard_path in shard_paths:
                final_state_dict.update(loader(shard_path, dtype))

        return final_state_dict

    def _load_from_remote(self, url: str, dtype: Optional[jnp.dtype] = None) -> dict:
        """Load a state dict from a remote URL understood by fsspec."""

        final_state_dict = {}

        fs: AbstractFileSystem
        fs, path = url_to_fs(url)

        shard_files, loader = self._locate_shard_files(fs, path)

        if not shard_files:
            raise FileNotFoundError(f"No HF-ish checkpoint files found in {url}")

        shard_paths = [prefix_join(path, shard_file) for shard_file in shard_files]
        if loader is _load_safe_tensors:
            return _load_safetensor_shards(shard_paths, dtype, fs=fs)

        for shard_path in shard_paths:
            if not fs.exists(shard_path):
                raise FileNotFoundError(f"Shard file {shard_path} not found")

        assert loader is not None
        for shard_path in shard_paths:
            final_state_dict.update(_load_torch(shard_path, dtype, fs=fs))

        return final_state_dict

    def _locate_shard_files(self, fs: AbstractFileSystem, path) -> tuple[list[str] | None, Callable]:
        """
        Locate shard files in a GCS path. Returns a list of shard files and a loader function.
        """

        shard_files = None
        loader = None
        # First try to load sharded checkpoint
        for index_file in [SAFE_TENSORS_INDEX_NAME, PYTORCH_WEIGHTS_INDEX_NAME]:
            index_path = prefix_join(path, index_file)
            if fs.exists(index_path):
                with fs.open(index_path, "r") as f:
                    index = json.load(f)

                shard_files = list(dict.fromkeys(index["weight_map"].values()))

                if "safetensors" in index_file:
                    loader = _load_safe_tensors
                else:
                    loader = _load_torch

                break

        # If no index file found, try loading single file checkpoint
        if not shard_files:
            for model_file in [SAFE_TENSORS_MODEL, PYTORCH_MODEL]:
                model_path = prefix_join(path, model_file)
                if fs.exists(model_path):
                    shard_files = [model_file]

                    if model_file == SAFE_TENSORS_MODEL:
                        loader = _load_safe_tensors
                    else:
                        loader = _load_torch

                    break

        return shard_files, loader  # type: ignore

    def with_config_overrides(self, config_overrides: dict, merge: bool = True) -> Self:
        if self.config_overrides is not None and merge:
            config_overrides = cast(dict, mergedeep.merge({}, self.config_overrides, config_overrides))
        return dataclasses.replace(self, config_overrides=config_overrides)  # type: ignore

    def _merge_hf_config(
        self,
        config: HfConfig,
        *,
        fallback_architecture: Optional[str] = None,
        derived_config: Optional[dict] = None,
    ) -> dict:
        """Merge reference metadata and explicit overrides into an exported config."""
        dict_config = config.to_dict()

        try:
            base_config = self.default_hf_config
        except ValueError:
            base_config = None
            logger.warning("No reference checkpoint set; skipping base HF config metadata copy.")
        except OSError as e:
            warnings.warn(
                f"Could not load reference HF config from {self.reference_checkpoint!r} ({type(e).__name__});"
                " saving with locally generated config metadata."
            )
            base_config = None
            if fallback_architecture is not None:
                dict_config["architectures"] = [fallback_architecture]

        if base_config is not None:
            for key in KEYS_TO_COPY_FROM_BASE_CONFIG:
                value = getattr(base_config, key, None)
                if value is not None:
                    dict_config[key] = value

        return cast(dict, mergedeep.merge({}, dict_config, derived_config or {}, self.config_overrides or {}))

    def _resolve_save_reference_code(self, save_reference_code: Optional[bool]) -> bool:
        """Determine whether reference code should be bundled with the checkpoint."""
        #  the way we determine this is if the config class is in the HF package or not
        if save_reference_code is None:
            if self.reference_checkpoint is None:
                return False
            return not self.HfConfigClass.__module__.startswith("transformers.")

        return save_reference_code

    def _save_code_local(self, path):
        if self.reference_checkpoint is None:
            warnings.warn("No reference checkpoint provided, so no code will be saved")
            return

        repo, revision = self._get_ref(self.reference_checkpoint)

        # first we're going to decide what code to save
        # as a heuristic, we'll use .gitattributes to decide what to save: anything not in LFS will be saved
        # need to also save the .gitattributes file itself
        # TODO: .gitignore too? it's not used a lot with the hub
        if _is_url_like(repo):
            remote_attributes = StoragePath(repo) / ".gitattributes"
            attributes_path = str(remote_attributes) if remote_attributes.exists() else None
        elif os.path.exists(repo):
            # local path
            if revision is not None:
                warnings.warn("Ignoring revision because this is a local path. We don't handle this case well yet")
            attributes_path = os.path.join(repo, ".gitattributes")
            if not os.path.exists(attributes_path):
                attributes_path = None
        else:
            # check hub
            try:
                attributes_path = hf_hub_download(repo_id=repo, filename=".gitattributes", revision=revision)
            except EntryNotFoundError:
                attributes_path = None
            except GatedRepoError:
                attributes_path = None

        if attributes_path is None:
            warnings.warn("HF Export - No .gitattributes file found, using a heuristic to decide what to save")
            ignore_files = [
                ".git",
                "*.bin.*",
                "*.lfs.*",
                "*.bin",
                "*.h5",
                "*.tflite",
                "*.tar.gz",
                "*.ot",
                "*.onnx",
                "*.msgpack",
                "model.safetensors",
            ]
        else:
            # read the attributes file and get the globs
            with StoragePath(attributes_path).open("r") as f:
                attributes = f.read()
            ignore_files = [".git"]
            for line in attributes.split("\n"):
                line = line.strip()
                if line.startswith("#") or line == "":
                    continue
                # NB: this is not a full implementation of .gitattributes, but it's good enough for our purposes
                if "filter=lfs" in line:
                    ignore_files.append(line.split()[0])

        # Reference weights must never overwrite the newly trained export.
        ignore_files.extend(
            [
                "*.safetensors",
                "*.safetensors.index.json",
                "pytorch_model.bin",
                "pytorch_model-*.bin",
                "pytorch_model.bin.index.json",
                COMPLETION_MANIFEST,
                DEFAULT_COMPLETE_MARKER,
            ]
        )
        if _is_url_like(repo):
            reference_root = StoragePath(repo)
            walked_root = None
            for directory, _, filenames in reference_root.walk():
                # The filesystem may canonicalize the URI authority (for example memory://).
                if walked_root is None:
                    walked_root = directory
                for filename in filenames:
                    source = directory / filename
                    relative = source.relative_to(walked_root)
                    if any(
                        fnmatch.fnmatch(relative, pattern)
                        or any(fnmatch.fnmatch(part, pattern) for part in relative.split("/"))
                        for pattern in ignore_files
                    ):
                        continue
                    destination = os.path.join(path, relative)
                    os.makedirs(os.path.dirname(destination), exist_ok=True)
                    source.download_to(destination)
            return
        if os.path.exists(repo):
            local_code_path = repo
        else:
            local_code_path = snapshot_download(repo, revision=revision, ignore_patterns=ignore_files)

        # now we'll save the code
        os.makedirs(path, exist_ok=True)

        shutil_ignore = shutil.ignore_patterns(*ignore_files)
        shutil.copytree(local_code_path, path, ignore=shutil_ignore, dirs_exist_ok=True)

        logger.debug(f"Saved code to {path}")

    def _save_pretrained(
        self,
        model: ModelWithHfSerializationMixin | VisionModelWithHfSerializationMixin,
        path,
        dict_config: dict,
        *,
        upload_to_hf: Union[bool, str, RepoRef] = False,
        save_reference_code: Optional[bool] = None,
        max_shard_size: int = DEFAULT_MAX_SHARD_SIZE,
        export_host_budget_bytes: int = DEFAULT_EXPORT_HOST_BUDGET_BYTES,
        max_concurrent_shards: int = MAX_CONCURRENT_HF_SHARDS,
        dtype: Optional[jnp.dtype] = None,
        field_dtype_overrides: Mapping[str, jnp.dtype] | None = None,
        save_extra_metadata: Optional[Callable[[str], None]] = None,
        **hf_upload_kwargs,
    ):
        logger.info(f"Saving HF-compatible checkpoint to {path}")

        save_reference_code_flag = self._resolve_save_reference_code(save_reference_code)

        if not _is_url_like(path):
            os.makedirs(path, exist_ok=True)

        hf_repo_ref: Optional[RepoRef] = None
        if upload_to_hf is True:
            if self.reference_checkpoint is None:
                raise ValueError("No reference checkpoint provided, so no repo name to upload to")
            upload_to_hf = self.reference_checkpoint

        if not isinstance(upload_to_hf, bool):
            repo_ref = _coerce_to_rr(upload_to_hf)
            if not repo_exists(repo_ref.model_name_or_path, repo_type="model"):
                api = HfApi()
                api.create_repo(repo_id=repo_ref.model_name_or_path, repo_type="model", exist_ok=True, private=True)
            hf_repo_ref = repo_ref

        if hf_repo_ref is None:
            logger.info(f"Saving checkpoint to {path}")
        else:
            logger.info(f"Uploading checkpoint to {hf_repo_ref} from {path}")

        overridden = sorted_field_dtypes(field_dtype_overrides)
        state_dict_shape = eqx.filter_eval_shape(_to_state_dict_with_dtype, model, dtype, None, overridden)

        shards, index = _shard_hf_checkpoint(state_dict_shape, max_shard_size, SAFE_TENSORS_MODEL)

        this_max_shard_size = max(
            sum(v.size * v.dtype.itemsize for v in shards[shard_name].values()) for shard_name in shards.keys()
        )
        logger.info(
            "Will save %d shards with max size %s", len(shards), humanfriendly.format_size(this_max_shard_size)
        )

        def _maybe_upload(
            local_dir: str,
            *,
            files: Optional[list[str]] = None,
            commit_message: Optional[str] = None,
            source_is_temp: bool,
        ):
            if hf_repo_ref is None:
                return

            upload_kwargs = hf_upload_kwargs.copy()
            if commit_message is not None and "commit_message" not in upload_kwargs:
                upload_kwargs["commit_message"] = commit_message

            if files is not None and len(files) == 0:
                return

            if files is None or source_is_temp:
                _upload_folder_from_process_zero(local_dir, hf_repo_ref, **upload_kwargs)
                return

            # if we're not sure source_is_temp, we have to be more careful to only upload the files we want

            repo_type = upload_kwargs.pop("repo_type", "model")
            token = upload_kwargs.pop("token", None)
            revision = upload_kwargs.pop("revision", hf_repo_ref.revision)
            create_pr = upload_kwargs.pop("create_pr", False)
            commit_message_arg = upload_kwargs.pop("commit_message", None) or commit_message

            for relative_path in files:
                file_path = os.path.join(local_dir, relative_path)
                huggingface_hub.upload_file(
                    path_or_fileobj=file_path,
                    path_in_repo=relative_path,
                    repo_id=hf_repo_ref.model_name_or_path,
                    repo_type=repo_type,
                    token=token,
                    revision=revision,
                    commit_message=commit_message_arg,
                    create_pr=create_pr,
                )

        def _list_relative_files(directory: str) -> set[str]:
            rel_files: set[str] = set()
            for root, _, filenames in os.walk(directory):
                for filename in filenames:
                    full_path = os.path.join(root, filename)
                    rel_files.add(os.path.relpath(full_path, directory))
            return rel_files

        def upload_shard(local_path: str, shard_name: str) -> None:
            _maybe_upload(
                local_path,
                files=[shard_name],
                commit_message=f"Upload shard {shard_name} from Levanter",
                source_is_temp=StoragePath(path).is_remote,
            )

        save_hf_shards(
            shards,
            lambda keys: _to_state_dict_with_dtype(model, dtype, keys, overridden),
            path,
            export_host_budget_bytes=export_host_budget_bytes,
            max_concurrent_shards=max_concurrent_shards,
            upload_to_hf=upload_shard,
        )

        if index is not None:
            logger.info(
                f"Saved a sharded checkpoint with {len(shards)} shards, max size {humanfriendly.format_size(this_max_shard_size)}"
            )

        def save_metadata() -> None:
            with temp_dir_before_upload(path, process_should_upload=True, sync_on_exit=False) as local_path:
                if path != local_path:
                    logger.info(f"Saving metadata to {path} via temp path {local_path}")

                os.makedirs(local_path, exist_ok=True)

                files_before = _list_relative_files(local_path)

                if save_reference_code_flag:
                    logger.info(f"Copying reference code from {self.reference_checkpoint}")
                    self._save_code_local(local_path)

                if save_extra_metadata is not None:
                    save_extra_metadata(local_path)

                with open(os.path.join(local_path, "config.json"), "w") as f:
                    json.dump(dict_config, f)

                if index is not None:
                    with open(os.path.join(local_path, SAFE_TENSORS_INDEX_NAME), "w") as f:
                        json.dump(index, f)

                files_after = _list_relative_files(local_path)
                new_files = sorted(files_after - files_before)

                _maybe_upload(
                    local_path,
                    files=new_files,
                    commit_message="Upload config and metadata from Levanter",
                    source_is_temp=path != local_path,
                )

        run_on_export_writer(save_metadata)

        logger.info(f"Finished saving HF-compatible checkpoint to {path}")


@dataclass_with_default_init(frozen=True)
class HfLmCheckpointConverter(HfCheckpointIO[MConfig]):
    """Convert language-model checkpoints, including vocabulary and tokenizer metadata."""

    tokenizer: Any = None
    """Tokenizer used to determine vocabulary size and exported with the model."""

    feature_extractor: Optional["FeatureExtractionMixin"] = None
    """Audio feature extractor optionally saved with speech recognition checkpoints."""

    def __init__(
        self,
        LevConfigClass: Type[MConfig],
        reference_checkpoint: Optional[Union[RepoRef, str]] = None,
        HfConfigClass: Optional[Union[str, Type]] = None,
        tokenizer: Optional[Any] = None,
        feature_extractor: Optional["FeatureExtractionMixin"] = None,
        config_overrides: Optional[dict] = None,
        trust_remote_code: bool = False,
        ignore_prefix: Optional[str] = None,
    ):
        # stupid python won't let you have a custom constructor with a frozen dataclass

        ref = _coerce_to_rr(reference_checkpoint) if reference_checkpoint is not None else None
        HfConfigClass = HfLmCheckpointConverter._infer_config_class(HfConfigClass, ref, trust_remote_code)
        tokenizer = self._infer_tokenizer(tokenizer, ref, trust_remote_code)

        self.__default_init__(  # type: ignore
            LevConfigClass=LevConfigClass,
            reference_checkpoint=ref,
            HfConfigClass=HfConfigClass,
            tokenizer=tokenizer,
            feature_extractor=feature_extractor,
            config_overrides=config_overrides,
            trust_remote_code=trust_remote_code,
            ignore_prefix=ignore_prefix,
        )

    @staticmethod
    def from_hf(
        model_name_or_path: Union[RepoRef, str],
        trust_remote_code: bool = False,
        tokenizer: Optional[Any] = None,
    ) -> "HfLmCheckpointConverter":
        ref = _coerce_to_rr(model_name_or_path)
        # Trigger LmConfig plugin discovery (imports every `levanter.models` module) before resolving
        # the HF config. Models with a custom HF config not built into transformers — e.g. snowball's
        # `grug_moe` — register it with `AutoConfig` at import time, so `AutoConfig.from_pretrained`
        # inside `_infer_config_class` needs those imports to have already run.
        LmConfig.get_known_choices()
        config_class = HfLmCheckpointConverter._infer_config_class(None, ref, trust_remote_code)
        # None infers the tokenizer from the checkpoint itself; a str/RepoRef loads it from that
        # source instead, for checkpoints that ship without tokenizer files.
        tokenizer = HfLmCheckpointConverter._infer_tokenizer(tokenizer, ref, trust_remote_code)

        # TODO: this is very hacky, we should add another registry or something
        # attempt to find the Levanter config class by checking the registry
        # TODO: hacky hacky
        for k, v in LmConfig.get_known_choices().items():
            if issubclass(v, HFCompatConfig):
                # `v` is typed as the abstract LmConfig base (registry value), whose __init__
                # requires max_seq_len; at runtime every registered choice is a concrete config
                # that supplies a default, so the no-arg construction is safe.
                instance = v()  # pyrefly: ignore[missing-argument]
                # Building a candidate converter loads that model's default reference tokenizer, and
                # some defaults are gated (e.g. gemma -> google/gemma-2b) so they 401 on nodes without
                # access. A candidate whose converter cannot even be built is not the target model, so
                # skip it rather than abort resolution of an unrelated model (e.g. grug_moe).
                try:
                    candidate_hf_config_name = instance.hf_checkpoint_converter().HfConfigClass.__name__
                except Exception:
                    logger.debug("Skipping %s during HF config resolution", v.__name__, exc_info=True)
                    continue
                if candidate_hf_config_name == config_class.__name__:
                    LevConfigClass = v
                    break
        else:
            raise ValueError(f"No Levanter config found for {config_class}")

        return HfLmCheckpointConverter(
            LevConfigClass=LevConfigClass,
            reference_checkpoint=ref,
            HfConfigClass=config_class,
            tokenizer=tokenizer,
            trust_remote_code=trust_remote_code,
        )

    def replaced(
        self,
        reference_checkpoint: Optional[Union[RepoRef, str]] = None,
        tokenizer: Optional[Union[str, PreTrainedTokenizerBase]] = None,
        feature_extractor: Optional["FeatureExtractionMixin"] = None,
        trust_remote_code: Optional[bool] = None,
    ) -> "HfLmCheckpointConverter":
        replacements: dict = {}
        if reference_checkpoint is not None:
            replacements["reference_checkpoint"] = reference_checkpoint
        if tokenizer is not None:
            replacements["tokenizer"] = tokenizer
        if feature_extractor is not None:
            replacements["feature_extractor"] = feature_extractor
        if trust_remote_code is not None:
            replacements["trust_remote_code"] = trust_remote_code

        return dataclasses.replace(self, **replacements)  # type: ignore

    def with_tokenizer_padded_to_match_model(
        self, ref: Optional[Union[str, RepoRef]] = None
    ) -> "HfLmCheckpointConverter":
        """
        Returns a new converter with the tokenizer padded to match the model's vocab size.

        This is useful when the model checkpoint has a larger vocab than the tokenizer
        (e.g., Qwen models pad their vocab to be divisible by 4 for TPU efficiency).
        Padding the tokenizer ensures the Vocab axis matches the model's embedding size.

        Args:
            ref: The reference checkpoint to get the model vocab size from.
                 If None, uses the converter's reference_checkpoint.

        Returns:
            A new HfLmCheckpointConverter with the tokenizer padded to match the model vocab.
        """
        hf_config = self.hf_config_from_hf_checkpoint(ref)
        model_vocab_size = hf_config.vocab_size
        tokenizer_vocab_size = len(self.tokenizer)

        if tokenizer_vocab_size >= model_vocab_size:
            logger.info(
                f"Tokenizer vocab size ({tokenizer_vocab_size}) >= model vocab size ({model_vocab_size}). "
                "No padding needed."
            )
            return self

        num_to_add = model_vocab_size - tokenizer_vocab_size
        logger.info(
            f"Padding tokenizer vocab from {tokenizer_vocab_size} to {model_vocab_size} "
            f"(adding {num_to_add} dummy tokens) to match model vocab size."
        )

        # Add dummy tokens to the tokenizer. MarinTokenizer is read-only,
        # so we convert to an HF tokenizer which supports add_tokens.
        dummy_tokens = [f"<|padding_{i}|>" for i in range(num_to_add)]
        tokenizer = self.tokenizer
        if isinstance(tokenizer, MarinTokenizer):
            tokenizer = tokenizer.as_hf_tokenizer()
        tokenizer.add_tokens(dummy_tokens)

        return dataclasses.replace(self, tokenizer=tokenizer)  # type: ignore

    def warn_if_tokenizer_mismatch(self, tokenizer) -> None:
        """Log a warning if ``tokenizer`` appears to differ from this converter's tokenizer.

        Used before initializing from an HF checkpoint so that a mismatched vocab is surfaced
        rather than silently producing garbage. Tokenizers without a ``vocab`` attribute are skipped.
        """
        if hasattr(tokenizer, "vocab") and tokenizer.vocab != self.tokenizer.vocab:
            logger.warning("The tokenizers appear to be different. You may want to check this.")

    @staticmethod
    def _infer_tokenizer(tokenizer, ref, trust_remote_code: bool = False) -> Any:
        if tokenizer is None:
            if ref is None:
                return None
            tokenizer = ref

        if isinstance(tokenizer, (str, RepoRef)):
            ref = _coerce_to_rr(tokenizer)
            path, rev = ref.model_name_or_path, ref.revision
            tokenizer = load_tokenizer(
                path,
                revision=rev,
                trust_remote_code=trust_remote_code,
            )
        return tokenizer

    @cached_property
    def Vocab(self) -> Axis:
        if self.tokenizer is None:
            raise ValueError("Cannot infer vocabulary size without a tokenizer")
        return Axis("vocab", len(self.tokenizer))

    def load_pretrained(
        self,
        model_cls: Type[LmHeadModel | ModelWithHfSerializationMixin],
        ref: Optional[Union[str, RepoRef]] = None,
        config: Optional[HFCompatConfig] = None,
        axis_mapping: Optional[ResourceMapping] = None,
        resize_vocab_to_match_tokenizer: bool = False,
        dtype: Optional[jnp.dtype] = None,
    ) -> ModelWithHfSerializationMixin:
        """
        Loads a levanter model from a huggingface checkpoint.

        Args:
            config: The config to use to load the model class
            ref: The reference to load from. If None, will use the reference_checkpoint
            axis_mapping: The axis mapping to use for sharding. If None, will use the context axis mapping
            resize_vocab_to_match_tokenizer: If True, resize the model's vocab to match the tokenizer's vocab size.
                Defaults to False because some models (e.g., Qwen) intentionally pad their embedding matrices
                beyond the tokenizer vocab size for hardware efficiency (e.g., divisibility by 4).
        """

        hf_config = self.hf_config_from_hf_checkpoint(ref)
        if config is None:
            config = self.config_from_hf_config(hf_config)

        model_cls = config.model_type

        # Vocab: first we have to resize the vocab as loaded from the checkpoint
        tokenizer_Vocab = self.Vocab
        Vocab = config.hf_checkpoint_vocab(hf_config, tokenizer_Vocab)

        def initialize():
            return model_cls.init(Vocab, config, key=PRNGKey(0))

        transform = None
        if Vocab.size != tokenizer_Vocab.size:
            logger.info(
                "Model vocab size (%d) does not match tokenizer vocab size (%d).",
                Vocab.size,
                tokenizer_Vocab.size,
            )
            if resize_vocab_to_match_tokenizer:
                logger.info("Resizing model vocabulary to %d tokens.", tokenizer_Vocab.size)

                def resize_vocab(model):
                    return model.resize_vocab(tokenizer_Vocab.size)

                transform = resize_vocab
            else:
                logger.info("Leaving model vocabulary unchanged.")

        return _load_pretrained_model(self, initialize, ref, axis_mapping, dtype, transform=transform)

    def _build_hf_config_dict(self, model: ModelWithHfSerializationMixin) -> dict:
        """Construct the Hugging Face config dictionary for the provided model."""
        config = model.config.to_hf_config(model.Vocab.size)
        tokenizer_dependent_config = {}
        if self.tokenizer:
            suppress_tokens = []
            if self.tokenizer.pad_token_id is not None:
                tokenizer_dependent_config["pad_token_id"] = self.tokenizer.pad_token_id
                suppress_tokens.append(self.tokenizer.pad_token_id)
            if self.tokenizer.eos_token_id is not None:
                tokenizer_dependent_config["eos_token_id"] = self.tokenizer.eos_token_id
                suppress_tokens.append(self.tokenizer.eos_token_id)
            if self.tokenizer.bos_token_id is not None:
                tokenizer_dependent_config["bos_token_id"] = self.tokenizer.bos_token_id
                tokenizer_dependent_config["decoder_start_token_id"] = self.tokenizer.bos_token_id
                suppress_tokens.append(self.tokenizer.bos_token_id)
            if len(suppress_tokens) > 0:
                tokenizer_dependent_config["begin_suppress_tokens"] = list(set(suppress_tokens))

        dict_config = self._merge_hf_config(
            config,
            fallback_architecture=_causal_lm_architecture_name(self.HfConfigClass),
            derived_config=tokenizer_dependent_config,
        )
        return _add_legacy_rope_keys(dict_config)

    def _load_reference_generation_config(self) -> GenerationConfigDict | None:
        if self.reference_checkpoint is None:
            return None
        repo, revision = self._get_ref(self.reference_checkpoint)
        if _is_url_like(repo) or os.path.isdir(repo):
            source = StoragePath(repo) / "generation_config.json"
            try:
                contents = source.read_bytes()
            except FileNotFoundError:
                return None
        else:
            try:
                source_path = hf_hub_download(repo_id=repo, filename="generation_config.json", revision=revision)
            except RemoteEntryNotFoundError:
                return None
            with open(source_path, "rb") as source_file:
                contents = source_file.read()
        config = json.loads(contents)
        if not isinstance(config, dict):
            raise ValueError(f"Reference generation config must be a JSON object: {self.reference_checkpoint}")
        return config

    def save_pretrained(
        self,
        model: ModelWithHfSerializationMixin,
        path,
        upload_to_hf: Union[bool, str, RepoRef] = False,
        save_reference_code: Optional[bool] = None,
        save_tokenizer: bool = True,
        max_shard_size: int = DEFAULT_MAX_SHARD_SIZE,
        export_host_budget_bytes: int = DEFAULT_EXPORT_HOST_BUDGET_BYTES,
        max_concurrent_shards: int = MAX_CONCURRENT_HF_SHARDS,
        save_feature_extractor: bool = False,
        dtype: Optional[jnp.dtype] = None,
        generation_config: Optional[GenerationConfigDict] = None,
        generation_config_defaults: Mapping[str, Any] | None = None,
        chat_template: Optional[str] = None,
        field_dtype_overrides: Mapping[str, jnp.dtype] | None = None,
        **hf_upload_kwargs,
    ):
        """
        Saves a Levanter model to a huggingface "pretrained model" checkpoint.

        If hf_repo is provided, this will upload the checkpoint to the huggingface hub, passing
        any additional kwargs to the huggingface_hub.upload_folder function. A new private model
        repository will be created in the huggingface hub if one does not exist already.

        :param path: the path to save the checkpoint to. path may be a GCS bucket path or other fsspec path,
        in which case the checkpoint will be uploaded to GCS after being written to a tmpdir
        :param model: the model to save
        :param hf_repo: if provided, the checkpoint will be uploaded to the huggingface hub. If True, will use
        the reference_checkpoint as the repo name
        :param hf_upload_kwargs: any additional kwargs to pass to huggingface_hub.upload_folder
        :param save_reference_code: if True, will save the reference code (from reference_checkpoint) to the checkpoint.
        This is useful when using custom architectures, as it will allow the model to be loaded without the custom
        architecture code being present (using trust_remote_code=True). "Code" here means anything not stored in LFS.
        If None, will save code for models that aren't in the HF repo.
        :param chat_template: if given, overrides the tokenizer's chat template in the exported checkpoint
        (written to both tokenizer_config.json and chat_template.jinja)
        :param export_host_budget_bytes: target for in-flight host arrays and safetensors serialization buffers.
            Each shard reserves twice its payload size; a shard larger than the target runs alone.
        :param max_concurrent_shards: maximum number of shard writers and uploads on process 0.
        All initialized JAX processes must call this with the same model and options.
        Shard and metadata writer failures propagate to every process through matched collectives.
        """

        def save_extra_metadata(local_path: str) -> None:
            if save_tokenizer and self.tokenizer is not None:
                _save_tokenizer_pretrained(self.tokenizer, local_path, chat_template=chat_template)
            if save_feature_extractor and self.feature_extractor is not None:
                self.feature_extractor.save_pretrained(local_path)
            preserved_generation_config = generation_config
            if preserved_generation_config is None:
                preserved_generation_config = self._load_reference_generation_config()
            if self.tokenizer is None:
                if preserved_generation_config is None:
                    logger.warning(
                        "No tokenizer or reference generation config; not writing %s", GENERATION_CONFIG_FILENAME
                    )
                else:
                    write_generation_config(local_path, preserved_generation_config)
            else:
                shipped_template = chat_template if chat_template is not None else self.tokenizer.chat_template
                completed = export_generation_config(
                    self.tokenizer,
                    chat_template=shipped_template,
                    explicit=preserved_generation_config,
                    sampling_defaults=generation_config_defaults,
                )
                logger.info("Writing %s: %s", GENERATION_CONFIG_FILENAME, completed)
                write_generation_config(local_path, completed)

        self._save_pretrained(
            model,
            path,
            self._build_hf_config_dict(model),
            upload_to_hf=upload_to_hf,
            save_reference_code=save_reference_code,
            max_shard_size=max_shard_size,
            export_host_budget_bytes=export_host_budget_bytes,
            max_concurrent_shards=max_concurrent_shards,
            dtype=dtype,
            field_dtype_overrides=field_dtype_overrides,
            save_extra_metadata=save_extra_metadata,
            **hf_upload_kwargs,
        )


@dataclass_with_default_init(frozen=True)
class HfVisionCheckpointConverter(HfCheckpointIO[VisionConfig]):
    """Convert standalone vision encoder checkpoints."""

    image_processor: Optional[BaseImageProcessor] = None

    def __init__(
        self,
        LevConfigClass: Type[VisionConfig],
        reference_checkpoint: Optional[Union[RepoRef, str]] = None,
        HfConfigClass: Optional[Union[str, Type]] = None,
        config_overrides: Optional[dict] = None,
        trust_remote_code: bool = False,
        ignore_prefix: Optional[str] = None,
        *,
        image_processor: Optional[BaseImageProcessor] = None,
    ):
        if image_processor is not None and not isinstance(image_processor, BaseImageProcessor):
            raise TypeError("image_processor must be a Hugging Face BaseImageProcessor")
        ref = _coerce_to_rr(reference_checkpoint) if reference_checkpoint is not None else None
        hf_class = self._infer_config_class(HfConfigClass, ref, trust_remote_code)
        self.__default_init__(  # type: ignore
            LevConfigClass=LevConfigClass,
            reference_checkpoint=ref,
            HfConfigClass=hf_class,
            config_overrides=config_overrides,
            trust_remote_code=trust_remote_code,
            ignore_prefix=ignore_prefix,
            image_processor=image_processor,
        )

    def load_pretrained(
        self,
        model_cls: Type[VisionModelWithHfSerializationMixin[VisionConfig]],
        ref: Optional[Union[str, RepoRef]] = None,
        config: Optional[VisionConfig] = None,
        axis_mapping: Optional[ResourceMapping] = None,
        dtype: Optional[jnp.dtype] = None,
    ) -> VisionModelWithHfSerializationMixin[VisionConfig]:
        """Load model weights and initialize non-persistent buffers."""
        if config is None:
            config = self.config_from_hf_checkpoint(ref)

        def initialize():
            return model_cls.init(config, key=PRNGKey(0))

        return _load_pretrained_model(self, initialize, ref, axis_mapping, dtype)

    def save_pretrained(
        self,
        model: VisionModelWithHfSerializationMixin[VisionConfig],
        path,
        upload_to_hf: Union[bool, str, RepoRef] = False,
        save_reference_code: Optional[bool] = None,
        max_shard_size: int = DEFAULT_MAX_SHARD_SIZE,
        export_host_budget_bytes: int = DEFAULT_EXPORT_HOST_BUDGET_BYTES,
        max_concurrent_shards: int = MAX_CONCURRENT_HF_SHARDS,
        dtype: Optional[jnp.dtype] = None,
        **hf_upload_kwargs,
    ) -> None:
        """Export weights and vision configuration in Hugging Face format."""
        config = self._merge_hf_config(model.config.to_hf_config())
        self._save_pretrained(
            model,
            path,
            config,
            upload_to_hf=upload_to_hf,
            save_reference_code=save_reference_code,
            max_shard_size=max_shard_size,
            export_host_budget_bytes=export_host_budget_bytes,
            max_concurrent_shards=max_concurrent_shards,
            dtype=dtype,
            save_extra_metadata=self.image_processor.save_pretrained if self.image_processor is not None else None,
            **hf_upload_kwargs,
        )


def _load_pretrained_model(converter, initialize, ref, axis_mapping, dtype, *, transform: Callable | None = None):
    state_dict = converter.load_state_dict(ref, dtype)
    prefix = converter.ignore_prefix
    if not prefix or not any(k.startswith(f"{prefix}.") for k in state_dict):
        prefix = None

    def restore(state_dict):
        # Initialize inside JIT so buffers omitted from the checkpoint retain their values.
        # XLA eliminates initialization of parameters replaced by checkpoint weights.
        model = from_torch_compatible_state_dict(initialize(), state_dict, prefix=prefix)
        if transform is not None:
            # The checkpoint vocabulary can be indivisible under the output axis mapping.
            model = transform(model)
        return haliax.shard_with_axis_mapping(model, axis_mapping)

    restore = haliax.named_jit(
        restore, axis_resources=axis_mapping, out_axis_resources=axis_mapping, donate_args=(True,)
    )
    return restore(state_dict)


def _is_url_like(path):
    return urllib.parse.urlparse(path).scheme != ""


def save_hf_checkpoint_callback(
    base_path,
    converter: HfLmCheckpointConverter,
    upload_to_hf: Union[bool, str, RepoRef] = False,
    save_dtype: Optional[jnp.dtype] = None,
    generation_config: Optional[GenerationConfigDict] = None,
    generation_config_defaults: Mapping[str, Any] | None = None,
    chat_template: Optional[str] = None,
    field_dtype_overrides: Mapping[str, jnp.dtype] | None = None,
    **hf_upload_kwargs,
):
    """
    If hf_repo is provided, this will upload the checkpoint to the huggingface hub, passing
    any additional kwargs to the huggingface_hub.upload_folder function.

    :param base_path: the base path to save the checkpoint to. `/step-<step>` will be appended to this. base_path
    may be a GCS bucket path, in which case the checkpoint will be uploaded to GCS after being written to a tmp
    :param upload_to_hf:
    :param chat_template: if given, overrides the tokenizer's chat template in the exported checkpoint
    (written to both tokenizer_config.json and chat_template.jinja)
    :param field_dtype_overrides: model attribute name to the dtype it is exported in, regardless of save_dtype
    :param hf_upload_kwargs:
    :return:
    """

    def cb(step: StepInfo):
        nonlocal hf_upload_kwargs
        if step.step == 0:
            return
        if upload_to_hf is not None and "commit_message" not in hf_upload_kwargs:
            my_upload_kwargs = hf_upload_kwargs.copy()
            my_upload_kwargs["commit_message"] = f"Upload for step {step.step} from Levanter"
        else:
            my_upload_kwargs = hf_upload_kwargs
        converter.save_pretrained(
            cast(ModelWithHfSerializationMixin, step.eval_model),
            os.path.join(base_path, f"step-{step.step}"),
            upload_to_hf=upload_to_hf,
            dtype=save_dtype,
            generation_config=generation_config,
            generation_config_defaults=generation_config_defaults,
            chat_template=chat_template,
            field_dtype_overrides=field_dtype_overrides,
            **my_upload_kwargs,
        )

    return cb


T = TypeVar("T")


def _hf_hub_retry(fn: Callable[[], T], *, action: str, max_attempts: int = 8, max_sleep_seconds: float = 60.0) -> T:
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
    for chained_exc in _exception_chain(exc):
        if isinstance(chained_exc, HfHubHTTPError):
            status_code = getattr(getattr(chained_exc, "response", None), "status_code", None)
            if status_code in {408, 429} or (status_code is not None and 500 <= status_code < 600):
                return True

        if isinstance(chained_exc, (requests.exceptions.Timeout, requests.exceptions.ConnectionError)):
            return True

        if isinstance(chained_exc, OSError) and _looks_like_wrapped_hf_rate_limit(chained_exc):
            return True

        if _looks_like_wrapped_gcs_transient(chained_exc):
            return True

    return False


def _exception_chain(exc: Exception) -> Iterator[BaseException]:
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _looks_like_wrapped_hf_rate_limit(exc: OSError) -> bool:
    message = str(exc)
    lower_message = message.lower()
    return "429" in message or "too many requests" in lower_message or "rate limit" in lower_message


def _looks_like_wrapped_gcs_transient(exc: BaseException) -> bool:
    message = str(exc)
    lower_message = message.lower()
    if isinstance(exc, TypeError) and "json object must be str, bytes or bytearray, not nonetype" in lower_message:
        return True

    if not isinstance(exc, OSError):
        return False

    if "gs://" not in message:
        return False

    return (
        "can't load tokenizer" in lower_message
        or "can't load the configuration" in lower_message
        or "failed to resolve" in lower_message
        or "timed out" in lower_message
    )


_TOKENIZER_ASSET_PATTERNS = (
    "added_tokens*",
    "chat_template*",
    "chat_templates/*",
    "config.json",
    "encoder.json",
    "merges*",
    "sentencepiece*",
    "source.spm",
    "special_tokens*",
    "spiece*",
    "target.spm",
    "tekken.json",
    "tokenizer*",
    "vocab*",
    "*.tiktoken",
)

_CONFIG_ASSET_PATTERNS = ("config.json",)


class _MissingFsspecAssetError(FileNotFoundError):
    pass


def _stage_fsspec_assets(
    model_name_or_path: str,
    local_dir: str,
    *,
    asset_patterns: tuple[str, ...],
    asset_kind: str,
    trust_remote_code: bool,
) -> None:
    source = StoragePath(model_name_or_path)
    filesystem, source_path = url_to_fs(model_name_or_path)
    copied = 0
    for directory, _, filenames in filesystem.walk(source_path, maxdepth=2, on_error="raise"):
        for filename in filenames:
            remote_file = posixpath.join(directory, filename)
            relative_path = posixpath.relpath(remote_file, source_path)
            if relative_path == ".." or relative_path.startswith("../") or posixpath.isabs(relative_path):
                raise ValueError(f"{asset_kind} asset escaped source directory: {remote_file}")

            is_selected_asset = any(
                fnmatch.fnmatch(filename, pattern) or fnmatch.fnmatch(relative_path, pattern)
                for pattern in asset_patterns
            )
            if not is_selected_asset and not (trust_remote_code and fnmatch.fnmatch(filename, "*.py")):
                continue

            local_path = os.path.join(local_dir, relative_path)
            os.makedirs(os.path.dirname(local_path), exist_ok=True)
            if not fetch_file_atomic(str(source / relative_path), local_path):
                raise _MissingFsspecAssetError(
                    f"{asset_kind} asset disappeared while staging: {source / relative_path}"
                )
            copied += 1

    if copied == 0:
        raise _MissingFsspecAssetError(f"No {asset_kind} assets found under {model_name_or_path}")


def _stage_fsspec_tokenizer(model_name_or_path: str, local_dir: str, *, trust_remote_code: bool) -> None:
    _stage_fsspec_assets(
        model_name_or_path,
        local_dir,
        asset_patterns=_TOKENIZER_ASSET_PATTERNS,
        asset_kind="tokenizer",
        trust_remote_code=trust_remote_code,
    )


def _stage_fsspec_assets_with_retry(
    model_name_or_path: str,
    local_dir: str,
    *,
    asset_patterns: tuple[str, ...],
    asset_kind: str,
    trust_remote_code: bool,
    max_attempts: int = 4,
) -> None:
    for attempt in range(1, max_attempts + 1):
        try:
            _stage_fsspec_assets(
                model_name_or_path,
                local_dir,
                asset_patterns=asset_patterns,
                asset_kind=asset_kind,
                trust_remote_code=trust_remote_code,
            )
            return
        except (_MissingFsspecAssetError, ValueError):
            raise
        except Exception as exc:
            if attempt >= max_attempts:
                raise
            sleep_seconds = min(8.0, 2.0**attempt) * (0.5 + random.random())
            logger.warning(
                "Failed to stage %s assets from %s. Retrying in %.1fs (%d/%d). Error: %s",
                asset_kind,
                model_name_or_path,
                sleep_seconds,
                attempt,
                max_attempts,
                exc,
            )
            time.sleep(sleep_seconds)


def _stage_fsspec_tokenizer_with_retry(
    model_name_or_path: str,
    local_dir: str,
    *,
    trust_remote_code: bool,
) -> None:
    _stage_fsspec_assets_with_retry(
        model_name_or_path,
        local_dir,
        asset_patterns=_TOKENIZER_ASSET_PATTERNS,
        asset_kind="tokenizer",
        trust_remote_code=trust_remote_code,
    )


def _stage_fsspec_config_with_retry(
    model_name_or_path: str,
    local_dir: str,
    *,
    trust_remote_code: bool,
) -> None:
    _stage_fsspec_assets_with_retry(
        model_name_or_path,
        local_dir,
        asset_patterns=_CONFIG_ASSET_PATTERNS,
        asset_kind="configuration",
        trust_remote_code=trust_remote_code,
    )
    if not os.path.isfile(os.path.join(local_dir, "config.json")):
        raise _MissingFsspecAssetError(f"No root config.json staged from {model_name_or_path}")


def _load_fsspec_tokenizer(
    model_name_or_path: str,
    local_dir: str,
    *,
    trust_remote_code: bool,
) -> HfTokenizer:
    _stage_fsspec_tokenizer_with_retry(
        model_name_or_path,
        local_dir,
        trust_remote_code=trust_remote_code,
    )
    return _load_tokenizer_files(local_dir, trust_remote_code=trust_remote_code, local_files_only=True)


def _load_hf_config(
    model_name_or_path: str,
    *,
    revision: str | None,
    trust_remote_code: bool,
    config_class: Type[HfConfig] | None = None,
) -> HfConfig:
    def load(local_or_remote_path: str, *, local_files_only: bool) -> HfConfig:
        if config_class is None:
            return cast(
                HfConfig,
                AutoConfig.from_pretrained(
                    local_or_remote_path,
                    revision=None if local_files_only else revision,
                    local_files_only=local_files_only,
                    trust_remote_code=trust_remote_code,
                ),
            )
        return cast(
            HfConfig,
            config_class.from_pretrained(
                local_or_remote_path,
                revision=None if local_files_only else revision,
                local_files_only=local_files_only,
            ),
        )

    if _is_url_like(model_name_or_path):
        if revision is not None:
            raise ValueError("Revisions not supported for explicit URLs")
        with tempfile.TemporaryDirectory() as local_dir:
            _stage_fsspec_config_with_retry(
                model_name_or_path,
                local_dir,
                trust_remote_code=trust_remote_code and config_class is None,
            )
            return load(local_dir, local_files_only=True)

    with _patch_hf_hub_download():
        return load(model_name_or_path, local_files_only=False)


def load_tokenizer(model_name_or_path, revision=None, local_cache_dir=None, trust_remote_code=True) -> HfTokenizer:
    """Like AutoTokenizer.from_pretrained, but works with gs:// paths or anything on fsspec."""
    if _is_url_like(model_name_or_path):
        if revision is not None:
            logger.warning("Ignoring revision=%r for immutable fsspec tokenizer URL %s", revision, model_name_or_path)
        if local_cache_dir is not None:
            os.makedirs(local_cache_dir, exist_ok=True)
            cache_key = hashlib.sha256(model_name_or_path.encode()).hexdigest()
            local_dir = os.path.join(local_cache_dir, "fsspec-tokenizers", cache_key)
            os.makedirs(local_dir, exist_ok=True)
            return _load_fsspec_tokenizer(
                model_name_or_path,
                local_dir,
                trust_remote_code=trust_remote_code,
            )

        with tempfile.TemporaryDirectory() as local_dir:
            return _load_fsspec_tokenizer(
                model_name_or_path,
                local_dir,
                trust_remote_code=trust_remote_code,
            )

    return _load_tokenizer_files(
        model_name_or_path, revision=revision, local_cache_dir=local_cache_dir, trust_remote_code=trust_remote_code
    )


def _load_tokenizer_files(
    model_name_or_path: str,
    *,
    trust_remote_code: bool,
    revision: str | None = None,
    local_cache_dir: str | None = None,
    local_files_only: bool = False,
) -> HfTokenizer:
    with _patch_hf_hub_download():
        tokenizer_config = _hf_hub_retry(
            lambda: get_tokenizer_config(
                model_name_or_path, revision=revision, cache_dir=local_cache_dir, local_files_only=local_files_only
            ),
            action=f"read tokenizer config for {model_name_or_path!r}",
        )
        # AutoTokenizer parses the model config first, which can fail for models with a usable generic tokenizer.
        tokenizer_class = (
            TokenizersBackend
            if tokenizer_config.get("tokenizer_class") == _TRANSFORMERS_V5_FAST_TOKENIZER_CLASS
            and "auto_map" not in tokenizer_config
            else AutoTokenizer
        )
        return cast(
            HfTokenizer,
            _hf_hub_retry(
                lambda: tokenizer_class.from_pretrained(
                    model_name_or_path,
                    revision=revision,
                    cache_dir=local_cache_dir,
                    trust_remote_code=trust_remote_code,
                    local_files_only=local_files_only,
                ),
                action=f"load tokenizer {model_name_or_path!r}",
            ),
        )


def load_processor(
    model_name_or_path, revision=None, local_cache_dir=None, trust_remote_code=True
) -> "ProcessorMixin":
    """Like AutoProcessor.from_pretrained, but works with gs:// paths or anything on fsspec"""
    with _patch_hf_hub_download():
        # AutoProcessor.from_pretrained is stubbed with a broad union return; the runtime value is a ProcessorMixin.
        return cast(
            "ProcessorMixin",
            _hf_hub_retry(
                lambda: AutoProcessor.from_pretrained(
                    model_name_or_path,
                    revision=revision,
                    cache_dir=local_cache_dir,
                    trust_remote_code=trust_remote_code,
                ),
                action=f"load processor {model_name_or_path!r}",
            ),
        )


_sync_count = 0


def upload_to_hub(local_path: str, repo_ref: Union[str, RepoRef], **hf_upload_kwargs):
    ref = _coerce_to_rr(repo_ref)
    _upload_folder_from_process_zero(local_path, ref, **hf_upload_kwargs)
    if jax.process_index() != 0:
        logger.info(f"Finished waiting for rank 0 to upload checkpoint to {ref.model_name_or_path}")

    global _sync_count
    sync_global_devices(f"upload? {ref.model_name_or_path}{ref.revision} {_sync_count}")
    _sync_count += 1


def _upload_folder_from_process_zero(local_path: str, ref: RepoRef, **hf_upload_kwargs) -> None:
    """Upload a folder from process 0 without a multi-host collective, so export writer threads can call it."""
    if jax.process_index() != 0:
        return
    logger.info(f"Uploading HF-compatible checkpoint to {ref.model_name_or_path}")
    huggingface_hub.upload_folder(
        folder_path=local_path, repo_id=(ref.model_name_or_path), revision=(ref.revision), **hf_upload_kwargs
    )
    logger.info(f"Finished uploading HF-compatible checkpoint to {ref.model_name_or_path}")


def _convert_to_jnp(v, dtype):
    import torch  # noqa: PLC0415  # optional dep: torch

    # we'd rather not convert to float32 to conserve memory, so we convert direct to jax.numpy
    with use_cpu_device():
        if v is None:
            return None
        elif v.dtype == torch.bfloat16:
            arr = jax.numpy.array(v.cpu().view(torch.float16).numpy()).view(jax.numpy.bfloat16)
        else:
            arr = jax.numpy.array(v.cpu().numpy())

        if dtype is not None:
            arr = arr.astype(dtype)

        return arr


# copied/adapted from HF Transformers
# Apache 2.0 License


def _shard_hf_checkpoint(
    state_dict: dict[str, Array | ShapeDtypeStruct],
    max_shard_size: int = DEFAULT_MAX_SHARD_SIZE,
    weights_name: str = SAFE_TENSORS_MODEL,
) -> tuple[dict[str, dict[str, Array | ShapeDtypeStruct]], dict | None]:
    """
    Splits a model state dictionary in sub-checkpoints so that the final size of each sub-checkpoint does not exceed a
    given size.

    The sub-checkpoints are determined by iterating through the `state_dict` in the order of its keys, so there is no
    optimization made to make each sub-checkpoint as close as possible to the maximum size passed. For example, if the
    limit is 10GB and we have weights of sizes [6GB, 6GB, 2GB, 6GB, 2GB, 2GB] they will get sharded as [6GB], [6+2GB],
    [6+2+2GB] and not [6+2+2GB], [6+2GB], [6GB].

    <Tip warning={true}>

    If one of the model's weight is bigger than `max_shard_size`, it will end up in its own sub-checkpoint which will
    have a size greater than `max_shard_size`.

    </Tip>

    Args:
        state_dict (`dict[str, Array]`): The state dictionary of a model to save.
        max_shard_size (`int`):
            The maximum size of each sub-checkpoint.
        weights_name (`str`, *optional*, defaults to `"pytorch_model.bin"`):
            The name of the model save file.

    Returns:
        A tuple comprising the sharded state dictionaries and the index. The index is a dictionary with two keys:
        - `"metadata"`: a dictionary containing the total size of the model and the number of shards.
        - `"weight_map"`: a dictionary mapping each weight to the sub-checkpoint it is saved in.

        The index may be None if there is only one shard.
    """
    sharded_state_dicts: list[dict[str, Array | ShapeDtypeStruct]] = [{}]
    last_block_size = 0
    total_size = 0

    for key, weight in state_dict.items():
        weight_size = weight.size * weight.dtype.itemsize

        # If this weight is going to tip up over the maximal size, we split, but only if we have put at least one
        # weight in the current shard.
        if last_block_size + weight_size > max_shard_size and len(sharded_state_dicts[-1]) > 0:
            sharded_state_dicts.append({})
            last_block_size = 0

        sharded_state_dicts[-1][key] = weight
        last_block_size += weight_size
        total_size += weight_size

    # If we only have one shard, we return it
    if len(sharded_state_dicts) == 1:
        return {weights_name: sharded_state_dicts[0]}, None

    # Otherwise, let's build the index
    weight_map = {}
    shards: dict[str, dict[str, Array | ShapeDtypeStruct]] = {}
    for idx, shard in enumerate(sharded_state_dicts):
        # NOTE(dlwh): this is how it is in the HF code. it hurts me
        shard_file = weights_name.replace(".bin", f"-{idx + 1:05d}-of-{len(sharded_state_dicts):05d}.bin")
        shard_file = shard_file.replace(
            ".safetensors", f"-{idx + 1:05d}-of-{len(sharded_state_dicts):05d}.safetensors"
        )
        shards[shard_file] = shard
        for key in shard.keys():
            weight_map[key] = shard_file

    # Add the metadata
    metadata = {"total_size": total_size}
    index = {"metadata": metadata, "weight_map": weight_map}
    return shards, index


def _shard_best_effort(array_or_slice, dtype) -> jax.Array:
    # get_shape is for safetensors, shape is for numpy arrays
    # (there's no exported type for the safetensors array, so we just duck type)
    if hasattr(array_or_slice, "get_shape"):
        shape = array_or_slice.get_shape()
    else:
        shape = array_or_slice.shape

    sharding = best_effort_sharding(shape)

    def get_slice(indices):
        arr = array_or_slice[indices]
        if dtype is not None:
            arr = arr.astype(dtype)

        return arr

    return jax.make_array_from_callback(tuple(shape), sharding, get_slice)


@contextlib.contextmanager
def _patch_hf_hub_download():
    """
    Temporarily monkeypatch `hf_hub_download` to handle fsspec URLs, ensuring the temporary directory
    persists for the lifetime of the context manager.
    """
    original_hf_hub_download = transformers.utils.hub.hf_hub_download

    # Create a temporary directory that persists through the context manager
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

            if repo_id and filename and _is_url_like(repo_id):
                remote_path = StoragePath(repo_id) / filename
                repo_digest = hashlib.sha256(f"{repo_type}:{repo_id}".encode()).hexdigest()
                local_path = os.path.join(
                    cache_dir, f"{repo_type}s--url-{repo_digest}", "snapshots", revision, filename
                )
                os.makedirs(os.path.dirname(local_path), exist_ok=True)

                if not fetch_file_atomic(str(remote_path), local_path):
                    raise EntryNotFoundError(f"File {remote_path} not found")
                return local_path

            # Fallback to the original implementation
            return original_hf_hub_download(*args, **kwargs)

        # Monkeypatch hf_hub_download
        transformers.utils.hub.hf_hub_download = custom_hf_hub_download

        # we also need to monkeypatch huggingface_hub/utils/_validators.py:106 validate_repo_id
        # to allow fsspec paths
        original_validate_repo_id = huggingface_hub.utils._validators.validate_repo_id

        def custom_validate_repo_id(repo_id):
            if _is_url_like(repo_id):
                return
            return original_validate_repo_id(repo_id)

        huggingface_hub.utils._validators.validate_repo_id = custom_validate_repo_id

        # transformers calls  model_info in _patch_mistral_regex to check if model is a base Mistral model
        original_model_info = huggingface_hub.hf_api.model_info

        def custom_model_info(repo_id, *args, **kwargs) -> ModelInfo:
            if _is_url_like(repo_id):
                # `tags=None` makes is_base_mistral return False, skipping the problematic code path
                return ModelInfo(id="monkeypatched", tags=None)
            return original_model_info(repo_id, *args, **kwargs)

        huggingface_hub.hf_api.model_info = custom_model_info

        try:
            yield custom_hf_hub_download
        finally:
            # Restore the original implementation
            transformers.utils.hub.hf_hub_download = original_hf_hub_download
            huggingface_hub.utils._validators.validate_repo_id = original_validate_repo_id
            huggingface_hub.hf_api.model_info = original_model_info
