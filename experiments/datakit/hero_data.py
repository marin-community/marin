# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resolve the hero pretraining data stages by source name.

Every Datakit stage writes to a content-addressed path, so reading one back
normally means knowing which artifact version, tokenizer pin and upstream hash
produced it. This module holds that knowledge in one place: callers name a
source and a stage, and get a fixed reference to the data.

Most accessors return a step that points at data which already exists and
refuses to execute. Pass one to :func:`marin.execution.artifact.read_artifact`,
or use it as a dependency of a step you do intend to run::

    from experiments.datakit import hero_data
    from marin.execution.artifact import read_artifact
    from marin.processing.tokenize.attributes import TokenizedAttrData

    step = hero_data.tokenized("stack-v3", hero_data.NEMOTRON_TOKENIZER)
    data = read_artifact(step.output_path, TokenizedAttrData)

:func:`normalized` and :func:`minhash` follow current code, so they track main
as the registry moves. :func:`tokenized` pins the artifact version instead,
because the tokenize hash includes one and it has changed under the runs that
produced this data: each tokenizer was applied to the whole registry in a single
fleet run, and each of those runs wrote a different version. The dedup stages,
domain cluster assignment and decontamination are pinned to specific runs
outright, as are the three leaves whose producers ran from branches:
:func:`harrier`, :func:`fusion_scores` and :func:`content_type`. Those and
:func:`decontaminated` read fixed source-to-path maps from JSON files beside this
module; decontamination has its own because the marking rule is still under
review and every mark hangs off two shared upstream steps. :func:`quality` is the
bucket step over the pinned scores and types, so its path recomputes from that
step's identity.

Two penfever sources keep every stage at the run the corpus was built from,
recorded in :data:`_PINNED_SOURCE_LEAVES`: their recreated Hub repositories no
longer carry the document ids the pinned scores and embeddings were built from,
so a fresh normalize cannot feed the bucket step until they are rescored.

All paths resolve against ``MARIN_PREFIX``. CoreWeave Datakit has one storage
root, ``s3://marin-us-east-02a/marin``; use it regardless of worker placement.
"""

import contextlib
import json
import os
import pathlib
from collections.abc import Iterator
from dataclasses import dataclass, replace
from functools import cache
from typing import NoReturn

from levanter.tokenizers import TokenizerBackend
from marin.datakit.download.penfever_rollouts import penfever_rollouts_normalize_steps
from marin.datakit.sources import all_sources
from marin.execution.step_spec import StepSpec
from marin.processing.tokenize.attributes import tokenize_attributes_step

from experiments.datakit.cluster.domain.v0.assign import assign_hash_attrs
from experiments.datakit.cluster.quality.fast_transformer.bucket import quality_step
from experiments.datakit.cluster.quality.fast_transformer.quality_model import ContentTypePin, QualityPin
from experiments.datakit.reference_pipeline import select_sources, zephyr_datakit_steps

_MARIN_PREFIX_ENV = "MARIN_PREFIX"


@cache
def manifest_path() -> pathlib.Path:
    """Return the path to the generated Hero Data manifest."""
    return pathlib.Path(__file__).with_name("hero_data_paths.json")


# Stages pinned by a source-to-path map: the leaves were written from branches, so
# their hashes do not recompute from current code. Paths are relative to the prefix.
_PINNED_MAP_FILES = {
    "harrier": "hero_data_emb_paths.json",
    "fusion_scores": "hero_data_fusion_score_paths.json",
    "content_type": "hero_data_content_type_paths.json",
    "decontam": "hero_data_decontam_paths.json",
}


def pinned_map_path(stage: str) -> pathlib.Path:
    """Return the path to ``stage``'s source-to-path map."""
    return pathlib.Path(__file__).with_name(_PINNED_MAP_FILES[stage])


@cache
def pinned_map(stage: str) -> dict[str, str]:
    """Load ``stage``'s source-to-path map."""
    return json.loads(pinned_map_path(stage).read_text())


# The manifest records paths relative to the sole CoreWeave Datakit root.
# Regeneration pins this prefix because some step hashes include resolved paths.
MANIFEST_PREFIX = "s3://marin-us-east-02a/marin"


@dataclass(frozen=True)
class TokenizerPin:
    """A tokenizer identity, and the artifact version its fleet run wrote."""

    name: str
    """HuggingFace tokenizer name."""

    revision: str
    """Immutable HF commit. Hashed into the tokenize step."""

    @property
    def pinned_name(self) -> str:
        """``<name>@<revision>``, the form ``load_tokenizer`` resolves to that commit."""
        return f"{self.name}@{self.revision}"

    artifact_version: int
    """``TOKENIZED_ATTR_DATA_VERSION`` as of that run. Part of the tokenize hash."""


MARIN_TOKENIZER = TokenizerPin("marin-community/marin-tokenizer", "a5ca45f2feb6c959bd87b81689aa7279b5bdcaa2", 2)
NEMOTRON_TOKENIZER = TokenizerPin(
    "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16", "624ba927cfbef0427354998700de3d51173c8c04", 3
)

# The Focus Crawl was normalized (#8111) and tokenized after both fleet runs, by
# which point #8100 had bumped TOKENIZED_ATTR_DATA_VERSION to 4. Its outputs sit at
# the current version, under either tokenizer.
#
# The penfever-traces license repin moved the normalize hash of every penfever
# source, so each one was normalized, tokenized under both tokenizers, minhashed
# and bucketed again after both fleet runs, at version 4. Two of them keep the
# pre-repin leaves instead; see below.
_RETOKENIZED_ARTIFACT_VERSION = 4
_ARTIFACT_VERSION_OVERRIDES = {
    "common-crawl-focus-2026-22": _RETOKENIZED_ARTIFACT_VERSION,
    **{name: _RETOKENIZED_ARTIFACT_VERSION for name in penfever_rollouts_normalize_steps()},
}

# Hero leaves that stay at the pre-repin run. These two sources were repinned for
# their license, but their new data no longer carries the document ids the pinned
# fusion scores and Harrier embeddings were built from -- one changed its text with
# the same 7,396 documents, the other grew from 102 to 4,874 documents -- so
# re-deriving their stages would need a full GPU rescore first.
_PINNED_SOURCE_LEAVES = {
    "penfever-traces/minimax-m27-131k/llm-verifier-freelancer": {
        "normalized": "normalized/penfever-traces/minimax-m27-131k/llm-verifier-freelancer_8f3e0e19",
        "minhash": "datakit/minhash/penfever-traces/minimax-m27-131k/llm-verifier-freelancer_32f635c8",
        "tokenize.marin": "datakit/tokenize/penfever-traces/minimax-m27-131k/llm-verifier-freelancer_6e65b2bf",
        "tokenize.nemotron": "datakit/tokenize/penfever-traces/minimax-m27-131k/llm-verifier-freelancer_496c2711",
        "quality": "datakit/quality/penfever-traces/minimax-m27-131k/llm-verifier-freelancer_456e5138",
    },
    "penfever-traces/qwen35-122b-131k-opencode/exp_rpt_multifile": {
        "normalized": "normalized/penfever-traces/qwen35-122b-131k-opencode/exp_rpt_multifile_707a9700",
        "minhash": "datakit/minhash/penfever-traces/qwen35-122b-131k-opencode/exp_rpt_multifile_c8a33f18",
        "tokenize.marin": "datakit/tokenize/penfever-traces/qwen35-122b-131k-opencode/exp_rpt_multifile_e15d97fa",
        "tokenize.nemotron": "datakit/tokenize/penfever-traces/qwen35-122b-131k-opencode/exp_rpt_multifile_30fd57ef",
        "quality": "datakit/quality/penfever-traces/qwen35-122b-131k-opencode/exp_rpt_multifile_abc94ca9",
    },
}

DOMAIN_CLUSTER_ASSIGNMENT_PATH = "datakit/cluster/domain/v1/harrier-all-sources-10m/train_fe81b456"

# The knobs the assign stage hashes. The pinned model ships one coarse view,
# so widening ``K_VIEWS`` asks for a lookup that does not exist.
DOMAIN_ASSIGN_K_TRAIN = 5000
DOMAIN_ASSIGN_K_VIEWS = (40,)
DOMAIN_ASSIGN_BATCH_SIZE = 4096

# Pinned dedup runs. Both cover all 292 registered sources, and both key the
# focus crawl under its pre-#8111 extraction, so their attributes do not join
# against today's normalize for that one source. Exported because consumers
# also hash the run id into their own steps.
EXACT_DUPS_ID = "global_exact_dedup_af4c6c3e"
FUZZY_DUPS_ID = "dedup_709f5997"
# Verification against materialized clusters at 0.75 containment on word 3-grams.
# The artifact has the current normalized source keys for all 292 sources.
VERIFIED_FUZZY_DUPS_PATH = "datakit/verify_fuzzy_dups_v11_c075"


# The fusion quality scorer: the Nemotron tokenize leaf's ids plus the Harrier
# document embedding. ``model_path`` holds the folded checkpoint, its remap and meta,
# and the per-type calibration; the digests are what a step checks before it writes
# under a path naming this pin. The tokenizer is the corpus tokenizer whose ids the
# scorer reads -- its vocabulary is shared with the Nemotron-Flash-1B tokenizer the
# checkpoint was trained on.
# TODO: train the next quality scorer on the Marin (Llama 3) tokenizer. The hero
# corpus is tokenized under it for training anyway, so a scorer that reads those ids
# would score from the tokenize leaves that already exist instead of needing a
# second tokenization of the corpus. This pin stays on Nemotron because it
# identifies the model behind the registered hero scores.
NEMOTRON_88K = QualityPin(
    name="nemotron88k_v1",
    model_path="datakit/models/quality/nemotron_88k",
    model_sha256="453745d4e06854eb8b9545f3014a8c5b59ad3a3072a18d1e26e0b916ca393196",
    calibration_sha256="b89b7b782e606394fd341e7705d438521e96fcb553f769c6c1dd520331da5758",
    tokenizer=NEMOTRON_TOKENIZER.pinned_name,
)


DOMAIN_MLP_V1 = ContentTypePin(
    name="domain_mlp_v1",
    model_path="datakit/models/content_type/domain_mlp_v1/domain_mlp.npz",
    model_sha256="e9221ce6156928fbc967a3368be6ad9b58e6804fb99860dcfe2038ccf833c0df",
    labels=("prose", "code", "math", "multilingual", "structured", "agentic", "other"),
)


def _refuse_to_run(output_path: str) -> NoReturn:
    """Fail loudly: these steps describe data that already exists."""
    raise AssertionError(
        f"hero_data steps point at existing data and must never execute. "
        f"Something asked to produce {output_path}, which would overwrite it."
    )


def _frozen_step(name: str, path: str) -> StepSpec:
    """A step pinned to a relative ``path`` that raises if a runner executes it.

    ``hash_id`` ignores ``override_output_path``, and a dependent's cache key is
    built from its deps' ``name_with_hash``. Carrying the pin in ``hash_attrs``
    is what makes repointing one of these invalidate the steps that consumed it.
    """
    return StepSpec(name=name, override_output_path=path, hash_attrs={"path": path}, fn=_refuse_to_run)


def _read_only(step: StepSpec) -> StepSpec:
    """The same step, stripped of its ability to run.

    Keeps the original identity, so ``output_path`` still resolves
    ``marin_prefix()`` lazily the way the pipeline does.
    """
    return replace(step, fn=_refuse_to_run)


def _pinned_leaf(source: str, stage: str, step: StepSpec) -> StepSpec:
    """``step``, or this source's recorded pre-repin leaf for ``stage``."""
    path = _PINNED_SOURCE_LEAVES.get(source, {}).get(stage)
    return step if path is None else _frozen_step(f"hero/{stage}/{source}", path)


def pinned_leaf_sources() -> list[str]:
    """Sources whose hero leaves are held at the run the corpus was built from."""
    return sorted(_PINNED_SOURCE_LEAVES)


def source_names() -> list[str]:
    """Every registered Datakit source name, sorted."""
    return sorted(all_sources())


def _normalize_step(source: str) -> StepSpec:
    return select_sources([source])[source]


def normalized(source: str) -> StepSpec:
    """Return the normalized dataset for ``source``, as current code resolves it.

    Sources in :data:`_PINNED_SOURCE_LEAVES` resolve to the run the corpus was built
    from instead of a fresh normalize.
    """
    return _read_only(_pinned_leaf(source, "normalized", _normalize_step(source)))


def tokenize_step_for(source: str, tokenizer: TokenizerPin) -> StepSpec:
    """Return the runnable tokenize step for ``source`` under ``tokenizer``.

    This is the step as current code builds it, at the current artifact version;
    :func:`tokenized` registers the leaves the fleet runs wrote, which sit at the
    version of their run. The score stage depends on this one, so a source whose
    leaf under ``tokenizer`` is gone is tokenized again before it is scored.
    """
    return tokenize_attributes_step(
        name=f"datakit/tokenize/{source}",
        train_normalize=_pinned_leaf(source, "normalized", _normalize_step(source)),
        tokenizer=tokenizer.name,
        tokenizer_backend=TokenizerBackend.HF,
        tokenizer_revision=tokenizer.revision,
    )


def tokenized(source: str, tokenizer: TokenizerPin = NEMOTRON_TOKENIZER) -> StepSpec:
    """Return the tokenized attributes for ``source`` under ``tokenizer``."""
    step = tokenize_step_for(source, tokenizer)
    version = _ARTIFACT_VERSION_OVERRIDES.get(source, tokenizer.artifact_version)
    step = replace(step, hash_attrs={**step.hash_attrs, "artifact_version": version})
    stage = {MARIN_TOKENIZER: "tokenize.marin", NEMOTRON_TOKENIZER: "tokenize.nemotron"}.get(tokenizer)
    return _read_only(step if stage is None else _pinned_leaf(source, stage, step))


def minhash(source: str) -> StepSpec:
    """Return the MinHash signatures for ``source``, keyed off its normalized output."""
    steps = zephyr_datakit_steps({source: _normalize_step(source)})
    return _read_only(_pinned_leaf(source, "minhash", steps.minhash[source]))


def fusion_scores(source: str, quality_model: QualityPin = NEMOTRON_88K) -> StepSpec:
    """Return the pinned fusion scores for ``source``: one raw score per document.

    Written by the :data:`NEMOTRON_88K` run of August 14, 2026 over all 292 sources
    from the Nemotron tokenization and the Harrier embeddings; the tokenization it
    read has since been deleted, so the leaves are pinned by path. The producer of
    record is :func:`score_fusion.fusion_score_step` over
    :func:`tokenize_step_for` under :data:`NEMOTRON_TOKENIZER`; a rerun tokenizes
    the source again, lands at that step's own identity and repoints this map.
    """
    if quality_model.model_sha256 != NEMOTRON_88K.model_sha256:
        raise ValueError(
            f"the pinned fusion scores were written by {NEMOTRON_88K.name}; score the corpus under "
            f"{quality_model.name} with run.py --stage score before bucketing it"
        )
    return _frozen_step(f"hero/fusion_scores/{source}", pinned_map("fusion_scores")[source])


def content_type(source: str) -> StepSpec:
    """Return the pinned predicted content types for ``source``.

    One row per document from the ``domain_mlp_v1`` classifier over the Harrier
    embeddings, written beside the fusion scores in their row order. The calibration
    in :data:`NEMOTRON_88K` carries one curve per predicted type, which is what
    :func:`quality` applies.
    """
    return _frozen_step(f"hero/content_type/{source}", pinned_map("content_type")[source])


def quality_step_for(source: str, quality_model: QualityPin = NEMOTRON_88K) -> StepSpec:
    """Return the runnable bucket step whose identity :func:`quality` registers.

    The fleet driver runs this one; everything else reads :func:`quality`.
    """
    return quality_step(
        name=f"datakit/quality/{source}",
        source=source,
        normalized=_normalize_step(source),
        scores=fusion_scores(source, quality_model),
        content_type=content_type(source),
        quality_model=quality_model,
    )


def quality(source: str, quality_model: QualityPin = NEMOTRON_88K) -> StepSpec:
    """Return the store-ready quality dataset for ``source``.

    The bucket step over :func:`fusion_scores` and :func:`content_type`: one row per
    normalized document, in the normalized order, with ``raw_score``, the per-type
    calibrated ``score`` and ``quality_bucket``. Its identity is the step's own, so
    a refit calibration or a repointed input moves the path, except for the sources
    in :data:`_PINNED_SOURCE_LEAVES`, whose leaves stay at the run the corpus was
    built from.
    """
    step = quality_step_for(source, quality_model)
    return _read_only(step if quality_model != NEMOTRON_88K else _pinned_leaf(source, "quality", step))


def decontaminated(source: str) -> StepSpec:
    """Return the pinned decontamination attributes for ``source``.

    A mark's hash covers its eval Bloom and drop-set dependencies, not just its
    own config, so a change to the marking rule rekeys those two shared steps
    and repoints all 292 marks at once. The ``v4-final-20260815`` outputs stay
    where they are, so resolving from current code would hand out paths with
    nothing behind them.
    """
    return _frozen_step(f"hero/decontam/{source}", pinned_map("decontam")[source])


def exact_dups() -> StepSpec:
    """Return the pinned global exact-duplicate attributes covering every source."""
    return _frozen_step("hero/exact_dups", f"datakit/{EXACT_DUPS_ID}")


def fuzzy_dups() -> StepSpec:
    """Return the pinned fuzzy-duplicate attributes covering every source."""
    return _frozen_step("hero/fuzzy_dups", f"datakit/{FUZZY_DUPS_ID}")


def verified_fuzzy_dups() -> StepSpec:
    """Return the pinned verified fuzzy-duplicate attributes covering every source."""
    return _frozen_step("hero/verified_fuzzy_dups", VERIFIED_FUZZY_DUPS_PATH)


def domain_cluster_assignment() -> StepSpec:
    """Return the pinned Harrier domain cluster assignment."""
    return _frozen_step("hero/domain_cluster_assignment", DOMAIN_CLUSTER_ASSIGNMENT_PATH)


def assigned_clusters(source: str) -> StepSpec:
    """Return the cluster each document of ``source`` was assigned to.

    Named apart from :func:`domain_cluster_assignment`, which returns the
    centroid model these were assigned against, not the assignments.

    Unlike :func:`harrier`, this needs no recorded path: the assign step's
    identity is the frozen model plus the knobs above, so the output path
    recomputes exactly. Repointing the model therefore moves these too.
    """
    model = domain_cluster_assignment()
    return _read_only(
        StepSpec(
            name=f"datakit/cluster_assign/harrier/{source}",
            deps=[model],
            hash_attrs=assign_hash_attrs(
                model.name_with_hash, DOMAIN_ASSIGN_K_TRAIN, DOMAIN_ASSIGN_K_VIEWS, DOMAIN_ASSIGN_BATCH_SIZE
            ),
        )
    )


def harrier(source: str) -> StepSpec:
    """Return the pinned complete Harrier embeddings for ``source``."""
    return _frozen_step(f"hero/harrier/{source}", pinned_map("harrier")[source])


def all_paths() -> dict[str, str]:
    """Every hero data path, keyed ``<stage>/<source>`` for the per-source stages.

    ``tests/datakit/test_hero_data.py`` pins this against
    ``experiments/datakit/hero_data_paths.json``, so a change that moves a hero
    path fails there instead of silently repointing whoever reads it.
    """
    sources = select_sources(None)
    paths = {
        "domain_cluster_assignment": domain_cluster_assignment().output_path,
        "exact_dups": exact_dups().output_path,
        "fuzzy_dups": fuzzy_dups().output_path,
        "verified_fuzzy_dups": verified_fuzzy_dups().output_path,
    }
    for source in sorted(sources):
        paths[f"normalized/{source}"] = normalized(source).output_path
        paths[f"minhash/{source}"] = minhash(source).output_path
        paths[f"decontam/{source}"] = decontaminated(source).output_path
        paths[f"tokenize.marin/{source}"] = tokenized(source, MARIN_TOKENIZER).output_path
        paths[f"tokenize.nemotron/{source}"] = tokenized(source, NEMOTRON_TOKENIZER).output_path
        paths[f"harrier/{source}"] = harrier(source).output_path
        paths[f"cluster_assign/{source}"] = assigned_clusters(source).output_path
        paths[f"fusion_scores/{source}"] = fusion_scores(source).output_path
        paths[f"content_type/{source}"] = content_type(source).output_path
        paths[f"quality/{source}"] = quality(source).output_path
    return paths


@contextlib.contextmanager
def _pinned_prefix(prefix: str) -> Iterator[None]:
    """Bind ``MARIN_PREFIX`` for the block.

    ``DataConfig.resolved_root`` gives the environment variable precedence over
    every other source, including ``use_data_config``, so this is what it takes
    to pin the prefix for code that reads it lazily.
    """
    previous = os.environ.get(_MARIN_PREFIX_ENV)
    os.environ[_MARIN_PREFIX_ENV] = prefix
    try:
        yield
    finally:
        if previous is None:
            del os.environ[_MARIN_PREFIX_ENV]
        else:
            os.environ[_MARIN_PREFIX_ENV] = previous


def write_manifest() -> dict[str, str]:
    """Rewrite :func:`manifest_path` with the paths as they resolve on CoreWeave.

    Pins :data:`MANIFEST_PREFIX` rather than reading the caller's, so the file is
    the same whatever the ambient config. Entries are stored relative to it.
    Returns what it wrote.
    """
    with _pinned_prefix(MANIFEST_PREFIX):
        relative = {key: path.removeprefix(f"{MANIFEST_PREFIX}/") for key, path in all_paths().items()}

    escaped = sorted(key for key, path in relative.items() if "://" in path)
    if escaped:
        raise ValueError(f"paths outside {MANIFEST_PREFIX} cannot be stored relative: {escaped}")

    manifest_path().write_text(json.dumps(relative, indent=1, sort_keys=True) + "\n")
    return relative


if __name__ == "__main__":
    written = write_manifest()
    print(f"wrote {len(written)} paths to {manifest_path()}")
