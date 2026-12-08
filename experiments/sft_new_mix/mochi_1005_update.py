# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The updated 10/05 SFT recipe: the 216 stores of the 10/05 mix with tested data fixes layered on.

The 10/05 mix that Snowball and Mochi trained on is one Levanter store per source, built from the SFT source
registry by tokenizing each source's normalized text. This module keeps that recipe and changes only these leaves:

- the 17 ``nemotron_sft_v3/multilingual_v1`` leaves are dropped (#12674);
- the leaves in :data:`CHANGED_LEAVES` are rebuilt from their repaired sources;
- the two prebuilt long-context caches in :data:`ADOPTED_CACHES` are added (#12772).

Every other leaf is the 10/05 store itself, at the path its manifest records. A leaf is reused only while the
registry still gives its store step the identity under which the 10/05 store was built, so an unplanned change to a
source definition stops the plan instead of mixing old and new data.

Print the plan, with no storage access::

    uv run python experiments/sft_new_mix/mochi_1005_update.py --dry-run

Build the changed leaves and write the store manifest (CPU only), from a CoreWeave coordinator whose
``MARIN_PREFIX`` is ``s3://marin-us-east-02a/marin``::

    uv run python experiments/sft_new_mix/mochi_1005_update.py \\
        --manifest-output s3://marin-us-east-02a/marin/grug_sft/stores/1005-update-2026.12.08.json
"""

import argparse
import json
import logging
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum
from types import MappingProxyType

import numpy as np
from fray.types import ResourceConfig
from haliax import Axis
from levanter.data.text.datasets import PackedTokenDataset
from levanter.store.cache import TreeCache
from levanter.tokenizers import TokenizerBackend
from marin.datakit.sft_sources import DatakitChatSource, all_sft_sources
from marin.execution.artifact import read_artifact
from marin.execution.step_runner import StepRunner
from marin.execution.step_spec import StepSpec
from marin.processing.tokenize.attributes import tokenize_attributes_step
from marin.processing.tokenize.store_builder import LevanterStoreData, build_levanter_store_step
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.log_setup import configure_logging

from experiments.grug.moe_hero_ep.launch_hero_sft import (
    HERO_MODEL_CONFIG,
    SFT_STORES_MANIFEST,
    SFT_TOKENIZER,
    SftStore,
    load_sft_stores,
)
from experiments.sft_new_mix.sources import LEAN_SOURCE, audited_competitive_programming_sources, audited_lean_source

logger = logging.getLogger(__name__)

# The 10/05 stores were built on GCS with this tokenizer URI, which is part of each store step's identity. The
# CoreWeave tokenizer holds the same files, and its URI is the one the store manifests record.
BASE_BUILD_TOKENIZER = "gs://marin-us-central2/grug_sft/tokenizer/2026.09.18"
# The 10/05 build named a store step by one of these prefixes; the earlier stores carry the second.
_BASE_STORE_STEPS: tuple[tuple[str, int | None], ...] = (
    ("datakit/levanter-store/sft", 256),
    ("datakit/store/sft", None),
)
_STORE_STEP, _STORE_BATCH_SIZE = _BASE_STORE_STEPS[0]
_TOKENIZE_STEP = "datakit/tokenize/sft"
_MAX_WORKERS_PER_STEP = 64
_WORKER_RESOURCES = ResourceConfig(cpu=2, ram="32g", disk="20g")

DROPPED_PREFIX = "nemotron_sft_v3/multilingual_v1/"

_NEMOTRON = "nemotron_sft_v3"
_COMPETITIVE_PROGRAMMING_LEAVES = tuple(audited_competitive_programming_sources())
# Each leaf whose source a data fix changes, with the pull request that carries the fix. A fix changes the identity
# of the leaf's store step. A leaf whose identity still equals the 10/05 one has its fix missing from this checkout,
# so the plan reuses the 10/05 store and reports the fix as absent.
CHANGED_LEAVES: Mapping[str, str] = MappingProxyType(
    {
        LEAN_SOURCE: "#13018",
        **{name: "#13017" for name in _COMPETITIVE_PROGRAMMING_LEAVES},
        **{
            f"{_NEMOTRON}/opencode_v1/{partition}": "#11193"
            for partition in ("agent_skills", "bash_only_tool", "bash_only_tool_skills", "general", "question_tool")
        },
        f"{_NEMOTRON}/agentic_v1/tool_calling": "#11193",
        f"{_NEMOTRON}/finance_v1/train": "#11193",
        f"{_NEMOTRON}/instruction_following_chat_v2/reasoning_off": "#11193",
        f"{_NEMOTRON}/instruction_following_chat_v2/reasoning_on": "#11193",
        **{f"{_NEMOTRON}/multilingual_v2/math_{language}": "#12810" for language in ("hi", "ja", "ko", "pt")},
    }
)

# 10/05 stores that the registry no longer reproduces: three have no registry source, and the registry has since
# changed the definition of the other five. No fix in this recipe touches them, so their 10/05 stores are kept.
KEPT_WITHOUT_IDENTITY = frozenset(
    {
        "identity-data",
        "science-tool-use-conversations",
        "ultrachat-persona-conversations",
        "nemotron_sft_v3/instruction_following_chat_v3/chat",
        "nemotron_sft_v3/math_v3/train",
        "nemotron_sft_v3/science_v2/vendor",
        "open_swe_traces/v1_2/minisweagent/qwen38_27b/scale_swe",
        "open_swe_traces/v1_2/minisweagent/qwen38_27b/swe_rebench_v2",
    }
)


@dataclass(frozen=True)
class AdoptedCache:
    """A cache built outside Datakit that the recipe adds as it is.

    Unlike a Datakit store, it holds packed rows with their own loss weights, and the recipe reads it ``passes``
    times in one run.
    """

    cache_path: str
    packed_sequences: int
    passes: int


# The 4,049 long-context rows of #12772 that the Mochi 535B ablation trained on, at two passes. The caches sit under a
# 30-day prefix; copy them to a durable prefix and update these paths before training on the recipe.
ADOPTED_CACHES: Mapping[str, AdoptedCache] = MappingProxyType(
    {
        "mrcr/pillar2_real_trace": AdoptedCache(
            "s3://marin-us-east-08a/tmp/ttl=30d/mrcr-acc-684/2026.12.04e/caches/pillar2", packed_sequences=260, passes=2
        ),
        "mrcr/pillar3_acc": AdoptedCache(
            "s3://marin-us-east-08a/tmp/ttl=30d/mrcr-acc-684/2026.12.04e/caches/pillar3", packed_sequences=259, passes=2
        ),
    }
)


class LeafAction(StrEnum):
    REUSE = "reuse"
    """Keep the 10/05 store; the registry still reproduces its identity."""
    KEEP = "keep"
    """Keep the 10/05 store of a leaf in ``KEPT_WITHOUT_IDENTITY``."""
    FIX_ABSENT = "fix-absent"
    """Keep the 10/05 store of a changed leaf whose fix is missing from this checkout."""
    BUILD = "build"
    """Build a new store from the repaired source."""
    DROP = "drop"


@dataclass(frozen=True)
class Leaf:
    name: str
    action: LeafAction
    fix: str | None = None


def recipe_sources() -> dict[str, DatakitChatSource]:
    """The registry sources of the recipe's leaves, with the repaired sources in place."""
    sources = {name: source for name, source in all_sft_sources().items() if not name.startswith(DROPPED_PREFIX)}
    sources[LEAN_SOURCE] = audited_lean_source()
    sources.update(audited_competitive_programming_sources())
    return sources


def _store_step(source: DatakitChatSource, tokenizer: str, step_prefix: str, batch_size: int | None) -> StepSpec:
    tokenize = tokenize_attributes_step(
        name=f"{_TOKENIZE_STEP}/{source.name}",
        train_normalize=source.normalized,
        tokenizer=tokenizer,
        tokenizer_backend=TokenizerBackend.HF,
        max_workers=_MAX_WORKERS_PER_STEP,
        worker_resources=_WORKER_RESOURCES,
    )
    return build_levanter_store_step(
        name=f"{step_prefix}/{source.name}",
        tokenize_steps=[tokenize],
        max_workers=_MAX_WORKERS_PER_STEP,
        levanter_batch_size=batch_size,
        worker_resources=_WORKER_RESOURCES,
    )


def reproduces_base_store(source: DatakitChatSource, base: SftStore) -> bool:
    """Whether ``source`` still gives its store step the identity that names the 10/05 store."""
    built_as = base.cache_path.rsplit("/", 1)[-1]
    return any(
        _store_step(source, BASE_BUILD_TOKENIZER, prefix, batch_size).name_with_hash.rsplit("/", 1)[-1] == built_as
        for prefix, batch_size in _BASE_STORE_STEPS
    )


def plan_leaves(base: Mapping[str, SftStore], sources: Mapping[str, DatakitChatSource]) -> list[Leaf]:
    """Decide what the recipe does with each 10/05 leaf."""
    unknown = (set(CHANGED_LEAVES) | KEPT_WITHOUT_IDENTITY) - set(base)
    if unknown:
        raise ValueError(f"The recipe names leaves that the 10/05 mix does not hold: {sorted(unknown)}")
    leaves = []
    for name in sorted(base):
        if name.startswith(DROPPED_PREFIX):
            leaves.append(Leaf(name, LeafAction.DROP, "#12674"))
            continue
        reproduced = name in sources and reproduces_base_store(sources[name], base[name])
        if name in KEPT_WITHOUT_IDENTITY:
            if reproduced:
                raise ValueError(f"{name} reproduces its 10/05 store again; remove it from KEPT_WITHOUT_IDENTITY")
            leaves.append(Leaf(name, LeafAction.KEEP))
        elif name in CHANGED_LEAVES:
            action = LeafAction.FIX_ABSENT if reproduced else LeafAction.BUILD
            leaves.append(Leaf(name, action, CHANGED_LEAVES[name]))
        elif reproduced:
            leaves.append(Leaf(name, LeafAction.REUSE))
        else:
            raise ValueError(
                f"{name} no longer reproduces its 10/05 store and no fix in the recipe changes it. "
                "Add it to CHANGED_LEAVES to rebuild it, or to KEPT_WITHOUT_IDENTITY to keep the 10/05 store."
            )
    return leaves


def build_steps(leaves: list[Leaf], sources: Mapping[str, DatakitChatSource]) -> dict[str, StepSpec]:
    """The store step of each leaf to build, on the CoreWeave tokenizer."""
    return {
        leaf.name: _store_step(sources[leaf.name], SFT_TOKENIZER, _STORE_STEP, _STORE_BATCH_SIZE)
        for leaf in leaves
        if leaf.action is LeafAction.BUILD
    }


def _packed_sequences(cache_path: str) -> int:
    cache = TreeCache.load(prefix_join(cache_path, "train"), {"input_ids": np.zeros(0, dtype=np.int32)})
    context = HERO_MODEL_CONFIG.max_seq_len
    packed = PackedTokenDataset(
        cache, Axis("position", context), max_segments_per_example=context, slice_strategy="left"
    )
    return len(packed.as_sync_dataset())


def _built_record(name: str, step: StepSpec) -> SftStore:
    store = read_artifact(step.output_path, LevanterStoreData)
    if store.tokenizer != SFT_TOKENIZER:
        raise ValueError(f"{name} was tokenized with {store.tokenizer}, expected {SFT_TOKENIZER}")
    if store.splits["train"].total_tokens <= 0:
        raise ValueError(f"{name} has no training tokens")
    return SftStore(store.cache_path, SFT_TOKENIZER, HERO_MODEL_CONFIG.max_seq_len, _packed_sequences(store.cache_path))


def store_manifest(
    base: Mapping[str, SftStore], leaves: list[Leaf], built: Mapping[str, SftStore]
) -> dict[str, dict[str, object] | str]:
    """The recipe's stores in the layout of the 10/05 manifest, with the adopted caches beside them."""
    stores = {
        leaf.name: asdict(built[leaf.name] if leaf.action is LeafAction.BUILD else base[leaf.name])
        for leaf in leaves
        if leaf.action is not LeafAction.DROP
    }
    return {
        "source_manifest": SFT_STORES_MANIFEST.name,
        "stores": stores,
        "adopted_caches": {name: asdict(cache) for name, cache in ADOPTED_CACHES.items()},
    }


def describe_plan(base: Mapping[str, SftStore], leaves: list[Leaf], steps: Mapping[str, StepSpec]) -> str:
    """The plan as text: a count and packed-sequence total per action, then each changed leaf and added cache."""
    total = sum(store.packed_sequences for store in base.values())
    lines = [f"10/05 mix: {len(base)} stores, {total:,} packed sequences"]
    for action in LeafAction:
        chosen = [leaf for leaf in leaves if leaf.action is action]
        sequences = sum(base[leaf.name].packed_sequences for leaf in chosen)
        lines.append(f"{action.value:>10}: {len(chosen):3d} leaves, {sequences:9,} sequences ({sequences / total:.2%})")
    for leaf in leaves:
        if leaf.action is LeafAction.BUILD:
            lines.append(f"build {leaf.name} ({leaf.fix}) -> {steps[leaf.name].name_with_hash}")
        elif leaf.action is LeafAction.FIX_ABSENT:
            lines.append(f"fix-absent {leaf.name}: {leaf.fix} is not in this checkout; the 10/05 store is kept")
    for name, cache in ADOPTED_CACHES.items():
        lines.append(f"adopt {name}: {cache.packed_sequences} sequences x {cache.passes} passes at {cache.cache_path}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="Print the plan and stop.")
    parser.add_argument("--manifest-output", help="Where to write the store manifest after the build.")
    parser.add_argument("--max-concurrent", type=int, default=5)
    args = parser.parse_args()
    if not args.dry_run and not args.manifest_output:
        parser.error("a build needs --manifest-output")

    base = load_sft_stores()
    sources = recipe_sources()
    leaves = plan_leaves(base, sources)
    steps = build_steps(leaves, sources)
    print(describe_plan(base, leaves, steps), flush=True)
    if args.dry_run:
        return

    if steps:
        StepRunner().run(list(steps.values()), max_concurrent=args.max_concurrent)
    built = {name: _built_record(name, step) for name, step in steps.items()}
    manifest = store_manifest(base, leaves, built)
    StoragePath(args.manifest_output).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    logger.info("Built %d leaves and wrote the store manifest to %s", len(built), args.manifest_output)


if __name__ == "__main__":
    configure_logging(logging.INFO)
    main()
