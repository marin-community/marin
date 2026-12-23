# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The approved 200B long-context-extension mixture, as a Levanter data configuration.

The mixture is MIX-PROPOSAL §3: 200B tokens over four sequence-length stages (32k, 64k,
128k, 256k) and five components — natural long prose (A, 90B), natural long code (B1, 30B),
cross-repo code contexts (B2, 30B), synthetic instructions (C, 30B) and short replay (D, 20B).

Every component is read by reference from an existing tokenized cache. A cut is one
disjoint document-length band of one cache, read with
[LengthBandDatasetComponent][levanter.data.text.datasets.LengthBandDatasetComponent]: the
prose and code bands are ``(32k, 64k]``, ``(64k, 128k]``, ``(128k, 256k]`` and
``(256k, inf)``, so a band's share is set explicitly instead of by a skew factor and a
document above 256k can never be consumed by the 32k stage. Within a component and stage,
the target is divided across cuts in proportion to their measured supply, so every source is
read the same number of times and parity is a property of the config.

Nothing here launches training. ``python -m experiments.lce_mix_natural.mix plan`` prints the
stage weights from a measured ``length_stats.json``, ``... stats`` measures exact per-band supply
in-region and writes that artifact, and ``... preflight`` checks that every cut cache exists.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import draccus
from levanter.data.text.datasets import DatasetComponent, LengthBandDatasetComponent, LmDataConfig
from levanter.data.text.formats import TextLmDatasetFormat
from levanter.data.text.length_bucket import (
    DOCUMENT_CHUNK_ROWS,
    BucketLengthStats,
    DocumentLengthStats,
)
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join

from experiments.datakit.hero_data import MANIFEST_PREFIX, manifest_path
from experiments.lce_mix_natural.inventory import named_cache_length_stats, write_outputs
from experiments.marin_tokenizer import marin_tokenizer

BAND_LOWER_BOUNDS = (32_768, 65_536, 131_072, 262_144)
BAND_NAMES = ("32k", "64k", "128k", "256k")
STAGES = (0, 1, 2, 3)
STAGE_SEQ_LENS = (32_768, 65_536, 131_072, 262_144)
REPLAY_MAX_DOCUMENT_TOKENS = 32_768

# §3 length bands, in billions of tokens: A / B1 / B2 / C / D across the four stages.
BAND_TARGETS_TOKENS = {
    "A": (20.0e9, 27.0e9, 30.0e9, 13.0e9),
    "B1": (9.0e9, 9.0e9, 8.0e9, 4.0e9),
    "B2": (6.0e9, 9.0e9, 10.0e9, 5.0e9),
    "C": (5.0e9, 9.0e9, 10.0e9, 6.0e9),
    "D": (10.0e9, 6.0e9, 2.0e9, 2.0e9),
}
STAGE_TARGET_TOKENS = tuple(sum(targets[band] for targets in BAND_TARGETS_TOKENS.values()) for band in STAGES)
# §3 multilingual share of A: 22.5B total, 5.0 / 6.0 / 7.0 / 4.5B by band.
MULTILINGUAL_TARGET_TOKENS = (5.0e9, 6.0e9, 7.0e9, 4.5e9)
# Rule 3: a cache read more than twice over its unique material triggers a build warning.
MAX_CACHE_PASSES = 2.0

LONGMINO_MARIN_VERSION = "2026.12.19"
# Longmino buckets are already disjoint document-length bands; each feeds one stage.
LONGMINO_BANDS = {"64k-128k": 1, "128k-256k": 2, "256k-512k": 3, "512k-1M": 3, "1M+": 3}

CROSSREPO_CACHE = "s3://marin-us-east-02a/marin/lcemix/caches/crossrepo/prod_v1_topup@2026.12.22"
# The #161 lane's 2026-12-22 band top-up holds fresh contexts in (32k, 64k] and (128k, 256k]
# only, so it adds supply exactly where the first B2 cache was thin. It is a second cache rather
# than a re-tokenization of the first, so no context already in CROSSREPO_CACHE is re-read.
CROSSREPO_BAND_TOPUP_CACHE = "s3://marin-us-east-02a/marin/lcemix/caches/crossrepo/prod_v1_band_topup@2026.12.22"
# The second #161 top-up (v5) is measured entirely inside (131,072, 262,144], so it adds supply to
# the 128k and 256k stages only. It is a third cache, disjoint from both earlier ones.
CROSSREPO_BAND_TOPUP_V5_CACHE = "s3://marin-us-east-02a/marin/lcemix/caches/crossrepo/prod_v1_band_topup_v5@2026.12.22"
SYNTH_ROOT = "s3://marin-us-east-02a/marin/experiments/lcsynth/component-c-2026.12.22"
SYNTH_CACHE_ROOT = "s3://marin-us-east-02a/marin/lcemix/caches/synth/component-c-2026.12.22"
SYNTH_FAMILIES = ("instance_recall", "state_tracking", "aggregation", "doc_qa", "structure_queries")
SYNTH_BUCKETS = ("32k", "64k", "128k", "256k")

DEFAULT_OUTPUT_PREFIX = "s3://marin-us-east-02a/marin/lcemix/mix/2026.12.22-r3"
BAND_CACHE_ROOT = "s3://marin-us-east-02a/marin/lcemix/caches"
BAND_CACHE_VERSION = "2026.12.22"
DEFAULT_SAMPLED_STATS = "s3://marin-us-east-02a/marin/lcemix/inventory/2026.12.19/sources/sources.json"
# Measured Longmino supply per band, so the plan knows which A bands the buckets already cover.
LONGMINO_BAND_SUPPLY = {1: 48.7e9, 2: 35.4e9, 3: 19.7e9 + 13.0e9 + 11.3e9}
REPLAY_TARGET_TOKENS = max(BAND_TARGETS_TOKENS["D"])

# English and legal prose for component A. Books, full-text PDFs, filings and CI logs carry the
# measured 64k+ mass (§2.1); papers and web are diversity, so they are not in the long bands.
PROSE_SOURCES = (
    "institutional_books",
    "dolma4pdfs",
    "finepdfs",
    "sec-edgar",
    "ghalogs/public",
    "cp/project_gutenberg",
    "cp/pre_1929_books",
    "cp/doab",
    "cp/library_of_congress",
    "cp/biodiversity",
    "cp/caselaw",
)
# The 18 non-English finepdfs subsets are the tokenized part of the multilingual share. The
# PleIAs public-domain book sets and EUR-Lex from §5.1 are not tokenized yet; parity reports the
# shortfall against MULTILINGUAL_TARGET_TOKENS until they are.
MULTILINGUAL_SOURCES = (
    "finepdfs/arb_Arab",
    "finepdfs/ces_Latn",
    "finepdfs/cmn_Hani",
    "finepdfs/deu_Latn",
    "finepdfs/fra_Latn",
    "finepdfs/hun_Latn",
    "finepdfs/ind_Latn",
    "finepdfs/ita_Latn",
    "finepdfs/jpn_Jpan",
    "finepdfs/nld_Latn",
    "finepdfs/pol_Latn",
    "finepdfs/por_Latn",
    "finepdfs/ron_Latn",
    "finepdfs/rus_Cyrl",
    "finepdfs/spa_Latn",
    "finepdfs/swe_Latn",
    "finepdfs/tha_Thai",
    "finepdfs/ukr_Cyrl",
)
# Natural long code for B1. Stack v3 documents at natural length; no repository stitching.
CODE_SOURCES = (
    "swe-rebench-contree",
    "starcoder2/documentation",
    "starcoder2/ir_cpp",
    "starcoder2/ir_python",
    "starcoder2/ir_rust",
    "starcoder2/ir_low_resource",
    "eai-taxonomy-code-w-dclm",
    "dolma_code_prose",
)


def _manifest_paths() -> dict[str, str]:
    return json.loads(manifest_path().read_text())


def tokenized_cache(source: str, paths: Mapping[str, str] | None = None) -> str:
    """Resolve a hero source's Marin-tokenized cache, expanding manifest-relative paths."""
    paths = paths if paths is not None else _manifest_paths()
    key = f"tokenize.marin/{source}"
    if key not in paths:
        raise KeyError(f"No tokenized cache for {source}; {key} is absent from the hero manifest")
    path = paths[key]
    return path if "://" in path else prefix_join(MANIFEST_PREFIX, path)


def longmino_cache(bucket: str) -> str:
    return prefix_join(MANIFEST_PREFIX, f"dolma3_longmino_marin/{bucket}/{LONGMINO_MARIN_VERSION}/train")


def band_cache_dir(component: str, source: str, band: int) -> str:
    """Flat cache built by :mod:`experiments.lce_mix_natural.build_band_cache` for one cut."""
    root = f"{BAND_CACHE_ROOT}/{component.lower()}/{source.replace('/', '_')}"
    return prefix_join(prefix_join(root, f"{BAND_NAMES[band]}@{BAND_CACHE_VERSION}"), "train")


def source_band_estimates(sampled: dict) -> dict[str, dict[int, float]]:
    """Per-source band supply from the sampled inventory, in tokens.

    Keys of ``estimated_tokens_above`` arrive as strings; the four thresholds are the band
    boundaries, so each band is a difference of two adjacent entries and the last band is the
    256k entry. Short replay supply is everything at or below the first boundary.
    """
    estimates: dict[str, dict[int, float]] = {}
    for source, row in sampled.items():
        if row.get("status") != "sampled":
            continue
        above = {int(threshold): float(value) for threshold, value in row["estimated_tokens_above"].items()}
        total = float(row["estimated_total_tokens"])
        bands = {}
        for band, lower in enumerate(BAND_LOWER_BOUNDS):
            upper = BAND_LOWER_BOUNDS[band + 1] if band + 1 < len(BAND_LOWER_BOUNDS) else None
            bands[band] = max(0.0, above[lower] - (0.0 if upper is None else above[upper]))
        bands[-1] = max(0.0, total - above[BAND_LOWER_BOUNDS[0]])
        estimates[source] = bands
    return estimates


def _modulus(supply: float, allocation: float) -> int:
    if allocation <= 0 or supply <= 0:
        return 0
    return max(1, math.ceil(supply / allocation))


def plan_component(
    component: str,
    estimates: dict[str, dict[int, float]],
    *,
    paths: dict[str, str],
) -> list[dict]:
    """Build steps for one component: which source band to cut, how much, and where to write."""
    targets = BAND_TARGETS_TOKENS[component]
    hero = PROSE_SOURCES + CODE_SOURCES if component == "D" else (PROSE_SOURCES if component == "A" else CODE_SOURCES)
    steps: list[dict] = []
    if component in ("A", "B1"):
        for band in range(len(BAND_NAMES)):
            allocation = targets[band]
            if component == "A":
                allocation -= LONGMINO_BAND_SUPPLY.get(band, 0.0)
            supplies = {source: estimates.get(source, {}).get(band, 0.0) for source in hero}
            available = sum(supplies.values())
            if allocation <= 0 or available <= 0:
                continue
            for source, supply in supplies.items():
                modulus = _modulus(supply, allocation * supply / available if available else 0.0)
                if modulus == 0:
                    continue
                steps.append(
                    {
                        "source": source,
                        "band": band,
                        "lower": BAND_LOWER_BOUNDS[band],
                        "upper": BAND_LOWER_BOUNDS[band + 1] if band + 1 < len(BAND_LOWER_BOUNDS) else None,
                        "modulus": modulus,
                        "output": band_cache_dir(component, source, band).rsplit("/", 1)[0],
                        "source_dir": tokenized_cache(source, paths),
                    }
                )
        return steps

    if component == "D":
        supplies = {source: max(0.0, estimates.get(source, {}).get(-1, 0.0)) for source in hero}
        available = sum(supplies.values())
        if available <= 0:
            raise ValueError("No short-document supply for the replay component")
        for source, supply in supplies.items():
            modulus = _modulus(supply, REPLAY_TARGET_TOKENS * supply / available)
            if modulus == 0:
                continue
            steps.append(
                {
                    "source": source,
                    "band": 0,
                    "lower": -1,
                    "upper": BAND_LOWER_BOUNDS[0],
                    "modulus": modulus,
                    "output": band_cache_dir("D", source, 0).rsplit("/", 1)[0],
                    "source_dir": tokenized_cache(source, paths),
                }
            )
        return steps

    raise ValueError(f"Component {component} is not built from hero sources")


@dataclass(frozen=True)
class Cut:
    """One disjoint document-length band of one tokenized cache."""

    key: str
    """Dataset component key and length-statistics key."""
    cache_dir: str
    component: str
    """Component letter: A, B1, B2, C or D."""
    stages: tuple[int, ...]
    """Stage indices whose weights include this cut."""
    lower: int
    """Exclusive document-length lower bound; ``-1`` includes every shorter document."""
    upper: int | None
    """Inclusive upper bound; ``None`` is unbounded."""

    def tokens(self, row: DocumentLengthStats) -> int:
        return _tokens_above(row, self.lower) - (0 if self.upper is None else _tokens_above(row, self.upper))


def _tokens_above(row: DocumentLengthStats, threshold: int) -> int:
    if threshold <= 0:
        return row.total_tokens
    if threshold not in row.tokens_above:
        raise ValueError(f"Length statistics are missing the {threshold}-token threshold")
    return row.tokens_above[threshold]


def sampled_estimates(sampled_stats: str = DEFAULT_SAMPLED_STATS) -> dict[str, dict[int, float]]:
    """Per-source band supply from the sampled inventory the builds were planned with."""
    return source_band_estimates(json.loads(StoragePath(sampled_stats).read_text()))


def cuts(
    paths: Mapping[str, str] | None = None,
    *,
    estimates: Mapping[str, Mapping[int, float]] | None = None,
    sampled_stats: str = DEFAULT_SAMPLED_STATS,
) -> tuple[Cut, ...]:
    """Every band cut the mix reads.

    The A, B1 and D cuts are exactly the band caches the build plan produced
    (:func:`plan_component` from the same sampled inventory), so a band a source cannot supply is
    absent rather than an unresolved path. Longmino buckets supply A's 64k, 128k and 256k bands;
    component A has no hero build above 32k because those buckets already exceed every target.
    """
    paths = paths if paths is not None else _manifest_paths()
    estimates = estimates if estimates is not None else sampled_estimates(sampled_stats)
    result: list[Cut] = []
    for component in ("A", "B1", "D"):
        for step in plan_component(component, dict(estimates), paths=dict(paths)):
            name = step["source"].replace("/", "_")
            lower, upper = step["lower"], step["upper"]
            band = step["band"]
            key = f"{name}_replay" if component == "D" else f"{name}__{BAND_NAMES[band]}"
            stages = STAGES if component == "D" else (band,)
            result.append(Cut(key, prefix_join(step["output"], "train"), component, tuple(stages), lower, upper))
    for bucket, band in LONGMINO_BANDS.items():
        name = f"longmino_{bucket.replace('-', '_')}"
        result.append(
            Cut(
                f"{name}__{BAND_NAMES[band]}",
                longmino_cache(bucket),
                "A",
                (band,),
                BAND_LOWER_BOUNDS[band],
                None,
            )
        )
    # The cross-repo lane built 64k-128k and 128k-256k contexts, so its longest population is the
    # 128k-256k one. The 256k stage trains on documents from 131,072 tokens up rather than requiring
    # contexts above 262,144 that do not exist; nothing is stitched or padded to get there.
    crossrepo_cache = prefix_join(CROSSREPO_CACHE, "train")
    result += [
        Cut("crossrepo_prod_v1_topup__32k", crossrepo_cache, "B2", (0,), BAND_LOWER_BOUNDS[0], BAND_LOWER_BOUNDS[1]),
        Cut("crossrepo_prod_v1_topup__64k", crossrepo_cache, "B2", (1,), BAND_LOWER_BOUNDS[1], BAND_LOWER_BOUNDS[2]),
        Cut("crossrepo_prod_v1_topup__128k", crossrepo_cache, "B2", (2,), BAND_LOWER_BOUNDS[2], BAND_LOWER_BOUNDS[3]),
        Cut("crossrepo_prod_v1_topup__256k", crossrepo_cache, "B2", (3,), BAND_LOWER_BOUNDS[2], None),
    ]
    # The band top-up carries only (32k, 64k] and (128k, 256k] contexts, so its cuts land in the
    # 32k, 128k and 256k stages and leave the 64k stage reading the first cache alone.
    crossrepo_band_topup = prefix_join(CROSSREPO_BAND_TOPUP_CACHE, "train")
    result += [
        Cut("crossrepo_band_topup__32k", crossrepo_band_topup, "B2", (0,), BAND_LOWER_BOUNDS[0], BAND_LOWER_BOUNDS[1]),
        Cut("crossrepo_band_topup__128k", crossrepo_band_topup, "B2", (2,), BAND_LOWER_BOUNDS[2], BAND_LOWER_BOUNDS[3]),
        Cut("crossrepo_band_topup__256k", crossrepo_band_topup, "B2", (3,), BAND_LOWER_BOUNDS[2], None),
    ]
    # The v5 top-up measured entirely inside (131,072, 262,144], so it feeds the same two stages
    # as the first top-up's long band and leaves the 32k and 64k stages untouched.
    crossrepo_band_topup_v5 = prefix_join(CROSSREPO_BAND_TOPUP_V5_CACHE, "train")
    result += [
        Cut(
            "crossrepo_band_topup_v5__128k",
            crossrepo_band_topup_v5,
            "B2",
            (2,),
            BAND_LOWER_BOUNDS[2],
            BAND_LOWER_BOUNDS[3],
        ),
        Cut("crossrepo_band_topup_v5__256k", crossrepo_band_topup_v5, "B2", (3,), BAND_LOWER_BOUNDS[2], None),
    ]
    for family in SYNTH_FAMILIES:
        for band, bucket in enumerate(SYNTH_BUCKETS):
            # The generator already builds one population per band, so the component streams
            # that cache whole rather than filtering it a second time.
            result.append(
                Cut(
                    f"synth_{family}__{bucket}",
                    prefix_join(prefix_join(prefix_join(SYNTH_CACHE_ROOT, family), bucket), "train"),
                    "C",
                    (band,),
                    0,
                    None,
                )
            )
    return tuple(result)


def measured_tokens(stats: BucketLengthStats, cut: Cut) -> float:
    row = stats.buckets.get(cut.key)
    if row is None:
        raise KeyError(f"No length statistics for {cut.key}; rerun the stats job")
    return float(cut.tokens(row))


def stage_weights(
    stats: BucketLengthStats,
    cut_list: Sequence[Cut],
    *,
    band_targets: Mapping[str, Sequence[float]] = BAND_TARGETS_TOKENS,
) -> list[tuple[int, dict[str, float]]]:
    """Normalized weights per stage, each component's target split across cuts by supply."""
    stages: list[tuple[int, dict[str, float]]] = []
    for stage in STAGES:
        weights: dict[str, float] = {}
        for component, targets in band_targets.items():
            target = targets[stage]
            if target <= 0:
                continue
            group = [cut for cut in cut_list if cut.component == component and stage in cut.stages]
            if not group:
                raise ValueError(f"Component {component} has no cut in stage {BAND_NAMES[stage]}")
            available = sum(measured_tokens(stats, cut) for cut in group)
            if available <= 0:
                raise ValueError(f"Component {component} measured no {BAND_NAMES[stage]} tokens")
            for cut in group:
                weights[cut.key] = target * measured_tokens(stats, cut) / available / STAGE_TARGET_TOKENS[stage]
        total = sum(weights.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Stage {BAND_NAMES[stage]} weights sum to {total}, not 1")
        stages.append((stage, weights))
    return stages


def collapsed_stage_weights(stats: BucketLengthStats, cut_list: Sequence[Cut]) -> dict[str, float]:
    """One weight vector for a run at a fixed sequence length.

    A single-stage run cannot use the curriculum, so a cut's weight is the share of the whole
    200B budget its stages would have spent on it: its per-stage weights weighted by each
    stage's token budget, over the total budget.
    """
    budget = sum(STAGE_TARGET_TOKENS)
    collapsed: dict[str, float] = {}
    for stage, vector in stage_weights(stats, cut_list):
        for key, weight in vector.items():
            collapsed[key] = collapsed.get(key, 0.0) + weight * STAGE_TARGET_TOKENS[stage] / budget
    if abs(sum(collapsed.values()) - 1.0) > 1e-6:
        raise ValueError(f"Collapsed weights sum to {sum(collapsed.values())}, not 1")
    return collapsed


def manifest(stats_path: str, *, stage_steps: Sequence[int], paths: Mapping[str, str] | None = None) -> dict:
    """Draccus-encoded data manifests: the four-stage curriculum and its fixed-length collapse."""
    cut_list = cuts(paths)
    config = data_config(stats_path, stage_steps=stage_steps, paths=paths)
    stats = load_stats(stats_path)
    fixed_stage = collapsed_stage_weights(stats, cut_list)
    fixed = replace_data_config(config, train_weights=[(0, fixed_stage)])
    return {"data.json": draccus.encode(config), "data-262k.json": draccus.encode(fixed)}


def replace_data_config(config: LmDataConfig, **updates) -> LmDataConfig:
    """Return a copy of ``config`` with fields replaced; LmDataConfig is a dataclass."""
    return dataclasses.replace(config, **updates)


def parity_rows(stats: BucketLengthStats, cut_list: Sequence[Cut]) -> list[dict]:
    """Per-cut parity: measured supply, planned tokens and passes in each stage it feeds."""
    rows: list[dict] = []
    for stage, weights in stage_weights(stats, cut_list):
        stage_cuts = [cut for cut in cut_list if stage in cut.stages]
        available_by_component = Counter()
        for cut in stage_cuts:
            available_by_component[cut.component] += measured_tokens(stats, cut)
        for cut in stage_cuts:
            target = BAND_TARGETS_TOKENS[cut.component][stage]
            supply = measured_tokens(stats, cut)
            planned = target * supply / available_by_component[cut.component]
            rows.append(
                {
                    "stage": BAND_NAMES[stage],
                    "component": cut.component,
                    "cache": cut.key,
                    "lower": cut.lower,
                    "upper": cut.upper if cut.upper is not None else "inf",
                    "supply_tokens": supply,
                    "planned_tokens": planned,
                    "passes": planned / supply if supply else float("inf"),
                    "weight": weights[cut.key],
                }
            )
    return rows


def parity_report(rows: Sequence[dict]) -> str:
    """Markdown table of per-cut parity with the §3 targets."""
    lines = [
        "| stage | component | cache | documents | supply (B) | planned (B) | passes | weight |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        bound = f"({row['lower']:,}, inf)" if row["upper"] == "inf" else f"({row['lower']:,}, {int(row['upper']):,}]"
        lines.append(
            f"| {row['stage']} | {row['component']} | {row['cache']} | {bound} "
            f"| {row['supply_tokens'] / 1e9:.2f} | {row['planned_tokens'] / 1e9:.2f} "
            f"| {row['passes']:.2f} | {row['weight']:.4f} |"
        )
    over = [
        f"{row['cache']} at {row['passes']:.2f} passes in {row['stage']}"
        for row in rows
        if row["passes"] > MAX_CACHE_PASSES
    ]
    if over:
        lines += ["", f"Build warning: {len(over)} cache-stage pairs exceed {MAX_CACHE_PASSES} passes:", ""]
        lines += [f"- {entry}" for entry in over]
    return "\n".join(lines)


def multilingual_share(rows: Sequence[dict], cut_list: Sequence[Cut]) -> str:
    """Planned multilingual tokens per stage against the §3 22.5B share, with the gap stated.

    The 18 ``finepdfs`` language subsets are not built: the A band plan was fixed before they were
    added, so re-planning their moduli would invalidate the prose caches already built. Longmino
    carries non-English long documents, but the caches record no language, so its share cannot be
    counted here. That leaves the target unmet rather than quietly reallocated.
    """
    prefixes = tuple(source.replace("/", "_") + "__" for source in MULTILINGUAL_SOURCES)
    keys = {cut.key for cut in cut_list if cut.key.startswith(prefixes)}
    planned = Counter()
    for row in rows:
        if row["cache"] in keys:
            planned[row["stage"]] += row["planned_tokens"]
    lines = ["| stage | multilingual planned (B) | target (B) |", "| --- | --- | --- |"]
    for stage, target in zip(BAND_NAMES, MULTILINGUAL_TARGET_TOKENS, strict=True):
        lines.append(f"| {stage} | {planned[stage] / 1e9:.2f} | {target / 1e9:.2f} |")
    gap = sum(MULTILINGUAL_TARGET_TOKENS) - sum(planned.values())
    if gap > 0:
        lines += [
            "",
            f"Unmet multilingual target: {gap / 1e9:.2f}B of {sum(MULTILINGUAL_TARGET_TOKENS) / 1e9:.2f}B. "
            "No finepdfs language subset is built, so this share is not sourced in this mix; a "
            "follow-up build must re-plan the A band moduli to add it.",
        ]
    return "\n".join(lines)


def data_config(
    stats_path: str,
    *,
    stage_steps: Sequence[int],
    paths: Mapping[str, str] | None = None,
    band_targets: Mapping[str, Sequence[float]] = BAND_TARGETS_TOKENS,
) -> LmDataConfig:
    """Build the mixture: banded components plus the four-stage length curriculum.

    ``stage_steps`` is the first step of each stage, so a 200B run has four entries.
    """
    if len(stage_steps) != len(STAGES):
        raise ValueError(f"The curriculum has {len(STAGES)} stages, got {len(stage_steps)}")
    if list(stage_steps) != sorted(set(stage_steps)):
        raise ValueError(f"Stage steps must be increasing, got {stage_steps}")
    cut_list = cuts(paths)
    stats = load_stats(stats_path)
    components = {
        cut.key: LengthBandDatasetComponent(
            child=DatasetComponent(
                source=None,
                cache_dir=cut.cache_dir,
                format=TextLmDatasetFormat(),
                flat_cache=True,
                tags=[f"lce:{cut.component}", f"stages:{','.join(BAND_NAMES[stage] for stage in cut.stages)}"],
            ),
            lower_threshold=cut.lower,
            upper_threshold=cut.upper,
            stats_path=stats_path,
            stats_key=cut.key,
        )
        for cut in cut_list
    }
    weights = [weights for _, weights in stage_weights(stats, cut_list, band_targets=band_targets)]
    return LmDataConfig(
        tokenizer=marin_tokenizer,
        cache_dir=None,
        components=components,
        train_weights=list(zip(stage_steps, weights, strict=True)),
        auto_build_caches=False,
    )


def load_stats(stats_path: str) -> BucketLengthStats:
    return BucketLengthStats.model_validate_json(StoragePath(prefix_join(stats_path, "length_stats.json")).read_text())


def cache_cases(paths: Mapping[str, str] | None = None) -> dict[str, str]:
    """Named caches to measure, keyed the way the components read them."""
    return {cut.key: cut.cache_dir for cut in cuts(paths)}


def _write(directory: str, name: str, text: str) -> None:
    StoragePath(directory).mkdirs()
    StoragePath(prefix_join(directory, name)).write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("cases", "plan", "preflight", "stats", "manifest", "collapse"))
    parser.add_argument("--stats-path", default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument("--output-prefix", default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument("--stage-steps", default="0,600000,1200000,1800000")
    args = parser.parse_args()

    if args.mode == "cases":
        print(json.dumps(cache_cases(), indent=2, sort_keys=True))
        return

    configure_coreweave_s3()
    if args.mode == "preflight":
        cases = cache_cases()
        missing = [
            {"cache": key, "cache_dir": cache_dir}
            for key, cache_dir in sorted(cases.items())
            if not StoragePath(cache_dir).exists()
        ]
        print(json.dumps({"cuts": len(cases), "missing": missing}, indent=2))
        if missing:
            raise SystemExit(f"{len(missing)} of {len(cases)} cut caches are missing")
        return

    if args.mode == "collapse":
        cut_list = cuts()
        collapsed = collapsed_stage_weights(load_stats(args.stats_path), cut_list)
        by_component: dict[str, float] = {}
        for cut in cut_list:
            by_component[cut.component] = by_component.get(cut.component, 0.0) + collapsed[cut.key]
        print(json.dumps({"collapsed": collapsed, "by_component": by_component}, indent=2))
        return

    if args.mode == "plan":
        cut_list = cuts()
        rows = parity_rows(load_stats(args.stats_path), cut_list)
        print(parity_report(rows))
        print()
        print(multilingual_share(rows, cut_list))
        return

    cases = cache_cases()
    by_cache: dict[str, list[str]] = defaultdict(list)
    for key, cache_dir in sorted(cases.items()):
        by_cache[cache_dir].append(key)
    representative = {keys[0]: cache_dir for cache_dir, keys in by_cache.items()}
    measured = named_cache_length_stats(sorted(representative.items()), BAND_LOWER_BOUNDS)
    rows_by_key: dict[str, DocumentLengthStats] = {}
    for _cache_dir, keys in by_cache.items():
        row = DocumentLengthStats.model_validate(measured[keys[0]])
        for key in keys:
            rows_by_key[key] = row
    stats = BucketLengthStats(chunk_rows=DOCUMENT_CHUNK_ROWS, buckets=rows_by_key)
    _write(args.output_prefix, "length_stats.json", stats.model_dump_json())
    stage_steps = [int(value) for value in args.stage_steps.split(",") if value]
    for name, payload in manifest(args.output_prefix, stage_steps=stage_steps).items():
        _write(args.output_prefix, name, json.dumps(payload, indent=2, sort_keys=True))
    cut_list = cuts()
    rows = parity_rows(stats, cut_list)
    summary = "\n".join(
        [
            "# LCE 200B mix: measured band supply and parity",
            "",
            f"- caches measured: {len(cases)}",
            f"- stage targets (B): {', '.join(f'{value / 1e9:.0f}' for value in STAGE_TARGET_TOKENS)}",
            "",
            parity_report(rows),
            "",
            "## Multilingual share of A",
            "",
            multilingual_share(rows, cut_list),
        ]
    )
    write_outputs(args.output_prefix, "mix", {"cases": cases}, summary)
    print(summary)


if __name__ == "__main__":
    main()
