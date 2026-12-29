# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Candidate SFT sources using the sealed, accepted Nemotron science subset and audited Nemotron partitions.

This defines inputs for future materialization; historical caches and training
launches are unchanged. The private HF dataset requires authorized credentials.
"""

import dataclasses
from collections.abc import Mapping
from types import MappingProxyType

from marin.datakit.chat_normalize import normalize_chat_step
from marin.datakit.download.huggingface import download_hf_step
from marin.datakit.download.nemotron_lean_upgrade import LEAN_UPGRADE_VERSION, load_lean_upgrade
from marin.datakit.download.nemotron_sft_v3 import (
    NEMOTRON_SFT_V3_REPOSITORIES,
    SOURCE_CHAT_SCHEMA,
    TRANSFORM_VERSION,
    load_excluded_uuids,
    nemotron_sft_v3_chat_normalize_steps,
    transform_chat,
)
from marin.datakit.normalize import DedupMode, normalize_step
from marin.datakit.sft_sources import NEMOTRON_SFT_V3_TOKEN_COUNTS_B, DatakitChatSource, all_sft_sources
from marin.datakit.sources import DatakitSource
from marin.execution.step_spec import StepSpec

_LEAN_FAMILY = "math_proofs_v1"
_LEAN_PARTITION = "lean"
LEAN_SOURCE = f"nemotron_sft_v3/{_LEAN_FAMILY}/{_LEAN_PARTITION}"
LEAN_UPGRADE_DATASET_ID = "robertboy18/Nemotron-Math-Proofs-Lean-v4.34.1"
LEAN_UPGRADE_REVISION = "d0de90c015c8ba74bfcb10f14001983cbd179f94"
LEAN_UPGRADE_FILE = "proofs.jsonl.gz"
# The kept rows hold 23.0% of the source bytes, about 2.3B of 9.9B tokens.
_AUDITED_LEAN_TOKEN_COUNT_B = 2.3

_COMPETITIVE_PROGRAMMING_FAMILY = "competitive_programming_v2"
COMPETITIVE_PROGRAMMING_EXCLUSION_DATASET_ID = "open-athena/marin-sft-data-audit"
COMPETITIVE_PROGRAMMING_EXCLUSION_REVISION = "d6d0211e8e22cdb0529a77f1668d3ae979e41f42"
_, _COMPETITIVE_PROGRAMMING_REVISION, _ = NEMOTRON_SFT_V3_REPOSITORIES[_COMPETITIVE_PROGRAMMING_FAMILY]
_COMPETITIVE_PROGRAMMING_AUDIT_FOLDER = f"pinned_{_COMPETITIVE_PROGRAMMING_REVISION[:8]}"
COMPETITIVE_PROGRAMMING_EXCLUSION_FILES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "competitive_coding_cpp": (
            f"comp_prog_cpp/{_COMPETITIVE_PROGRAMMING_AUDIT_FOLDER}/exclusions.parquet",
            "comp_prog_cpp/official_tests/failed_rows.parquet",
        ),
        "competitive_coding_python": (
            f"comp_prog_python/{_COMPETITIVE_PROGRAMMING_AUDIT_FOLDER}/exclusions.parquet",
            "comp_prog_python/official_tests/failed_rows.parquet",
        ),
        "text_to_sql": (
            f"comp_prog_text_to_sql/{_COMPETITIVE_PROGRAMMING_AUDIT_FOLDER}/failed_rows.parquet",
            f"comp_prog_text_to_sql/{_COMPETITIVE_PROGRAMMING_AUDIT_FOLDER}/schema_not_loaded.parquet",
        ),
    }
)


def accepted_science_sources() -> dict[str, DatakitSource]:
    """Build exact-text sources without rendering or dropping duplicate rows."""
    sources: dict[str, DatakitSource] = {}
    science = download_hf_step(
        "raw/science-accepted-20261105",
        hf_dataset_id="open-athena/Nemotron-SFT-Science-v2-GLM-Accepted-2026.11.05",
        revision="1583049c1df02b418e07d14047eb37db9df46eba",
        hf_urls_glob=["data/*/*.jsonl.gz"],
    )
    for component in ("rqa", "so", "syn_mcq", "vendor"):
        name = f"nemotron_sft_v3/science_v2/{component}"
        normalized = normalize_step(
            name=f"normalized/sft/science-accepted-20261105/{component}",
            download=science,
            relative_input_path=f"data/{component}",
            file_extensions=(".jsonl.gz",),
            dedup_mode=DedupMode.NONE,
            # The seal verifies every entire text is shorter than this bound.
            max_whitespace_run_chars=16_777_216,
            bare=True,
        )
        sources[name] = DatakitSource(
            name=name,
            normalize_steps=(science, normalized),
            rough_token_count_b=NEMOTRON_SFT_V3_TOKEN_COUNTS_B[name],
        )
    return sources


def audited_lean_source() -> DatakitChatSource:
    """Build the Lean proof source from the rows whose own proof passes on Lean v4.34.1, with the upgrade's renames."""
    download = all_sft_sources()[LEAN_SOURCE].chat_steps[0]
    upgrade = download_hf_step(
        f"raw/nemotron_{_LEAN_FAMILY}_{_LEAN_PARTITION}_v4_34_1",
        hf_dataset_id=LEAN_UPGRADE_DATASET_ID,
        revision=LEAN_UPGRADE_REVISION,
        hf_urls_glob=[LEAN_UPGRADE_FILE],
    )
    processed = StepSpec(
        name=f"processed-chat/{LEAN_SOURCE}",
        deps=[download, upgrade],
        fn=lambda output_path: transform_chat(
            download.output_path,
            output_path,
            family=_LEAN_FAMILY,
            partition_name=_LEAN_PARTITION,
            lean_upgrade=load_lean_upgrade(upgrade.output_path, LEAN_UPGRADE_FILE),
        ),
        hash_attrs={
            "family": _LEAN_FAMILY,
            "partition": _LEAN_PARTITION,
            "version": TRANSFORM_VERSION,
            "lean_upgrade": LEAN_UPGRADE_VERSION,
        },
    )
    normalized = normalize_chat_step(
        name=f"normalized-chat/{LEAN_SOURCE}",
        download=processed,
        output_schema=SOURCE_CHAT_SCHEMA,
    )
    return DatakitChatSource(
        name=LEAN_SOURCE,
        chat_steps=(download, upgrade, processed, normalized),
        rough_token_count_b=_AUDITED_LEAN_TOKEN_COUNT_B,
    )


def _audited_competitive_programming_source(partition_name: str, exclusion_files: tuple[str, ...]) -> DatakitChatSource:
    family = _COMPETITIVE_PROGRAMMING_FAMILY
    name = f"nemotron_sft_v3/{family}/{partition_name}"
    download, processed, normalized = nemotron_sft_v3_chat_normalize_steps()[name]
    exclusions = download_hf_step(
        f"raw/nemotron_sft_v3_audit_exclusions/{family}/{partition_name}",
        hf_dataset_id=COMPETITIVE_PROGRAMMING_EXCLUSION_DATASET_ID,
        revision=COMPETITIVE_PROGRAMMING_EXCLUSION_REVISION,
        hf_urls_glob=list(exclusion_files),
    )
    # Keep the library step's name and hash attributes; the list download joins its dependencies.
    audited = dataclasses.replace(
        processed,
        deps=[*processed.deps, exclusions],
        fn=lambda output_path: transform_chat(
            download.output_path,
            output_path,
            family=family,
            partition_name=partition_name,
            excluded_uuids=frozenset().union(
                *(load_excluded_uuids(exclusions.output_path, exclusion_file) for exclusion_file in exclusion_files)
            ),
        ),
    )
    audited_normalized = normalize_chat_step(name=normalized.name, download=audited, output_schema=SOURCE_CHAT_SCHEMA)
    return DatakitChatSource(
        name=name,
        chat_steps=(download, exclusions, audited, audited_normalized),
        rough_token_count_b=NEMOTRON_SFT_V3_TOKEN_COUNTS_B[name],
    )


def audited_competitive_programming_sources() -> dict[str, DatakitChatSource]:
    """Build the competitive-programming partitions that drop the rows on their audit exclusion lists."""
    return {
        f"nemotron_sft_v3/{_COMPETITIVE_PROGRAMMING_FAMILY}/{partition_name}": _audited_competitive_programming_source(
            partition_name, exclusion_files
        )
        for partition_name, exclusion_files in COMPETITIVE_PROGRAMMING_EXCLUSION_FILES.items()
    }


def candidate_sft_sources_v1() -> dict[str, DatakitChatSource | DatakitSource]:
    """Replace the science components and the audited Lean and competitive-programming sources in the SFT map."""
    sources: dict[str, DatakitChatSource | DatakitSource] = dict(all_sft_sources())
    sources.update(accepted_science_sources())
    sources[LEAN_SOURCE] = audited_lean_source()
    sources.update(audited_competitive_programming_sources())
    return sources
