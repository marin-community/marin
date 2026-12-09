# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Candidate SFT sources using the sealed, accepted Nemotron science subset and audited Nemotron partitions.

The Lean proofs drop failed proof attempts, and three competitive-programming partitions drop the rows on their audit
exclusion lists.

This defines inputs for future materialization; historical caches and training
launches are unchanged. The private HF dataset requires authorized credentials.
"""

import dataclasses
from collections.abc import Mapping
from types import MappingProxyType

from marin.datakit.chat_normalize import normalize_chat_step
from marin.datakit.download.huggingface import download_hf_step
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
# Failed proof attempts in Nemotron-Math-Proofs-v1 at revision 97229c59, keyed by `uuid`, from the Marin SFT data
# audit. The source keeps every round of its prove, compile and fix loop as a row, so the failed rounds are rows too.
# A row is listed when its proof is the failed proof that a "fix this proof" prompt of the same source quotes with
# its compiler errors. The list applies to that source revision only.
LEAN_EXCLUSION_DATASET_ID = "open-athena/marin-sft-data-audit"
LEAN_EXCLUSION_REVISION = "d6d0211e8e22cdb0529a77f1668d3ae979e41f42"
LEAN_EXCLUSION_FILE = "math_proofs_v1_lean/pinned_97229c59/failed_attempts.parquet"
# On the pinned source revision the list drops about 6.31B of 9.9B tokens.
_AUDITED_LEAN_TOKEN_COUNT_B = 3.62

_COMPETITIVE_PROGRAMMING_FAMILY = "competitive_programming_v2"
# Row lists from the audit of the pinned competitive-programming revision, keyed by `uuid`. A partition drops the
# rows on any of its lists. They apply to the pinned source revision only, so a new source revision needs new lists.
#   exclusions.parquet (C++): the final program fails `g++ -fsyntax-only` under all 36 tested configurations,
#     GCC 9.5 to 16.2 on Linux and MinGW-w64 GCC 14.2, from C++11 to C++26.
#   exclusions.parquet (Python): the final program is not valid Python for CPython 3.13, PyPy 3.10, CPython 3.8
#     or CPython 2.7.
#   official_tests/failed_rows.parquet: the final program fails the official Codeforces tests of its problem in
#     every run.
#   failed_rows.parquet (text_to_sql): the final SQL fails on the database engine of its dialect.
#   schema_not_loaded.parquet (text_to_sql): the schema script in the prompt does not load on the database engine
#     of its dialect, so the final SQL cannot be run.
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
    """Build the Lean proof source without the failed proof attempts on the audit list."""
    download = all_sft_sources()[LEAN_SOURCE].chat_steps[0]
    exclusions = download_hf_step(
        f"raw/marin-sft-data-audit/{_LEAN_FAMILY}_{_LEAN_PARTITION}",
        hf_dataset_id=LEAN_EXCLUSION_DATASET_ID,
        revision=LEAN_EXCLUSION_REVISION,
        hf_urls_glob=[LEAN_EXCLUSION_FILE],
    )
    processed = StepSpec(
        name=f"processed-chat/{LEAN_SOURCE}",
        deps=[download, exclusions],
        fn=lambda output_path: transform_chat(
            download.output_path,
            output_path,
            family=_LEAN_FAMILY,
            partition_name=_LEAN_PARTITION,
            excluded_uuids=load_excluded_uuids(exclusions.output_path, LEAN_EXCLUSION_FILE),
        ),
        # The exclusion download is a dependency, so the list revision is part of the step hash.
        hash_attrs={"family": _LEAN_FAMILY, "partition": _LEAN_PARTITION, "version": TRANSFORM_VERSION},
    )
    normalized = normalize_chat_step(
        name=f"normalized-chat/{LEAN_SOURCE}",
        download=processed,
        output_schema=SOURCE_CHAT_SCHEMA,
    )
    return DatakitChatSource(
        name=LEAN_SOURCE,
        chat_steps=(download, exclusions, processed, normalized),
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
