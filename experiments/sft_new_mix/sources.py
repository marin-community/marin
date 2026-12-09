# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Candidate SFT sources using the sealed, accepted Nemotron science subset and the audited Lean proofs.

This defines inputs for future materialization; historical caches and training
launches are unchanged. The private HF dataset requires authorized credentials.
"""

from marin.datakit.chat_normalize import normalize_chat_step
from marin.datakit.download.huggingface import download_hf_step
from marin.datakit.download.nemotron_sft_v3 import (
    SOURCE_CHAT_SCHEMA,
    TRANSFORM_VERSION,
    load_excluded_uuids,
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


def candidate_sft_sources_v1() -> dict[str, DatakitChatSource | DatakitSource]:
    """Replace the four science components and the Lean proof source in the candidate SFT source map."""
    sources: dict[str, DatakitChatSource | DatakitSource] = dict(all_sft_sources())
    sources.update(accepted_science_sources())
    sources[LEAN_SOURCE] = audited_lean_source()
    return sources
