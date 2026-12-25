# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from marin.datakit.chat_normalize import CHAT_SCHEMA
from marin.datakit.sft_sources import all_sft_sources

from experiments.datakit.register_sft import registered_download

NEW_SFT_SOURCES = (
    (
        "nemotron-finance-reasoning",
        "nvidia/Nemotron-SFT-Finance-Document-Grounded-Reasoning-v1",
        "292812d664c918bcd2e9103a4b17ed6883ae8458",
        ["final_result_sft_kept.jsonl"],
    ),
    (
        "openmed-medical-reasoning",
        "OpenMed/Medical-Reasoning-SFT-Qwen3-Next-80B",
        "db51f6732de971c551ce6235a2c617ed8bc91a47",
        ["data/train-*.parquet"],
    ),
    (
        "when2call",
        "nvidia/When2Call",
        "0582f7749df63a96fdc3070932e83e72396ace53",
        ["train/when2call_train_sft.jsonl"],
    ),
)


@pytest.mark.parametrize("name,repository,revision,files", NEW_SFT_SOURCES)
def test_sft_source_registers_pinned_download_and_chat_normalization(
    name: str, repository: str, revision: str, files: list[str]
) -> None:
    source = all_sft_sources()[name]
    processed, normalized = source.chat_steps
    [download] = processed.deps

    assert source.name == name
    assert source.rough_token_count_b > 0
    assert download.hash_attrs["hf_dataset_id"] == repository
    assert download.hash_attrs["revision"] == revision
    assert download.hash_attrs["hf_urls_glob"] == files
    assert registered_download(source, repository, revision) is download
    assert normalized.deps == [processed]
    assert normalized.hash_attrs["output_schema"] == str(CHAT_SCHEMA)
    assert source.chat_normalized is normalized
