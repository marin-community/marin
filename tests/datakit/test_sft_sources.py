# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""An SFT registration pins the dataset its source is, not the exclusion list it reads."""

from marin.datakit.sft_sources import EXCLUSION_DATASETS, all_sft_sources, primary_source_pin, registered_source_pin


def chat_chain_datasets(registry_source: str) -> set[str]:
    """Every repository a source's chat chain downloads."""
    pending, seen = [all_sft_sources()[registry_source].chat_normalized], set()
    datasets = set()
    while pending:
        step = pending.pop()
        if id(step) in seen:
            continue
        seen.add(id(step))
        if "hf_dataset_id" in step.hash_attrs:
            datasets.add(step.hash_attrs["hf_dataset_id"])
        pending.extend(step.deps)
    return datasets


def test_a_conversion_that_reads_an_exclusion_list_pins_its_own_dataset():
    """A conversion applies an audited exclusion list beside its data, so the list
    must not compete with the single repository a registration names."""
    for name, dataset in (
        ("goedel-prover-v3/iter1", "PrincetonPLI/Goedel-Prover-V3-train"),
        ("open_swe_traces/v1_2/minisweagent/qwen38_27b/scale_swe", "nvidia/Open-SWE-Traces"),
        ("calibforge-relay/terminus2", "laion/calibforge-relay-traces"),
    ):
        assert chat_chain_datasets(name) & EXCLUSION_DATASETS, name
        assert primary_source_pin(name)[0] == dataset
        assert registered_source_pin(name) == primary_source_pin(name)


def test_a_url_downloading_source_pins_its_upstream_license_card():
    """A source whose staging step reads a tarball records the upstream card revision as provenance."""
    source = all_sft_sources()["massive_function_calling"]
    assert source.provenance_pin == ("AmazonScience/massive", "ff6bd8e4b27c3543e4f8fe2108f32bb95a6f8740")
    assert primary_source_pin(source.name) == source.provenance_pin
    assert registered_source_pin(source.name) == source.provenance_pin


def test_a_compressed_rendered_source_normalizes_into_smaller_shards():
    source = all_sft_sources()["massive_function_calling"]
    assert source.normalized.hash_attrs["target_partition_bytes"] == 32 * 1024 * 1024
